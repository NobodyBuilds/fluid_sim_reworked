#include <glad/glad.h>
#include <cuda_runtime.h>
#include "render.cuh"
#include "state.cuh"
#include <iostream>
#include "helpers.cuh"
#include <cuda_runtime_api.h>
#include <math_constants.h>
#include <cub/device/device_radix_sort.cuh>

#include <cuda_gl_interop.h>

static cudaGraphicsResource* particleBuffer = nullptr;
static InteropPixels rayPixels;

static bool interopOK(cudaError_t status, const char* operation)
{
    if (status == cudaSuccess) return true;
    fprintf(stderr, "CUDA/OpenGL %s: %s\n", operation, cudaGetErrorString(status));
    return false;
}

static void* mapOutput(cudaGraphicsResource* resource, size_t required)
{
    if (!interopOK(cudaGraphicsMapResources(1, &resource), "map")) return nullptr;
    size_t size = 0;
    void* ptr = nullptr;
    const auto status = cudaGraphicsResourceGetMappedPointer(&ptr, &size, resource);
    if (!interopOK(status, "get pointer") || size < required || !ptr) {
        if (status == cudaSuccess)
            fprintf(stderr, "CUDA/OpenGL buffer has %zu bytes, need %zu\n", size, required);
        interopOK(cudaGraphicsUnmapResources(1, &resource), "unmap after error");
        return nullptr;
    }
    return ptr;
}

// Unmap on launch errors too. The handoff orders GL reads after CUDA writes.
static bool finishOutput(cudaGraphicsResource* resource, cudaError_t status)
{
    const auto result = cudaGraphicsUnmapResources(1, &resource);
    return interopOK(result, "unmap") && interopOK(status, "write");
}

void releaseParticleBuffer()
{
    if (particleBuffer)
        interopOK(cudaGraphicsUnregisterResource(particleBuffer), "unregister instances");
    particleBuffer = nullptr;
}

void InteropPixels::release()
{
    if (resource)
        interopOK(cudaGraphicsUnregisterResource(resource), "unregister pixels");
    resource = nullptr;
    if (buffer) glDeleteBuffers(1, &buffer);
    buffer = 0;
    capacity = 0;
}

uchar4* InteropPixels::map(int width, int height)
{
    const size_t bytes = size_t(width)*height*sizeof(uchar4);
    if (capacity != bytes) {
        release();
        glGenBuffers(1, &buffer);
        glBindBuffer(GL_PIXEL_UNPACK_BUFFER, buffer);
        glBufferData(GL_PIXEL_UNPACK_BUFFER, bytes, nullptr, GL_STREAM_DRAW);
        glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
        if (glGetError() != GL_NO_ERROR ||
            !interopOK(cudaGraphicsGLRegisterBuffer(&resource, buffer,
                cudaGraphicsRegisterFlagsWriteDiscard), "register pixels")) {
            release();
            return nullptr;
        }
        capacity = bytes;
    }
    return static_cast<uchar4*>(mapOutput(resource, bytes));
}

bool InteropPixels::present(unsigned int texture, int width, int firstRow, int rows)
{
    if (!finishOutput(resource, cudaGetLastError())) return false;
    const size_t offset = size_t(firstRow)*width*sizeof(uchar4);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, buffer);
    glBindTexture(GL_TEXTURE_2D, texture);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, firstRow, width, rows, GL_RGBA,
                    GL_UNSIGNED_BYTE, reinterpret_cast<const void*>(offset));
    glBindTexture(GL_TEXTURE_2D, 0);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
    return glGetError() == GL_NO_ERROR;
}


// Render-only acceleration data. The simulation retains ownership of voxelgrid.
static constexpr int RAY_TILE = 4;
static cudaArray_t s_densityArray = nullptr;
static cudaTextureObject_t s_densityTexture = 0;
static unsigned char* s_occupiedTiles = nullptr;
static int3 s_rayGridSize = {0, 0, 0};
static size_t s_voxelCapacity = 0;
static float* s_voxelAllocation = nullptr;

static void releaseRayGrid()
{
    if (s_densityTexture) cudaDestroyTextureObject(s_densityTexture);
    if (s_densityArray) cudaFreeArray(s_densityArray);
    if (s_occupiedTiles) cudaFree(s_occupiedTiles);
    s_densityTexture = 0;
    s_densityArray = nullptr;
    s_occupiedTiles = nullptr;
    s_rayGridSize = {0, 0, 0};
}

static bool ensureRayGrid(int x, int y, int z)
{
    if (s_occupiedTiles && s_rayGridSize.x == x &&
        s_rayGridSize.y == y && s_rayGridSize.z == z)
        return true;

    releaseRayGrid();
    const size_t tiles = (size_t)((x + RAY_TILE - 1) / RAY_TILE) *
                         ((y + RAY_TILE - 1) / RAY_TILE) *
                         ((z + RAY_TILE - 1) / RAY_TILE);
    cudaError_t err = cudaMalloc(&s_occupiedTiles, tiles);
    if (err != cudaSuccess)
    {
        printf("ERROR: ray tile allocation: %s\n", cudaGetErrorString(err));
        return false;
    }

    // Hardware trilinear filtering replaces eight individual global loads
    // and interpolation arithmetic. Fall back to the linear buffer on failure.
    cudaChannelFormatDesc channel = cudaCreateChannelDesc<float>();
    err = cudaMalloc3DArray(&s_densityArray, &channel, make_cudaExtent(x, y, z));
    if (err == cudaSuccess)
    {
        cudaResourceDesc resource{};
        resource.resType = cudaResourceTypeArray;
        resource.res.array.array = s_densityArray;
        cudaTextureDesc texture{};
        texture.addressMode[0] = cudaAddressModeBorder;
        texture.addressMode[1] = cudaAddressModeBorder;
        texture.addressMode[2] = cudaAddressModeBorder;
        texture.filterMode = cudaFilterModeLinear;
        texture.readMode = cudaReadModeElementType;
        texture.normalizedCoords = 0;
        err = cudaCreateTextureObject(&s_densityTexture, &resource, &texture, nullptr);
    }
    if (err != cudaSuccess)
    {
        printf("Ray texture unavailable; using linear voxel sampling: %s\n",
               cudaGetErrorString(err));
        if (s_densityArray) cudaFreeArray(s_densityArray);
        s_densityArray = nullptr;
        s_densityTexture = 0;
        cudaGetLastError();
    }
    s_rayGridSize = {x, y, z};
    return true;
}

// Renderer-owned, reusable depth-bucket scratch. Only needed for native
// scenes with substantial projected overlap; the simulation's grid is untouched.
static unsigned int* s_depthKeys = nullptr;
static unsigned int* s_sortedDepthKeys = nullptr;
static float4* s_depthInstances = nullptr;
static void* s_depthSortTemp = nullptr;
static size_t s_depthSortBytes = 0;
static int s_depthSortCapacity = 0;

static void releaseDepthSort()
{
    if (s_depthKeys) cudaFree(s_depthKeys);
    if (s_sortedDepthKeys) cudaFree(s_sortedDepthKeys);
    if (s_depthInstances) cudaFree(s_depthInstances);
    if (s_depthSortTemp) cudaFree(s_depthSortTemp);
    s_depthKeys = s_sortedDepthKeys = nullptr;
    s_depthInstances = nullptr;
    s_depthSortTemp = nullptr;
    s_depthSortBytes = 0;
    s_depthSortCapacity = 0;
}

static bool ensureDepthSort(int count, float4* destination)
{
    if (count <= s_depthSortCapacity && s_depthSortTemp) return true;
    releaseDepthSort();
    const int capacity = count + count/4 + 256;
    cudaError_t err = cudaMalloc(&s_depthKeys, (size_t)capacity*sizeof(unsigned int));
    if (err == cudaSuccess) err = cudaMalloc(&s_sortedDepthKeys, (size_t)capacity*sizeof(unsigned int));
    if (err == cudaSuccess) err = cudaMalloc(&s_depthInstances, (size_t)capacity*sizeof(float4));
    if (err == cudaSuccess)
        err = cub::DeviceRadixSort::SortPairs(nullptr,s_depthSortBytes,s_depthKeys,
            s_sortedDepthKeys,s_depthInstances,destination,capacity,0,8);
    if (err == cudaSuccess) err = cudaMalloc(&s_depthSortTemp,s_depthSortBytes);
    if (err != cudaSuccess)
    {
        releaseDepthSort();
        cudaGetLastError();
        return false;
    }
    s_depthSortCapacity = capacity;
    return true;
}

void releaseRendering()
{
    releaseDepthSort();
    releaseRayGrid();
    s_voxelAllocation = nullptr;
    s_voxelCapacity = 0;
    releaseParticleBuffer();
    rayPixels.release();
}

// Compact xyz and normalized RGBA8 instance.
static __device__ __forceinline__ unsigned int rgba8(float3 c)
{
    return __float2uint_rn(__saturatef(c.x)*255.0f) |
          (__float2uint_rn(__saturatef(c.y)*255.0f)<<8) |
          (__float2uint_rn(__saturatef(c.z)*255.0f)<<16) | 0xff000000u;
}

static __global__ void packCompactInstances(int count, const float4* __restrict__ pos,
    const float4* __restrict__ vel, float4* __restrict__ acl, float4* __restrict__ instances,
    unsigned int* __restrict__ depthKeys, float3 forward, float minDepth, float depthScale,
    bool heat, float generation, float decay, float3 baseColor)
{
    const int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= count) return;
    const float4 p = __ldg(&pos[i]);
    float3 color = baseColor;
    if (heat)
    {
        const float4 v = __ldg(&vel[i]);
        const float speed = sqrtf(v.x*v.x+v.y*v.y+v.z*v.z);
        const float value = clamp((acl[i].w+generation*speed)*decay,0.0f,100.0f);
        acl[i].w = value;
        const float ramp = value*0.04f;
        color = {__saturatef(ramp-2.0f),
                 __saturatef(ramp)*__saturatef(4.0f-ramp),
                 __saturatef(2.0f-ramp)};
    }
    instances[i] = make_float4(p.x,p.y,p.z,__uint_as_float(rgba8(color)));
    if (depthKeys)
    {
        const float depth = p.x*forward.x+p.y*forward.y+p.z*forward.z;
        depthKeys[i] = __float2uint_rz(__saturatef((depth-minDepth)*depthScale)*255.0f);
    }
}

// Positions passed to these samplers are already in voxel coordinates,
// where voxel centers lie at i + 0.5. Zero is the border density.
__device__ __forceinline__ float voxelValue(const float* grid, int x, int y, int z,
                                              int ix, int iy, int iz)
{
    if ((unsigned)ix >= (unsigned)x || (unsigned)iy >= (unsigned)y ||
        (unsigned)iz >= (unsigned)z)
        return 0.0f;
    return __ldg(&grid[(iz * y + iy) * x + ix]);
}

__device__ __forceinline__ float sampleVoxelsTrilinear(const float* grid,
    cudaTextureObject_t texture, float3 p, int x, int y, int z)
{
    if (texture)
        return tex3D<float>(texture, p.x, p.y, p.z);

    const float gx = p.x - 0.5f, gy = p.y - 0.5f, gz = p.z - 0.5f;
    const int ix = __float2int_rd(gx), iy = __float2int_rd(gy), iz = __float2int_rd(gz);
    const float fx = gx - ix, fy = gy - iy, fz = gz - iz;
    const float c00 = lerp(voxelValue(grid,x,y,z,ix,iy,iz),
                           voxelValue(grid,x,y,z,ix+1,iy,iz),fx);
    const float c10 = lerp(voxelValue(grid,x,y,z,ix,iy+1,iz),
                           voxelValue(grid,x,y,z,ix+1,iy+1,iz),fx);
    const float c01 = lerp(voxelValue(grid,x,y,z,ix,iy,iz+1),
                           voxelValue(grid,x,y,z,ix+1,iy,iz+1),fx);
    const float c11 = lerp(voxelValue(grid,x,y,z,ix,iy+1,iz+1),
                           voxelValue(grid,x,y,z,ix+1,iy+1,iz+1),fx);
    return lerp(lerp(c00,c10,fy),lerp(c01,c11,fy),fz);
}

// One warp per tile. A one-voxel halo conservatively covers every trilinear
// sample inside the tile; no above-threshold sample can be skipped.
static __global__ void markRayTiles(const float* __restrict__ grid,
    unsigned char* __restrict__ occupied, int x, int y, int z, int tx, int ty, int tz)
{
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp >= tx * ty * tz) return;
    const int bx = (warp % tx) * RAY_TILE - 1;
    const int by = ((warp / tx) % ty) * RAY_TILE - 1;
    const int bz = (warp / (tx * ty)) * RAY_TILE - 1;
    constexpr int halo = RAY_TILE + 2;
    bool hit = false;
    for (int i = lane; i < halo * halo * halo; i += 32)
    {
        const float v = voxelValue(grid,x,y,z,bx+i%halo,
                                   by+(i/halo)%halo,bz+i/(halo*halo));
        hit |= v > d.densityoffset;
    }
    const unsigned mask = __ballot_sync(0xffffffff, hit);
    if (lane == 0) occupied[warp] = mask != 0;
}

__global__ void splatVoxelsTrilinear(const float4* __restrict__ pos, float* grid,
                                       float size, int x, int y, int z)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d.count) return;
    const float4 p = __ldg(&pos[i]);
    const float invSize = 1.0f / size;
    const float gx = (p.x - d.minX) * invSize - 0.5f;
    const float gy = (p.y - d.minY) * invSize - 0.5f;
    const float gz = (p.z - d.minZ) * invSize - 0.5f;
    const int x0 = __float2int_rd(gx), y0 = __float2int_rd(gy), z0 = __float2int_rd(gz);
    const float fx = gx - x0, fy = gy - y0, fz = gz - z0;
    const float density = (p.w > 0.0001f) ? p.w : d.particlemass;

    // Separable boundary normalization: replaces the original second
    // traversal of all eight adjacent voxels.
    const float nx = ((unsigned)x0 < (unsigned)x ? 1.0f-fx : 0.0f) +
                     ((unsigned)(x0+1) < (unsigned)x ? fx : 0.0f);
    const float ny = ((unsigned)y0 < (unsigned)y ? 1.0f-fy : 0.0f) +
                     ((unsigned)(y0+1) < (unsigned)y ? fy : 0.0f);
    const float nz = ((unsigned)z0 < (unsigned)z ? 1.0f-fz : 0.0f) +
                     ((unsigned)(z0+1) < (unsigned)z ? fz : 0.0f);
    const float valid = nx * ny * nz;
    if (valid <= 0.0f) return;
    const float norm = density / valid;

    #pragma unroll
    for (int dz = 0; dz < 2; ++dz)
    {
        const int zz = z0 + dz;
        if ((unsigned)zz >= (unsigned)z) continue;
        const float wz = dz ? fz : 1.0f-fz;
        #pragma unroll
        for (int dy = 0; dy < 2; ++dy)
        {
            const int yy = y0 + dy;
            if ((unsigned)yy >= (unsigned)y) continue;
            const float wy = norm * wz * (dy ? fy : 1.0f-fy);
            #pragma unroll
            for (int dx = 0; dx < 2; ++dx)
            {
                const int xx = x0 + dx;
                if ((unsigned)xx >= (unsigned)x) continue;
                atomicAdd(&grid[(zz*y+yy)*x+xx], wy * (dx ? fx : 1.0f-fx));
            }
        }
    }
}

__device__ __forceinline__ float3 calcNormal(const float* grid,
    cudaTextureObject_t texture, float3 p, int x, int y, int z)
{
    // Central differences in the interpolated field keep the surface smooth.
    constexpr float e = 1.35f;
    const float dx = sampleVoxelsTrilinear(grid,texture,{p.x-e,p.y,p.z},x,y,z) -
                     sampleVoxelsTrilinear(grid,texture,{p.x+e,p.y,p.z},x,y,z);
    const float dy = sampleVoxelsTrilinear(grid,texture,{p.x,p.y-e,p.z},x,y,z) -
                     sampleVoxelsTrilinear(grid,texture,{p.x,p.y+e,p.z},x,y,z);
    const float dz = sampleVoxelsTrilinear(grid,texture,{p.x,p.y,p.z-e},x,y,z) -
                     sampleVoxelsTrilinear(grid,texture,{p.x,p.y,p.z+e},x,y,z);
    return normalize({dx,dy,dz});
}

__device__ __forceinline__ float3 getSkyColor(float3 rd, float3 sunDir)
{
    float sunDot = fmaxf(dot(rd, sunDir), 0.0f);
    float horizon = fmaxf(rd.y, 0.0f);

    float3 zenith = {0.1f, 0.3f, 0.8f};
    float t = clamp(sunDir.y + 0.3f, 0.0f, 1.0f);
    float3 horizCol = {0.9f * (1.0f - t) + 0.7f * t,
                       0.5f * (1.0f - t) + 0.8f * t,
                       0.2f * (1.0f - t) + 0.9f * t};

    float hpow = powf(horizon, 0.5f);
    float3 sky = {horizCol.x + (zenith.x - horizCol.x) * hpow,
                  horizCol.y + (zenith.y - horizCol.y) * hpow,
                  horizCol.z + (zenith.z - horizCol.z) * hpow};

    float mie = powf(sunDot, 8.0f) * 0.4f;
    sky.x += 1.0f * mie;
    sky.y += 0.8f * mie;
    sky.z += 0.5f * mie;

    if (sunDot > 0.9997f)
    {
        sky = {1.5f, 1.6f, 0.9f};
    }

    float ground = clamp(-rd.y * 8.0f, 0.0f, 1.0f);
    sky.x = sky.x * (1.0f - ground) + 0.15f * ground;
    sky.y = sky.y * (1.0f - ground) + 0.12f * ground;
    sky.z = sky.z * (1.0f - ground) + 0.10f * ground;

    return sky;
}

__device__ float hashFloor(float px, float pz)
{
    float v = sinf(px * 127.1f + pz * 311.7f) * 43758.5453f;
    return v - floorf(v);
}

__device__ float3 sampleFloorColor(float wx, float wz, float3 sundir, float footprint)
{
    const float invTile=1.0f/fmaxf(d.tilesize,0.001f);
    const float u=wx*invTile,v=wz*invTile;
    float2 tile = {floorf(u),floorf(v)};
    const float fu=u-tile.x,fv=v-tile.y;
    const float width=clamp(footprint*invTile,0.015f,0.5f);
    // Band-limit the procedural tiles under refraction. Hard checker edges at
    // grazing angles otherwise shimmer as subpixel surface normals change.
    const float edgeX=clamp(fminf(fu,1.0f-fu)/width,0.0f,1.0f);
    const float edgeY=clamp(fminf(fv,1.0f-fv)/width,0.0f,1.0f);
    const float contrast=edgeX*edgeY*(1.0f-clamp(footprint*invTile-0.5f,0.0f,1.0f));
    const float checker=((__float2int_rn(tile.x)+__float2int_rn(tile.y))&1)?-1.0f:1.0f;

    float3 col;
    if (wx > d.centerx && wz > d.centerz)
        col = d.col4;
    else if (wx < d.centerx && wz > d.centerz)
        col = d.col3;
    else if (wx < d.centerx && wz < d.centerz)
        col = d.col2;
    else
        col = d.col1;

    float3 baseColor = col*(0.975f+checker*0.125f*contrast);

    float rnd = 0.5f+(hashFloor(tile.x,tile.y)-0.5f)*contrast;
    baseColor.x += (rnd - 0.5f) * d.variationStrength;
    baseColor.y += (rnd - 0.5f) * d.variationStrength;
    baseColor.z += (rnd - 0.5f) * d.variationStrength;

    float diff = fmaxf(dot({0.f, 1.f, 0.f}, normalize(sundir)), 0.0f);
    float light = fmaxf(diff, 0.02f);

    return {
        clamp(baseColor.x * light, 0.f, 1.f),
        clamp(baseColor.y * light, 0.f, 1.f),
        clamp(baseColor.z * light, 0.f, 1.f)};
}

// Robust slab intersection even when the camera is on an axis-aligned face.
static __device__ __forceinline__ bool raySlab(float origin, float direction,
    float lo, float hi, float& nearT, float& farT)
{
    if (fabsf(direction) < 1e-8f)
        return origin >= lo && origin <= hi;
    const float a = (lo-origin) / direction;
    const float b = (hi-origin) / direction;
    nearT = fmaxf(nearT, fminf(a,b));
    farT = fminf(farT, fmaxf(a,b));
    return farT >= nearT;
}

static __device__ __forceinline__ float tileBoundary(float p, float dir,
    int tile, float t)
{
    if (fabsf(dir) < 1e-8f) return CUDART_INF_F;
    const float edge = (float)((tile + (dir > 0.0f ? 1 : 0)) * RAY_TILE);
    return t + (edge-p) / dir;
}

__global__ void reymarch(uchar4* __restrict__ output, const float* __restrict__ grid,
    cudaTextureObject_t texture, const unsigned char* __restrict__ occupied,
    int sw, int sh, float3 campos, float3 forward, float3 right, float3 up,
    float aspect, int x, int y, int z, float size, float halftanfov, float3 sundir,
    int rowOffset)
{
    const int px = blockIdx.x * blockDim.x + threadIdx.x;
    const int py = rowOffset + blockIdx.y * blockDim.y + threadIdx.y;
    if (px >= sw || py >= sh) return;
    uchar4* pixel = &output[py*sw+px];

    const float u = (2.0f*(px+0.5f)/sw-1.0f)*halftanfov*aspect;
    const float v = (1.0f-2.0f*(py+0.5f)/sh)*halftanfov;
    const float3 dir = normalize(forward + u*right + v*up);
    const float3 origin = {d.minX,d.minY,d.minZ};
    float tEnter = 0.0f, tExit = CUDART_INF_F;
    if (!raySlab(campos.x,dir.x,d.minX,d.maxX,tEnter,tExit) ||
        !raySlab(campos.y,dir.y,d.minY,d.maxY,tEnter,tExit) ||
        !raySlab(campos.z,dir.z,d.minZ,d.maxZ,tEnter,tExit))
    {
        *pixel = {0,0,0,0};
        return;
    }

    const float invSize = 1.0f / size;
    const float3 go = (campos-origin)*invSize;
    const float3 gd = dir*invSize;
    const float step = fmaxf(d.stepsize, 0.001f);
    const float iso = d.densityoffset;
    const int tx = (x+RAY_TILE-1)/RAY_TILE;
    const int ty = (y+RAY_TILE-1)/RAY_TILE;
    const int tz = (z+RAY_TILE-1)/RAY_TILE;
    float t = tEnter + fminf(0.5f*step,0.5f*(tExit-tEnter));
    float prevT = tEnter, prevDensity = 0.0f;
    float density = 0.0f;
    bool hit = false;

    // Coarse empty-space skipping: advance to the next occupied tile without
    // sampling any zero/low-density voxels. Keep a fixed fine-step lattice.
    while (t <= tExit)
    {
        const float3 p = go + gd*t;
        const int bx = max(0,min(tx-1,__float2int_rd(p.x/RAY_TILE)));
        const int by = max(0,min(ty-1,__float2int_rd(p.y/RAY_TILE)));
        const int bz = max(0,min(tz-1,__float2int_rd(p.z/RAY_TILE)));
        const float end = fminf(tExit,fminf(tileBoundary(p.x,gd.x,bx,t),
                                  fminf(tileBoundary(p.y,gd.y,by,t),
                                        tileBoundary(p.z,gd.z,bz,t))));
        if (!occupied[(bz*ty+by)*tx+bx])
        {
            const float skip = fmaxf(1.0f,floorf((end-t)/step)+1.0f);
            prevT = t + (skip-1.0f)*step;
            prevDensity = 0.0f;
            t += skip*step;
            continue;
        }
        // A tile also owns its boundary sample. The halo includes both sides.
        do
        {
            density = sampleVoxelsTrilinear(grid,texture,go+gd*t,x,y,z);
            if (density > iso) { hit = true; break; }
            prevT = t;
            prevDensity = density;
            t += step;
        } while (t <= end);
        if (hit) break;
    }

    if (!hit) { *pixel = {0,0,0,0}; return; }

    // Refine the threshold crossing, reducing staircase artefacts at the same
    // user step size. A fixed two-sample budget keeps shading inexpensive.
    float lo = prevT, hi = t, a = prevDensity, b = density;
    #pragma unroll
    for (int j=0; j<2; ++j)
    {
        const float q = lerp(lo,hi,clamp((iso-a)/fmaxf(b-a,1e-7f),0.1f,0.9f));
        const float value = sampleVoxelsTrilinear(grid,texture,go+gd*q,x,y,z);
        if (value > iso) { hi=q; b=value; }
        else { lo=q; a=value; }
    }
    const float hitT = hi;
    const float3 gp = go+gd*hitT;
    const float3 pos = campos+dir*hitT;
    float3 n = calcNormal(grid,texture,gp,x,y,z);
    if (dot(n,n) < 0.1f) n = -dir;
    if (dot(n,dir)>0.0f) n = -n;

    // Preserve the old renderer's deep, glossy optical character. The
    // original apparent depth to the back of the volume provides much more
    // stable absorption than a noisy, short secondary thickness trace.
    const float cosI = clamp(-dot(n,dir),0.0f,1.0f);
    const float grazing = 1.0f-cosI;
    const float g2 = grazing*grazing;
    const float fresnel = 0.01996f + 0.98004f*g2*g2*grazing;
    const float3 reflDir = dir+2.0f*cosI*n;
    constexpr float eta = 1.0f/1.33f;
    const float cosT = sqrtf(fmaxf(0.0f,1.0f-eta*eta*(1.0f-cosI*cosI)));
    const float3 refrDir = normalize(eta*dir + (eta*cosI-cosT)*n);

    float3 transmitted;
    if (refrDir.y < -0.0001f)
    {
        const float floorT = (d.minY-1.0f-pos.y)/refrDir.y;
        const float3 floorHit = pos+refrDir*fmaxf(floorT,0.0f);
        const float footprint=fmaxf(floorT,0.0f)*(0.008f+2.0f*halftanfov/(sh*fmaxf(-refrDir.y,0.04f)));
        transmitted = sampleFloorColor(floorHit.x,floorHit.z,sundir,footprint);
    }
    else transmitted = getSkyColor(refrDir,sundir);

    // Legacy depth-based extinction retains the dark ocean-blue appearance
    // even in deep regions. Add a small blue scattering floor instead of
    // letting extinction or a grazing reflection produce black patches.
    const float optical = fmaxf(tExit-hitT-step,0.0f)*fmaxf(d.scale,0.0f);
    const float3 trans = {__expf(-fmaxf(d.extinctionR,0.0f)*optical),
                          __expf(-fmaxf(d.extinctionG,0.0f)*optical*1.35f),
                          __expf(-fmaxf(d.extinctionB,0.0f)*optical*0.80f)};
    const float3 ocean = {0.018f,0.068f,0.16f};
    const float3 refraction = {
        transmitted.x*trans.x*0.80f+ocean.x*(1.0f-trans.x),
        transmitted.y*trans.y*0.90f+ocean.y*(1.0f-trans.y),
        transmitted.z*trans.z+ocean.z*(1.0f-trans.z)};
    // Keep the original reflection orientation and ambient lift, which were
    // important to the old appearance, but tint the dark reflected sky blue.
    const float3 sky = getSkyColor(-reflDir,sundir);
    const float3 reflection = sky*0.88f + float3{0.035f,0.10f,0.24f}*0.12f;
    const float nh = fmaxf(dot(n,normalize(sundir-dir)),0.0f);
    const float h2=nh*nh,h4=h2*h2,h8=h4*h4,h16=h8*h8,h32=h16*h16;
    const float h64=h32*h32,h128=h64*h64;
    const float spec = 0.78f*h128*h128+0.20f*h128+0.025f*h32;
    const float3 col = refraction*(1.0f-fresnel) +
                       reflection*(0.20f+fresnel) +
                       float3{1.0f,0.96f,0.91f}*spec;
    *pixel = {(unsigned char)(__saturatef(col.x)*255.0f+0.5f),
              (unsigned char)(__saturatef(col.y)*255.0f+0.5f),
              (unsigned char)(__saturatef(col.z)*255.0f+0.5f),255};
}

// Screen rows intersecting the volume. With every corner in front of
// the eye, projected extrema occur at corners. Keep one row of filter halo.
RayRows rayRows;
static RayRows projectedRows(int height,float tanHalf)
{
    float top=float(height), bottom=0;
    for (int i=0; i<8; ++i) {
        float3 p={i&1?settings.maxX:settings.minX, i&2?settings.maxY:settings.minY,
                  i&4?settings.maxz:settings.minZ};
        p-=settings.campos;
        float depth=dot(p,settings.Forward);
        if (depth<.001f) return {0,height};
        float y=.5f*height*(1.f-dot(p,settings.Up)/(tanHalf*depth));
        top=fminf(top,y);
        bottom=fmaxf(bottom,y);
    }
    int start=int(clamp(floorf(top)-1,0.f,float(height)));
    return {start,int(clamp(ceilf(bottom)+1,0.f,float(height)))-start};
}

bool render(unsigned int vbo, unsigned int rayTex)
{
    int blocks = (settings.count + THREADS - 1) / THREADS;
    if (settings.shaderType == Native)
    {
        if (blocks <= 0) return true;
        size_t bytes = (size_t)settings.count*sizeof(float4);
        if (!particleBuffer && !interopOK(cudaGraphicsGLRegisterBuffer(
                &particleBuffer, vbo, cudaGraphicsRegisterFlagsWriteDiscard),
                "register instances")) return false;
        float4* d_vbo = static_cast<float4*>(mapOutput(particleBuffer, bytes));
        if (!d_vbo) return false;
        cudaError_t err;
        const float3 forward = normalize(settings.Forward);
        const float3 center = {(settings.minX+settings.maxX)*0.5f,
                               (settings.minY+settings.maxY)*0.5f,
                               (settings.minZ+settings.maxz)*0.5f};
        const float centerDepth = dot(center-settings.campos,forward);
        const float extent = 0.5f*(fabsf(forward.x)*(settings.maxX-settings.minX)+
                                   fabsf(forward.y)*(settings.maxY-settings.minY)+
                                   fabsf(forward.z)*(settings.maxz-settings.minZ));
        const float diameter = settings.size*settings.sh /
            fmaxf(1.0f,fmaxf(centerDepth,1.0f)*tanf(settings.Fov*0.00872664626f));
        const float expectedOverlap = settings.count*diameter*diameter /
            fmaxf(settings.sw*settings.sh,1.0f);
        // One 8-bit radix pass is worthwhile when many opaque particles
        // overlap: front-to-back order lets hardware depth reject hidden ones.
        const bool sort = settings.count >= 80000 && expectedOverlap > 3.5f &&
            ensureDepthSort(settings.count,d_vbo);
        const float3 baseColor = {settings.particlecolorR,settings.particlecolorG,settings.particlecolorB};
        packCompactInstances<<<blocks,THREADS>>>(settings.count,positions,velocity,accelration,
            sort?s_depthInstances:d_vbo,sort?s_depthKeys:nullptr,forward,
            dot(center,forward)-extent,1.0f/fmaxf(2.0f*extent,0.001f),
            settings.heateffect,
            0.5f*settings.heatMultiplier*settings.fixedDt,
            expf(-settings.cold*settings.fixedDt),baseColor);
        err = cudaGetLastError();
        if (sort && err == cudaSuccess)
        {
            size_t tempBytes = s_depthSortBytes;
            err = cub::DeviceRadixSort::SortPairs(s_depthSortTemp,tempBytes,s_depthKeys,
                s_sortedDepthKeys,s_depthInstances,d_vbo,settings.count,0,8);
        }
        return finishOutput(particleBuffer, err);
    }

    if (settings.shaderType == RayMarcher)
    {
        if (!rayTex || settings.voxelSize <= 0.0f)
            return false;

        const int sw = (int)settings.sw, sh = (int)settings.sh;
        if (sw <= 0 || sh <= 0) return true;
        // Bounding-box changes made in another render mode may have changed
        // the dimensions without reallocating the original voxel buffer.
        reallocgrid();
        const int x = settings.x, y = settings.y, z = settings.z;
        if (!voxelgrid || !ensureRayGrid(x,y,z)) return false;
        const size_t voxelBytes = (size_t)x*y*z*sizeof(float);
        cudaError_t err = cudaMemset(voxelgrid,0,voxelBytes);
        if (err != cudaSuccess) return false;
        if (blocks > 0)
            splatVoxelsTrilinear<<<blocks,THREADS>>>(positions,voxelgrid,settings.voxelSize,x,y,z);
        const int tx=(x+RAY_TILE-1)/RAY_TILE, ty=(y+RAY_TILE-1)/RAY_TILE;
        const int tz=(z+RAY_TILE-1)/RAY_TILE;
        markRayTiles<<<(tx*ty*tz+7)/8,256>>>(voxelgrid,s_occupiedTiles,x,y,z,tx,ty,tz);
        err = cudaGetLastError();
        if (err != cudaSuccess) return false;

        if (s_densityTexture)
        {
            cudaMemcpy3DParms copy{};
            copy.srcPtr = make_cudaPitchedPtr(voxelgrid,(size_t)x*sizeof(float),(size_t)x*sizeof(float),y);
            copy.dstArray = s_densityArray;
            copy.extent = make_cudaExtent(x,y,z);
            copy.kind = cudaMemcpyDeviceToDevice;
            err = cudaMemcpy3DAsync(&copy);
            if (err != cudaSuccess) return false;
        }

        const float tanHalf = tanf(settings.Fov * 0.5f * 3.14159265f / 180.0f);
        rayRows = projectedRows(sh,tanHalf);
        if (!rayRows.count) return true;
        uchar4* d_pixels = rayPixels.map(sw, sh);
        if (!d_pixels) return false;
        const dim3 block(32,4), grid((sw+block.x-1)/block.x,(rayRows.count+block.y-1)/block.y);
        reymarch<<<grid,block>>>(d_pixels,voxelgrid,s_densityTexture,s_occupiedTiles,
            sw,sh,settings.campos,settings.Forward,settings.Right,settings.Up,
            (float)sw/(float)sh,x,y,z,settings.voxelSize,tanHalf,normalize(settings.sundir),
            rayRows.start);
        return rayPixels.present(rayTex, sw, rayRows.start, rayRows.count);
    }
   return true;
}


void reallocgrid()
{
    if (settings.voxelSize <= 0.0f) return;
    settings.x = (int)ceilf((settings.maxX-settings.minX)/settings.voxelSize);
    settings.y = (int)ceilf((settings.maxY-settings.minY)/settings.voxelSize);
    settings.z = (int)ceilf((settings.maxz-settings.minZ)/settings.voxelSize);
    if (settings.x < 1) settings.x = 1;
    if (settings.y < 1) settings.y = 1;
    if (settings.z < 1) settings.z = 1;
    const size_t bytes = (size_t)settings.x*settings.y*settings.z*sizeof(float);
    if (voxelgrid && voxelgrid == s_voxelAllocation && bytes <= s_voxelCapacity)
        return;
    releaseRayGrid();
    if (voxelgrid) cudaFree(voxelgrid);
    voxelgrid = nullptr;
    s_voxelAllocation = nullptr;
    s_voxelCapacity = 0;
    const cudaError_t err = cudaMalloc(&voxelgrid,bytes);
    if (err != cudaSuccess)
    {
        printf("ERROR: voxel grid allocation: %s\n",cudaGetErrorString(err));
        return;
    }
    s_voxelAllocation = voxelgrid;
    s_voxelCapacity = bytes;
}
