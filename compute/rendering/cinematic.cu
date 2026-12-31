#include <glad/glad.h>
#include "cinematic.cuh"
#include "cinematic/controls.h"
#include "state.cuh"
#include "helpers.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include "render.cuh"

CinemaOptions cinema;
CinemaProgress progress;

namespace film {
constexpr int tile = 8;
constexpr int lightSize = 1024;
constexpr float pi = 3.14159265f;

struct Scene {
    cudaTextureObject_t field;
    unsigned char* uniform;
    float4* light;
    int nx, ny, nz;
    float3 lo, hi;
    float cell, step, radius, threshold;
    float3 eye, forward, right, up, sun, sunlight;
    float tangent, power, floorY, floorMinX, floorMaxX, floorMinZ, floorMaxZ;
    float3 extinction, scatter;
    int width, height, bounces;
};

__device__ float3 product(float3 a, float3 b) {
    return {a.x*b.x,a.y*b.y,a.z*b.z};
}
__device__ float3 blend(float3 a, float3 b, float t) { return a+(b-a)*t; }
__device__ float3 attenuate(float3 k, float t) {
    return {expf(-k.x*t),expf(-k.y*t),expf(-k.z*t)};
}
__device__ unsigned hash32(unsigned x) {
    x ^= x >> 16; x *= 0x7feb352du;
    x ^= x >> 15; x *= 0x846ca68bu;
    return x ^ (x >> 16);
}
__device__ float random01(unsigned& state) {
    state = hash32(state+0x9e3779b9u);
    return (state >> 8)*0x1p-24f;
}

// The same horizon, Rayleigh gradient, Mie lobe and disk as sky.frag.
// Keep solar radiance in HDR until the final display transform.
__device__ float3 environment(const Scene& s, float3 v) {
    float mu = __saturatef(dot(v,s.sun));
    float3 horizon = blend({.9f,.5f,.2f},{.7f,.8f,.9f},__saturatef(s.sun.y+.3f));
    float3 sky = blend(horizon,{.1f,.3f,.8f},sqrtf(__saturatef(v.y)));
    float glow = powf(mu,8.f)*.4f*s.power;
    if (mu > .9997f && s.power>0) return s.sunlight*42.f;
    return product(sky,sky)*.85f+float3{1.f,.8f,.5f}*glow;
}

// Compact, C3-continuous splats, independent of the simulation's density
// values. The peak of one splat exceeds the isovalue even for a lone drop.
__global__ void reconstruct(Scene s, float* grid, const float4* particles, int first, int end) {
    int i = first+blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=end) return;
    float4 p = particles[i];
    float3 q = (float3{p.x,p.y,p.z}-s.lo)/s.cell + (-.5f);
    float r = s.radius/s.cell;
    int x0=max(0,__float2int_ru(q.x-r)), x1=min(s.nx-1,__float2int_rd(q.x+r));
    int y0=max(0,__float2int_ru(q.y-r)), y1=min(s.ny-1,__float2int_rd(q.y+r));
    int z0=max(0,__float2int_ru(q.z-r)), z1=min(s.nz-1,__float2int_rd(q.z+r));
    for(int z=z0; z<=z1; ++z)
        for(int y=y0; y<=y1; ++y) {
            float yz=(z-q.z)*(z-q.z)+(y-q.y)*(y-q.y);
            for(int x=x0; x<=x1; ++x) {
                float w=1.f-((x-q.x)*(x-q.x)+yz)/(r*r);
                if(w>0) atomicAdd(grid+(z*s.ny+y)*s.nx+x,w*w*w*w);
            }
        }
}

// Classify both air and water interiors. Include the interpolation halo.
__global__ void classify(Scene s, const float* grid) {
    int x=blockIdx.x*tile, y=blockIdx.y*tile, z=blockIdx.z*tile;
    bool air=false, water=false;
    for(int i=threadIdx.x;i<1000;i+=blockDim.x) {
        int a=x+i%10-1, b=y+i/10%10-1, c=z+i/100-1;
        float f=0;
        if(unsigned(a)<s.nx && unsigned(b)<s.ny && unsigned(c)<s.nz)
            f=grid[(c*s.ny+b)*s.nx+a];
        air |= f<s.threshold;
        water |= f>=s.threshold;
    }
    int mixedAir=__syncthreads_or(air), mixedWater=__syncthreads_or(water);
    if(!threadIdx.x) s.uniform[(blockIdx.z*gridDim.y+blockIdx.y)*gridDim.x+blockIdx.x]
        = mixedAir && mixedWater ? 0 : (mixedWater ? 2 : 1);
}

__device__ float density(const Scene& s, float3 p) {
    float3 q=(p-s.lo)/s.cell;
    return tex3D<float>(s.field,q.x,q.y,q.z);
}
__device__ float3 normalAt(const Scene& s, float3 p) {
    float h=fmaxf(s.cell,.24f*s.radius);
    float3 dx={h,0,0},dy={0,h,0},dz={0,0,h};
    return normalize(float3{density(s,p-dx)-density(s,p+dx),
                            density(s,p-dy)-density(s,p+dy),
                            density(s,p-dz)-density(s,p+dz)});
}

__device__ float safeInv(float x) {
    return 1.f/(fabsf(x)>1e-8f ? x : copysignf(1e-8f,x));
}
__device__ float boundary(float p,float v,int k) {
    return ((k+(v>0))*tile-p)*v;
}

// Search for the next change of medium, stopping at the scene floor.
// All distances including secondary paths are measured in world units.
__device__ bool intersect(const Scene& s, float3 o, float3 v, bool inside, float& end) {
    float3 inv={safeInv(v.x),safeInv(v.y),safeInv(v.z)};
    float3 a=product(s.lo-o,inv), b=product(s.hi-o,inv);
    float t=fmaxf(0.f,fmaxf(fminf(a.x,b.x),fmaxf(fminf(a.y,b.y),fminf(a.z,b.z))));
    float stop=fminf(end,fminf(fmaxf(a.x,b.x),fminf(fmaxf(a.y,b.y),fmaxf(a.z,b.z))));
    if(t>=stop) return false;
    int tx=(s.nx+tile-1)/tile,ty=(s.ny+tile-1)/tile,tz=(s.nz+tile-1)/tile;
    float last=t;
    for(int iteration=0;t<stop && iteration<16384;++iteration) {
        float3 q=(o+v*t-s.lo)/s.cell;
        int x=min(tx-1,max(0,int(q.x/tile))),y=min(ty-1,max(0,int(q.y/tile))),z=min(tz-1,max(0,int(q.z/tile)));
        int kind=s.uniform[(z*ty+y)*tx+x];
        if(kind==(inside?2:1)) {
            float jump=fminf(boundary(q.x,inv.x,x),fminf(boundary(q.y,inv.y,y),boundary(q.z,inv.z,z)));
            last=t;
            t+=fmaxf(.001f,s.cell*jump+.0005f);
            continue;
        }
        float f=tex3D<float>(s.field,q.x,q.y,q.z);
        if((f>=s.threshold)!=inside) {
            float hi=t;
            for(int i=0;i<9;++i) {
                float mid=(last+hi)*.5f;
                if((density(s,o+v*mid)>=s.threshold)==inside) last=mid;
                else hi=mid;
            }
            end=(last+hi)*.5f;
            return true;
        }
        last=t;
        t+=s.step*(fabsf(f-s.threshold)>.48f ? 1.65f : 1.f);
    }
    return false;
}

struct Interface {
    float3 n, reflected, transmitted;
    float fresnel;
};
__device__ Interface optics(const Scene& s,float3 p,float3 v,bool inside) {
    float3 n=normalAt(s,p);
    if(dot(n,n)<.5f) n=-v;
    if(dot(n,v)>0) n=-n;
    float c=__saturatef(-dot(n,v)), eta=inside?1.333f:1.f/1.333f;
    float k=1.f-eta*eta*(1.f-c*c);
    Interface hit={n,normalize(v+n*(2*c)),{},1.f};
    if(k>0) {
        float ct=sqrtf(k);
        float rs=(eta*c-ct)/(eta*c+ct);
        float rp=(c-eta*ct)/(c+eta*ct);
        hit.fresnel=.5f*(rs*rs+rp*rp);
        hit.transmitted=normalize(v*eta+n*(eta*c-ct));
    }
    return hit;
}

__device__ float floorDistance(const Scene& s,float3 p,float3 v) {
    if(v.y>=-1e-6f) return 1e8f;
    float t=(s.floorY-p.y)/v.y;
    float3 q=p+v*t;
    return t>0 && q.x>=s.floorMinX && q.x<=s.floorMaxX && q.z>=s.floorMinZ && q.z<=s.floorMaxZ ? t : 1e8f;
}

__device__ float2 lightUV(const Scene& s,float3 p) {
    return {(p.x-s.floorMinX)*lightSize/(s.floorMaxX-s.floorMinX)-.5f,
            (p.z-s.floorMinZ)*lightSize/(s.floorMaxZ-s.floorMinZ)-.5f};
}

// Trace a stratified bundle from the finite solar disk. Remove blocked
// direct flux and deposit refracted flux where the paths reach the floor.
__global__ void sunlightMap(Scene s,int start,int strata) {
    int i=start+blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=lightSize*lightSize) return;
    int x=i%lightSize,z=i/lightSize;
    unsigned seed=hash32(i);
    float3 side=normalize(float3{s.sun.y,-s.sun.x,0});
    float3 up={-s.sun.z*side.y,s.sun.z*side.x,s.sun.x*side.y-s.sun.y*side.x};
    for(int j=0;j<strata;j++) {
        float phi=random01(seed)*2*pi, r=.02449f*sqrtf(random01(seed));
        float3 v=-normalize(s.sun+(side*cosf(phi)+up*sinf(phi))*r);
        if(v.y>=-.001f) continue;
        float3 target={lerp(s.floorMinX,s.floorMaxX,(x+random01(seed))/lightSize),s.floorY,
                       lerp(s.floorMinZ,s.floorMaxZ,(z+random01(seed))/lightSize)};
        float travel=(s.hi.y-s.floorY+1)/-v.y;
        float3 p=target-v*travel;
        float t=travel;
        if(!intersect(s,p,v,false,t)) continue;
        atomicAdd(&s.light[i].w,1.f/strata);
        bool inside=false;
        float3 flux={1.f,1.f,1.f};
        for(int depth=0;depth<4;++depth) {
            p+=v*t;
            Interface hit=optics(s,p,v,inside);
            if(hit.fresnel>=1.f) break;
            flux*=1-hit.fresnel;
            inside=!inside;
            v=hit.transmitted;
            p-=hit.n*(.025f*s.cell);
            t=floorDistance(s,p,v);
            bool more=intersect(s,p,v,inside,t);
            if(inside) flux=product(flux,attenuate(s.extinction,t));
            if(more) continue;
            if(t<1e7f) {
                float2 uv=lightUV(s,p+v*t);
                int a=floorf(uv.x),b=floorf(uv.y);
                for(int k=0;k<4;k++) {
                    int u=a+(k&1),w=b+(k>>1);
                    if(unsigned(u)>=lightSize || unsigned(w)>=lightSize) continue;
                    float weight=(1-fabsf(uv.x-u))*(1-fabsf(uv.y-w))/strata;
                    float4* pixel=s.light+w*lightSize+u;
                    atomicAdd(&pixel->x,weight*flux.x);
                    atomicAdd(&pixel->y,weight*flux.y);
                    atomicAdd(&pixel->z,weight*flux.z);
                }
            }
            break;
        }
    }
}

__device__ float3 floorLight(const Scene& s,float3 p) {
    float2 uv=lightUV(s,p);
    int x=__float2int_rn(uv.x),y=__float2int_rn(uv.y);
    float3 sun={};
    float total=0.f;
    for(int j=-1;j<=1;++j)
        for(int i=-1;i<=1;++i) {
            int a=min(lightSize-1,max(0,x+i)),b=min(lightSize-1,max(0,y+j));
            float4 f=s.light[b*lightSize+a];
            float w=(1.5f-fabsf(x+i-uv.x))*(1.5f-fabsf(y+j-uv.y));
            sun+=(float3{f.x,f.y,f.z}+(1.f-f.w))*w;
            total+=w;
        }
    int u=floorf(p.x/d.tilesize),v=floorf(p.z/d.tilesize);
    float3 base=p.x>d.centerx ? (p.z>d.centerz?d.col4:d.col1) : (p.z>d.centerz?d.col3:d.col2);
    float rnd=sinf(u*127.1f+v*311.7f)*43758.5453f;
    base=base*(((u+v)&1)?.85f:1.1f)+(rnd-floorf(rnd)-.5f)*d.variationStrength;
    float3 direct=product(sun,s.sunlight)*(fmaxf(s.sun.y,0.f)/total);
    float3 indirect=blend({.9f,.5f,.2f},{.35f,.54f,.8f},__saturatef(s.sun.y+.3f))*.155f;
    return product(base,direct+indirect);
}

// Integrate single scattering along each submerged segment. Estimate the
// incident solar path from the midpoint, including intervening water.
__device__ float3 segment(const Scene& s,float3 o,float3 v,float t,float3& weight) {
    float3 tr=attenuate(s.extinction,t);
    float depth=1e8f;
    float3 midpoint=o+v*(.5f*t);
    float3 light=blend({.32f,.22f,.14f},{.12f,.3f,.64f},__saturatef(s.sun.y+.3f))*.35f;
    if(s.power>0 && intersect(s,midpoint,s.sun,true,depth)) {
        float3 surface=midpoint+s.sun*depth;
        float cosine=__saturatef(dot(normalAt(s,surface),s.sun));
        float farther=1e8f;
        if(!intersect(s,surface+s.sun*(s.cell*.05f),s.sun,false,farther))
            light+=product(s.sunlight,attenuate(s.extinction,depth))*(.75f*cosine);
    }
    float3 result=product(product(weight,s.scatter),product(light,float3{1,1,1}-tr));
    weight=product(weight,tr);
    return result;
}

// Split the first interface deterministically so even small Fresnel
// reflections are resolved. Sample subsequent branches by Fresnel weight.
__device__ float3 trace(const Scene& s, float3 dir,unsigned& seed,float& distance) {
    float3 result={}, origin=s.eye;
    bool submerged=density(s,origin)>=s.threshold;
    distance=floorDistance(s,origin,dir);
    bool hit=intersect(s,origin,dir,submerged,distance);
    float3 throughput={1,1,1};
    if(submerged && distance<1e7f)
        result+=segment(s,origin,dir,distance,throughput);
    if(!hit) return result+product(throughput,distance<1e7f ?
        floorLight(s,origin+dir*distance) : environment(s,dir));

    float3 point=origin+dir*distance;
    Interface first=optics(s,point,dir,submerged);
    for(int branch=0;branch<2;branch++) {
        float3 weight=throughput*(branch ? 1.f-first.fresnel : first.fresnel);
        if(dot(weight,weight)<1e-12f) continue;
        float3 v=branch ? first.transmitted : first.reflected;
        bool inside=submerged!=bool(branch);
        float3 p=point+first.n*((branch?-.025f:.025f)*s.cell);
        for(int bounce=1;;++bounce) {
            float t=floorDistance(s,p,v);
            bool water=intersect(s,p,v,inside,t);
            if(inside && t<1e7f) result+=segment(s,p,v,t,weight);
            if(!water) {
                result+=product(weight,t<1e7f ? floorLight(s,p+v*t) : environment(s,v));
                break;
            }
            if(bounce>=s.bounces) break;
            p+=v*t;
            Interface h=optics(s,p,v,inside);
            bool reflect=random01(seed)<h.fresnel;
            v=reflect?h.reflected:h.transmitted;
            if(!reflect) inside=!inside;
            p+=h.n*((reflect?.025f:-.025f)*s.cell);
            if(bounce>=4) {
                float survival=clamp(fmaxf(weight.x,fmaxf(weight.y,weight.z)),.12f,.98f);
                if(random01(seed)>survival) break;
                weight=weight/survival;
            }
        }
    }
    return result;
}

__global__ void integrate(Scene s,float4* sums,int sample,int start) {
    int i=start+blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=s.width*s.height) return;
    unsigned seed=hash32(i);
    // Scrambled low-discrepancy samples repeat across frames to limit shimmer.
    float a=random01(seed)+sample*.754877666f;
    float b=random01(seed)+sample*.569840296f;
    seed=hash32(seed+sample);
    float u=(2.f*(i%s.width+(a-floorf(a)))-s.width)*s.tangent/s.height;
    float v=(s.height-2.f*(i/s.width+(b-floorf(b))))*s.tangent/s.height;
    float distance;
    float3 color=trace(s,normalize(s.forward+s.right*u+s.up*v),seed,distance);
    float4 old=sample?sums[i]:float4{};
    sums[i]={old.x+color.x,old.y+color.y,old.z+color.z,sample?old.w:distance};
}

__device__ unsigned char display(float x) {
    x=fmaxf(0,x);
    float y=__saturatef((x*(2.51f*x+.03f))/(x*(2.43f*x+.59f)+.14f));
    float srgb=y<.0031308f?12.92f*y:1.055f*powf(y,1.f/2.4f)-.055f;
    return (unsigned char)(255.f*srgb+.5f);
}
__global__ void resolve(Scene s,const float4* sums,uchar4* image,float scale,bool denoise) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=s.width*s.height) return;
    float4 c=sums[i];
    float3 base=float3{c.x,c.y,c.z}*scale, rgb=base;
    float sum=1;
    if(denoise) {
        int x=i%s.width,y=i/s.width;
        for(int b=-2;b<=2;++b) for(int a=-2;a<=2;++a) {
            if((!a&&!b)||unsigned(x+a)>=s.width||unsigned(y+b)>=s.height) continue;
            float4 q=sums[i+b*s.width+a];
            float3 other=float3{q.x,q.y,q.z}*scale;
            float3 delta=base-other;
            float w=expf(-.65f*(a*a+b*b)-fabsf(q.w-c.w)/s.radius-
                         dot(delta,delta)/(.004f+.08f*dot(base,base)));
            rgb+=other*w;
            sum+=w;
        }
    }
    rgb=rgb/sum;
    image[i]={display(rgb.x),display(rgb.y),display(rgb.z),255};
}

Scene scene{};
float *grid=nullptr;
cudaArray_t array=nullptr;
float4* sums=nullptr;
InteropPixels output;
int textureWidth=0, textureHeight=0;
GLuint texture=0;
int pixels=0,lightIndex=0;
bool hasFrame=false;
constexpr int batch=32768;

bool check(cudaError_t err) {
    if(err==cudaSuccess) return true;
    progress.error=cudaGetErrorString(err);
    fprintf(stderr,"Cinematic: %s\n",progress.error);
    return false;
}

void freeField() {
    if(scene.field) cudaDestroyTextureObject(scene.field);
    if(array) cudaFreeArray(array);
    if(grid) cudaFree(grid);
    if(scene.uniform) cudaFree(scene.uniform);
    scene.field=0;
    array=nullptr;
    grid=nullptr;
    scene.uniform=nullptr;
}

bool prepare(Scene& s) {
    const int count=cinema.width*cinema.height;
    if(pixels!=count || !sums) {
        if(sums) cudaFree(sums);
        sums=nullptr;
        if(!check(cudaMalloc(&sums,count*sizeof(float4)))) return false;
        pixels=count;
    }
    if(!s.light && !check(cudaMalloc(&s.light,lightSize*lightSize*sizeof(float4)))) return false;
    if(!check(cudaMemset(s.light,0,lightSize*lightSize*sizeof(float4)))) return false;
    s.radius=settings.h*filmControl.radius;
    s.threshold=filmControl.threshold;
    float pad=s.radius+2*cinema.voxel;
    s.lo={settings.minX-pad,settings.minY-pad,settings.minZ-pad};
    s.hi={settings.maxX+pad,settings.maxY+pad,settings.maxz+pad};
    s.cell=fmaxf(cinema.voxel,s.radius/16);
    float3 span=s.hi-s.lo;
    if(!(span.x>0 && span.y>0 && span.z>0 && s.radius>0) ||
       !std::isfinite(span.x+span.y+span.z)) {
        progress.error="Invalid world bounds or smoothing radius.";
        return false;
    }
    // The scratch grid and filtered 3D array together use at most 384 MiB.
    while((double)ceilf(span.x/s.cell)*ceilf(span.y/s.cell)*ceilf(span.z/s.cell)>48*1024*1024 ||
          fmaxf(span.x,fmaxf(span.y,span.z))>2048*s.cell)
        s.cell*=1.12f;
    int x=ceilf(span.x/s.cell),y=ceilf(span.y/s.cell),z=ceilf(span.z/s.cell);
    size_t bytes=size_t(x)*y*z*sizeof(float);
    dim3 blocks((x+tile-1)/tile,(y+tile-1)/tile,(z+tile-1)/tile);
    size_t tiles=blocks.x*blocks.y*blocks.z;
    if(s.nx!=x||s.ny!=y||s.nz!=z||!s.field) {
        freeField();
        size_t avail,total;
        if(!check(cudaMemGetInfo(&avail,&total))) return false;
        if(bytes*2+tiles+128*1024*1024>avail) {
            progress.error="Low VRAM. Increase voxel size or reduce resolution.";
            return false;
        }
        s.nx=x;s.ny=y;s.nz=z;
        cudaChannelFormatDesc channel=cudaCreateChannelDesc<float>();
        if(!check(cudaMalloc(&grid,bytes)) || !check(cudaMalloc(&s.uniform,tiles)) ||
           !check(cudaMalloc3DArray(&array,&channel,make_cudaExtent(x,y,z)))) return false;
        cudaResourceDesc resource{};
        resource.resType=cudaResourceTypeArray;
        resource.res.array.array=array;
        cudaTextureDesc desc{};
        desc.filterMode=cudaFilterModeLinear;
        for(int i=0;i<3;++i) desc.addressMode[i]=cudaAddressModeBorder;
        if(!check(cudaCreateTextureObject(&s.field,&resource,&desc,nullptr))) return false;
    }
    progress.voxel=s.cell;
    progress.bytes=2*bytes+tiles+count*20ull+lightSize*lightSize*16ull;
    s.step=fminf(cinema.march,s.cell*.9f);
    if(!check(cudaMemset(grid,0,bytes))) return false;
    for(int i=0;i<settings.count;i+=batch) {
        int end=std::min(settings.count,i+batch);
        reconstruct<<<(end-i+127)/128,128>>>(s,grid,positions,i,end);
        if(!check(cudaGetLastError())) return false;
    }
    classify<<<blocks,256>>>(s,grid);
    if(!check(cudaGetLastError())) return false;
    cudaMemcpy3DParms copy{};
    copy.srcPtr=make_cudaPitchedPtr(grid,x*sizeof(float),x*sizeof(float),y);
    copy.dstArray=array;
    copy.extent=make_cudaExtent(x,y,z);
    copy.kind=cudaMemcpyDeviceToDevice;
    return check(cudaMemcpy3D(&copy));
}

void publish() {
    // Keep the previous frame visible throughout accumulation. Only map the
    // output buffer when a preview or a completed frame is ready to resolve.
    if(textureWidth!=scene.width || textureHeight!=scene.height) {
        if(!texture) glGenTextures(1,&texture);
        glBindTexture(GL_TEXTURE_2D,texture);
        glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAG_FILTER,GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_S,GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_T,GL_CLAMP_TO_EDGE);
        glTexImage2D(GL_TEXTURE_2D,0,GL_RGBA8,scene.width,scene.height,0,GL_RGBA,GL_UNSIGNED_BYTE,nullptr);
        glBindTexture(GL_TEXTURE_2D,0);
        if(glGetError()!=GL_NO_ERROR) {
            progress.error="Could not allocate the display texture. Reduce resolution.";
            return;
        }
        textureWidth=scene.width;
        textureHeight=scene.height;
    }

    uchar4* rgba=output.map(scene.width,scene.height);
    if(!rgba) {
        progress.error="Could not map the cinematic CUDA/OpenGL buffer.";
        return;
    }
    resolve<<<(pixels+255)/256,256>>>(scene,sums,rgba,exp2f(cinema.exposure)/progress.sample,cinema.denoise);
    if(!output.present(texture,scene.width,0,scene.height))
        progress.error="Could not display the cinematic CUDA/OpenGL buffer.";
}
} // namespace film

unsigned int cinemaTexture() { return film::texture; }

void releaseCinema() {
    using namespace film;
    freeField();
    if(scene.light) cudaFree(scene.light);
    if(sums) cudaFree(sums);
    output.release();
    if(texture) glDeleteTextures(1,&film::texture);
    scene={};
    sums=nullptr;
    textureWidth=textureHeight=0;
    film::texture=0;
    pixels=0;
    hasFrame=false;
}

void beginCinemaFrame() {
    using namespace film;
    progress.sample=progress.pixel=lightIndex=0;
    progress.complete=progress.dirty=false;
    progress.error=nullptr;
    Scene& s=scene;
    s.eye=settings.campos;
    s.forward=settings.Forward;
    s.right=settings.Right;
    s.up=settings.Up;
    s.tangent=tanf(settings.Fov*pi/360.f);
    s.sun=normalize(settings.sundir);
    s.power=settings.sunIntensity*clamp(s.sun.y*20.f,0.f,1.f);
    s.sunlight=(float3{1.f,.72f,.46f}+(float3{1.f,.97f,.9f}-float3{1.f,.72f,.46f})*
                clamp(s.sun.y*2.f,0.f,1.f))*(s.power*.66f);
    s.width=cinema.width;
    s.height=cinema.height;
    s.bounces=cinema.bounces;
    s.floorY=settings.minY-1.f;
    s.floorMinX=settings.floorboun_x; s.floorMaxX=settings.floorbounx;
    s.floorMinZ=settings.floorboun_z; s.floorMaxZ=settings.floorbounz;
    s.extinction=float3{.105f,.037f,.021f}*cinema.absorption+(.004f*cinema.scatter);
    s.scatter=float3{.012f,.095f,.155f}*cinema.scatter;
    if(!prepare(s)) return;
    if(s.power<=0) lightIndex=lightSize*lightSize;
}

void sampleCinema() {
    using namespace film;
    if(progress.error || progress.complete) return;
    if(lightIndex<lightSize*lightSize) {
        sunlightMap<<<batch/128,128>>>(scene,lightIndex,cinema.samples>=64?8:4);
        lightIndex+=batch;
    } else {
        integrate<<<batch/128,128>>>(scene,sums,progress.sample,progress.pixel);
        progress.pixel+=batch;
        if(progress.pixel>=pixels) {
            progress.pixel=0;
            ++progress.sample;
            progress.complete=progress.sample>=cinema.samples;
            if(progress.complete || (!hasFrame && (progress.sample&(progress.sample-1))==0))
                publish();
            hasFrame|=progress.complete;
        }
    }
    if(check(cudaGetLastError())) check(cudaStreamSynchronize(0));
}

