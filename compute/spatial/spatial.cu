#include <cuda_runtime.h>
#include "state.cuh"
#include <iostream>
#include <cub/cub.cuh>
#include "spatial.cuh"
#include "src/settings.cuh"
#include <cub/cub.cuh>

bool needresizing(int3 a, int3 b)
{
    return a.x > b.x || a.y > b.y || a.z > b.z;
}

bool resizegrid(float cellsize)
{

    float dimx = settings.maxX - settings.minX; // bounding box sizes
    float dimy = settings.maxY - settings.minY;
    float dimz = settings.maxz - settings.minZ;

    // calc cells in a dimensions
    int x = ceilf(grid_dimx / cellsize);
    int y = ceilf(grid_dimy / cellsize);
    int z = ceilf(grid_dimz / cellsize);

    if (!needresizing({x, y, z}, {max_grid_cellx, max_grid_celly, max_grid_cellz}))
        return false;
    freegrid();
    if (!initlizegrid(cellsize))
        return false;

    return true;
}

bool initlizegrid(float cellsize)
{

    grid_dimx = settings.maxX - settings.minX; // bounding box sizes
    grid_dimy = settings.maxY - settings.minY;
    grid_dimz = settings.maxz - settings.minZ;

    // calc cells in a dimensions
    grid_cellx = ceilf(grid_dimx / cellsize);
    grid_celly = ceilf(grid_dimy / cellsize);
    grid_cellz = ceilf(grid_dimz / cellsize);

    max_grid_cellx = grid_cellx * 2;
    max_grid_celly = grid_celly * 2;
    max_grid_cellz = grid_cellz * 2;

    total_cells = (size_t)max_grid_cellx * max_grid_celly * max_grid_cellz;

    if (!geterror("particle cell malloc", cudaMalloc(&particlecell, settings.maxparticles * sizeof(int))))
        return false;
    if (!geterror("sorted particle cell malloc", cudaMalloc(&sorted_particlecell, settings.maxparticles * sizeof(int))))
        return false;
    if (!geterror("particle index malloc", cudaMalloc(&particleindex, settings.maxparticles * sizeof(int))))
        return false;
    if (!geterror("sorted particle index malloc", cudaMalloc(&sorted_particleindex, settings.maxparticles * sizeof(int))))
        return false;
    if (!geterror("start index malloc", cudaMalloc(&startidx, total_cells * sizeof(int))))
        return false;
    if (!geterror("end index malloc", cudaMalloc(&endidx, total_cells * sizeof(int))))
        return false;

    cub::DeviceRadixSort::SortPairs(
        nullptr, sortbytes,
        particlecell, sorted_particlecell,
        particleindex, sorted_particleindex,
        settings.maxparticles);

    if (!geterror("sort temp malloc", cudaMalloc(&sorttemp, sortbytes)))
        return false;

    if (settings.debug)
    {
        printf("grid mem : %3f MB\n", ((settings.maxparticles * sizeof(int) * 4) + total_cells * 2 * sizeof(int) + sortbytes) / (1024.0f * 1024.0f));
    }
    syncstruct();

    return true;
}
void freegrid()
{
    cudaFree(particlecell);
    cudaFree(sorted_particlecell);
    cudaFree(particleindex);
    cudaFree(sorted_particleindex);
    cudaFree(startidx);
    cudaFree(endidx);
    cudaFree(sorttemp);
}

__device__ int getcellfrompos(float4 pos, float cellsize)
{
    float localx = pos.x - d.minX;
    float localy = pos.y - d.minY;
    float localz = pos.z - d.minZ;

    int ix = floorf(localx / cellsize);
    int iy = floorf(localy / cellsize);
    int iz = floorf(localz / cellsize);

    if (ix < 0 || ix >= d.grid_cellx ||
        iy < 0 || iy >= d.grid_celly ||
        iz < 0 || iz >= d.grid_cellz)
        return -1;

    return ix + iy * d.grid_cellx + iz * d.grid_cellx * d.grid_celly;
}
__device__ int getcellidx(int3 n)
{
    if (n.x < 0 || n.x >= d.grid_cellx ||
        n.y < 0 || n.y >= d.grid_celly ||
        n.z < 0 || n.z >= d.grid_cellz)
        return -1;
    return n.x + n.y * d.grid_cellx + n.z * d.grid_cellx * d.grid_celly;
}

__device__ int3 getcellcords(float4 pos, float cellsize)
{
    float localx = pos.x - d.minX;
    float localy = pos.y - d.minY;
    float localz = pos.z - d.minZ;

    int ix = floorf(localx / cellsize);
    int iy = floorf(localy / cellsize);
    int iz = floorf(localz / cellsize);

    return {ix, iy, iz};
}

__global__ void fillgrid(int n, float cellsize, float4 *pos, int *particlecell, int *particleindex)
{

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;

    particlecell[i] = getcellfrompos(pos[i], cellsize);
    particleindex[i] = i;
}

__global__ void apply_pridected_pos(int n, float dt, const float4 *__restrict__ pos, float4 *posout, const float4 *__restrict__ vel, float4 *velout, const float4 *__restrict__ accl, float4 *acclout, const int *__restrict__ sortsrc)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    int src = sortsrc[i];
    float4 p = pos[src];
    float4 v = vel[src];
    float4 a = accl[src];

    float x = p.x + v.x * dt;
    float y = p.y + v.y * dt;
    float z = p.z + v.z * dt;

    posout[i] = make_float4(x, y, z, p.w);
    velout[i] = v;
    acclout[i] = a;
}

__global__ void setbounds(int particleCount, size_t cellCount, const int *cells, int *startidx, int *endidx)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= particleCount)
        return;

    int c = cells[i];

    if (c < 0 || static_cast<size_t>(c) >= cellCount)
        return;

    if (i == 0 || cells[i - 1] != c)
    {
        startidx[c] = i;
    }

    if (i == particleCount - 1 || cells[i + 1] != c)
    {
        endidx[c] = i + 1;
    }
}

void build_grid(float cellsize, float dt)
{
    // temp
    cudaMemset(startidx, -1, total_cells * sizeof(int));
    cudaMemset(endidx, -1, total_cells * sizeof(int));

    int threads = settings.count > 1024 ? 1024 : settings.count;
    int blocks = (settings.count + threads - 1) / threads;
    fillgrid<<<blocks, threads>>>(settings.count, cellsize, positions, particlecell, particleindex);

    cub::DeviceRadixSort::SortPairs(
        sorttemp, sortbytes,
        particlecell, sorted_particlecell,
        particleindex, sorted_particleindex,
        settings.count);

    setbounds<<<blocks, threads>>>(settings.count, total_cells, sorted_particlecell, startidx, endidx);

    apply_pridected_pos<<<blocks, threads>>>(settings.count, dt, positions, positions_sorted, velocity, velocity_sorted, accelration, accelration_sorted, sorted_particleindex);
}
