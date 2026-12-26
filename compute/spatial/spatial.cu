#include <cuda_runtime.h>
#include "state.cuh"
#include <iostream>
#include <cub/cub.cuh>
#include "spatial.cuh"
#include "src/settings.cuh"
#include <cub/cub.cuh>

bool initlizegrid(float cellsize)
{
    // calulate grid dimensions

    grid_dimx = settings.maxX - settings.minX; // bounding box sizes
    grid_dimy = settings.maxY - settings.minY;
    grid_dimz = settings.maxz - settings.minZ;

    // calc cells in a dimensions
    grid_cellx = ceilf(grid_dimx / cellsize);
    grid_celly = ceilf(grid_dimy / cellsize);
    grid_cellz = ceilf(grid_dimz / cellsize);

    total_cells = (size_t)grid_cellx * grid_celly * grid_cellz;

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
    syncstruct();

    return true;
}
void freegrid()
{
    cudaFree(particlecell);
    cudaFree(particleindex);
    cudaFree(startidx);
    cudaFree(endidx);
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

__global__ void apply_pridected_pos(int n, float dt, float4 *pos, float4 *pos_out, float4 *vel)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;

    float4 p = pos[i];
    float4 v = vel[i];

    float x = p.x + v.x * dt;
    float y = p.y + v.y * dt;
    float z = p.z + v.z * dt;

    pos_out[i] = make_float4(x, y, z, p.w);
}




void build_grid(float cellsize, float dt)
{

    int threads = 1024;
    int blocks = (settings.count + 1023) / 1024;
    fillgrid<<<blocks, threads>>>(settings.count, cellsize, positions, particlecell, particleindex);

    cub::DeviceRadixSort::SortPairs(
        sorttemp, sortbytes,
        particlecell, sorted_particlecell,
        particleindex, sorted_particleindex,
        settings.count);

    
    
         

    apply_pridected_pos<<<blocks, threads>>>(settings.count, dt, positions, positions_sorted, velocity);
}