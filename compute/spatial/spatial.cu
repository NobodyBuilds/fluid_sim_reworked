#include <cuda_runtime.h>
#include "state.cuh"
#include <iostream>
#include <cub/cub.cuh>
#include "spatial.cuh"

int *d_cellStart = nullptr;
int *d_cellEnd = nullptr;
int *d_particleHash = nullptr;
int *d_particleIndex = nullptr;
int HASH_TABLE_SIZE = 0;
void *d_sortTempStorage = nullptr;
size_t sortTempBytes = 0;
int *d_particleHash_alt = nullptr;
int *d_particleIndex_alt = nullptr;

extern "C" bool initDynamicGrid(int maxParticles)
{
    HASH_TABLE_SIZE = 1;
    while (HASH_TABLE_SIZE < maxParticles * 2)
        HASH_TABLE_SIZE <<= 1;

    if (!geterror("cell start malloc", cudaMalloc(&d_cellStart, HASH_TABLE_SIZE * sizeof(int))))
        return false;
    if (!geterror(" cell end malloc ", cudaMalloc(&d_cellEnd, HASH_TABLE_SIZE * sizeof(int))))
        return false;
    if (!geterror(" particle hash malloc ", cudaMalloc(&d_particleHash, maxParticles * sizeof(int))))
        return false;
    if (!geterror(" particle index malloc ", cudaMalloc(&d_particleIndex, maxParticles * sizeof(int))))
        return false;

    cudaMemset(d_cellStart, -1, HASH_TABLE_SIZE * sizeof(int));
    cudaMemset(d_cellEnd, -1, HASH_TABLE_SIZE * sizeof(int));

    cudaMalloc(&d_particleHash_alt, maxParticles * sizeof(int));
    cudaMalloc(&d_particleIndex_alt, maxParticles * sizeof(int));

    cub::DeviceRadixSort::SortPairs(
        nullptr, sortTempBytes,
        (int *)nullptr, (int *)nullptr,
        (int *)nullptr, (int *)nullptr,
        maxParticles);

    cudaMalloc(&d_sortTempStorage, sortTempBytes);

    return true;
}
extern "C" void freeDynamicGrid()
{
    // cudaFree(d_hashTable);
    cudaFree(d_cellStart);
    cudaFree(d_cellEnd);
    cudaFree(d_particleHash);
    cudaFree(d_particleIndex);

    cudaFree(d_particleHash_alt);
    cudaFree(d_particleIndex_alt);
    cudaFree(d_sortTempStorage);
    d_particleHash_alt = nullptr;
    d_particleIndex_alt = nullptr;
    d_sortTempStorage = nullptr;
    sortTempBytes = 0;

    d_cellStart = nullptr;
    d_cellEnd = nullptr;
    d_particleHash = nullptr;
    d_particleIndex = nullptr;
}

__global__ void computeHashKernel(
    int numParticles,
    float cellSize,
    const float4 *__restrict__ pos,
    int *particleHash,
    int *particleIndex,
    int hs)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= numParticles)
        return;

    float x = pos[i].x;
    float y = pos[i].y;
    float z = pos[i].z;

    // Check for NaN
    if (isnan(x) || isnan(y) || isnan(z))
    {
        particleHash[i] = 0xFFFFFFFF; // Invalid hash
        particleIndex[i] = i;
        printf("WARNING nan positions\n");
        return;
    }

    // Compute hash
    unsigned int hash = getHashFromPos(x, y, z, cellSize, hs);

    particleHash[i] = hash;
    particleIndex[i] = i; // Store original index
}

__global__ void findCellBoundariesKernel(
    int numParticles,
    int *particleHash,
    int *cellStart,
    int *cellEnd)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= numParticles)
        return;

    unsigned int hash = particleHash[i];

    unsigned int prevHash = (i > 0) ? particleHash[i - 1] : 0xFFFFFFFF;

    if (hash != prevHash)
    {
        // Start of new cell
        cellStart[hash] = i;
        if (i > 0)
        {
            cellEnd[prevHash] = i;
        }
    }

    if (i == numParticles - 1)
    {
        cellEnd[hash] = numParticles;
    }
}
__global__ void reorderParticlesKernel(
    int n, float dt,
    const int *__restrict__ sortedIndex, // d_particleIndex (after CUB sort)
    const float4 *__restrict__ posIn,
    const float4 *__restrict__ velIn,
    const float4 *__restrict__ aclIn,

    float4 *posOut,
    float4 *velOut,
    float4 *aclOut

)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;

    int src = sortedIndex[i]; // where this particle CAME from in the original array
    float4 pi = __ldg(&posIn[src]);
    float4 vi = __ldg(&velIn[src]);
    float4 ai = __ldg(&aclIn[src]);
    // using pridicted positiopn into sorted arrays for density and pressure kernel  and help in stability
    // directly writeing to sorted arrays to avoid extra copy and also we will be using predicted position for density and pressure calculation which will help in stability
    float px = pi.x + vi.x * dt;
    float py = pi.y + vi.y * dt;
    float pz = pi.z + vi.z * dt;

    posOut[i] = {px, py, pz, pi.w};
    velOut[i] = vi;
    aclOut[i] = ai;
}

__global__ void clearActiveCellsKernel(
    int numParticles,
    const int *__restrict__ particleHash, // sorted hashes from LAST frame
    int *cellStart,
    int *cellEnd)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= numParticles)
        return;

    // Each thread clears its own hash bucket.
    // Duplicate writes (multiple particles same cell) are harmless — idempotent.
    unsigned int h = (unsigned int)particleHash[i];
    cellStart[h] = -1;
    cellEnd[h] = -1;
}

void buildDynamicGrid(

    float cellSize,
    const float4 *__restrict__ pos, float dt

)
{
    int blocks = (settings.count + THREADS - 1) / THREADS;
    int numParticles = settings.count;
    if (numParticles <= 0)
    {
        printf("WARNING: buildDynamicGrid called with %d particles\n", numParticles);
        return;
    }

    if (settings.first_grid_build)
    {
        cudaMemset(d_cellStart, -1, HASH_TABLE_SIZE * sizeof(int));
        cudaMemset(d_cellEnd, -1, HASH_TABLE_SIZE * sizeof(int));
        settings.first_grid_build = false;
    }
    else
    {
        // d_particleHash still holds last frame's sorted hashes — perfect
        clearActiveCellsKernel<<<blocks, THREADS>>>(
            numParticles, d_particleHash, d_cellStart, d_cellEnd);
    }
    computeHashKernel<<<blocks, THREADS>>>(numParticles, cellSize, pos, d_particleHash, d_particleIndex, HASH_TABLE_SIZE);

    // sorting

    cub::DeviceRadixSort::SortPairs(
        d_sortTempStorage, sortTempBytes,
        d_particleHash, d_particleHash_alt,
        d_particleIndex, d_particleIndex_alt,
        settings.count);
    std::swap(d_particleHash, d_particleHash_alt);
    std::swap(d_particleIndex, d_particleIndex_alt);

    if (d_particleHash == nullptr || d_particleIndex == nullptr)
    {
        printf("ERROR: Null pointers in grid sort!\n");
        return;
    }

    findCellBoundariesKernel<<<blocks, THREADS>>>(numParticles, d_particleHash, d_cellStart, d_cellEnd);
    // sorteding arrays
    reorderParticlesKernel<<<blocks, THREADS>>>(
        numParticles, dt,
        d_particleIndex,                  // tells us: sorted slot i came from original slot src
        positions, velocity, accelration, // source
        positions_sorted, velocity_sorted, accelration_sorted);
}
