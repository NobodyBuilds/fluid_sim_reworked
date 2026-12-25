#pragma once
#include "state.cuh"
#define MAX_PARTICLES_PER_CELL 256
struct HashCell
{
    int count;                             // Number of particles in this cell of the grid
    int particles[MAX_PARTICLES_PER_CELL]; // Particle's global index to acess i
};
 extern int *d_cellStart ;
 extern int *d_cellEnd ;
 extern int *d_particleHash ;
 extern int *d_particleIndex ;

extern int HASH_TABLE_SIZE ;
extern void *d_sortTempStorage ;
extern size_t sortTempBytes ;
extern int *d_particleHash_alt ; // double buffer
extern int *d_particleIndex_alt ;

__device__ __host__ inline unsigned int spatialHash(int ix, int iy, int iz, int hashTableSize)
{
    const unsigned int p1 = 73856093;
    const unsigned int p2 = 19349663;
    const unsigned int p3 = 83492791;
    const unsigned int hash = ((unsigned int)ix * p1) ^
                              ((unsigned int)iy * p2) ^
                              ((unsigned int)iz * p3);
    return hash & (hashTableSize - 1);
}

__device__ __host__ inline void getCell(float x, float y, float z, float cellSize,
                                       int &ix, int &iy, int &iz)
{
    ix = (int)floorf(x / cellSize);
    iy = (int)floorf(y / cellSize);
    iz = (int)floorf(z / cellSize);
}

__device__ __host__ inline unsigned int getHashFromPos(float x, float y, float z,
                                                       float cellSize, int hs)
{
    int ix, iy, iz;
    getCell(x, y, z, cellSize, ix, iy, iz);
    return spatialHash(ix, iy, iz, hs);
}

void buildDynamicGrid(

    float cellSize,
    const float4 *__restrict__ pos, float dt

);
