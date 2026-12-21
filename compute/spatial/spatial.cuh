#pragma once

__device__ __host__ inline unsigned int spatialHash(int ix, int iy, int iz, int HASH_TABLE_SIZE);

__device__ __host__ inline void getCell(float x, float y, float z,
                                        float cellSize,
                                        int &ix, int &iy, int &iz);

__device__ __host__ inline unsigned int getHashFromPos(float x, float y, float z,
                                                       float cellSize, int hs);

bool initDynamicGrid(int maxParticles);

void freeDynamicGrid();

void buildDynamicGrid(

    float cellSize,
    const float4 *__restrict__ pos, float dt

);