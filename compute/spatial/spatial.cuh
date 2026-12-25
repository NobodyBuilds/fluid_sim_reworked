#pragma once
#include "state.cuh"
#define MAX_PARTICLES_PER_CELL 256
struct cell
{
    int count;                             // Number of particles in this cell of the grid
    int particle_index[MAX_PARTICLES_PER_CELL]; // Particle's global index to acess i
};
 
inline cell* grid=nullptr;

//grid dimensions eg: maxX-minX
inline float grid_dimy=0.0f;
inline float grid_dimx=0.0f;
inline float grid_dimz =0.0f;

//grid cell ia an dimension
inline int grid_cellx=0;
inline int grid_celly=0;
inline int grid_cellz=0;
inline size_t total_cells=0;

bool initlizegrid(float cellsize);
void freegrid();
void build_grid(float cellsize,float dt);
__device__ int3 getcellcords(float4 pos,float cellsize);
 __device__ int getcellfrompos(float4 pos, float cellsize);
__device__ int getcellidx(int3 n);