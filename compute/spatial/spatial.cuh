#pragma once
#include "state.cuh"

inline int* particlecell=nullptr;
inline int* sorted_particlecell=nullptr;
inline int* particleindex=nullptr;
inline int* sorted_particleindex=nullptr;
inline int* startidx=nullptr;
inline int* endidx=nullptr;

inline void* sorttemp=nullptr;
inline size_t sortbytes=0;
//grid dimensions eg: maxX-minX
inline float grid_dimy=0.0f;
inline float grid_dimx=0.0f;
inline float grid_dimz =0.0f;

//grid cell ia an dimension
inline int grid_cellx=0;
inline int grid_celly=0;
inline int grid_cellz=0;
inline size_t total_cells=0;
inline int max_grid_cellx=0;
inline int max_grid_celly=0;
inline int max_grid_cellz=0;

bool initlizegrid(float cellsize);
void freegrid();
void build_grid(float cellsize,float dt);
__device__ int3 getcellcords(float4 pos,float cellsize);
 __device__ int getcellfrompos(float4 pos, float cellsize);
__device__ int getcellidx(int3 n);
bool resizegrid(float cellsize);