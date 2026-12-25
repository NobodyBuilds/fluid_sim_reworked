#pragma once
#include "compute.h"
#include "src/settings.cuh"
#include <cuda_runtime.h>
#define THREADS 256
#define BLOCKS(n) ((n + THREADS) / THREADS)


extern float4 *positions ; // contains- x,y,x,density

extern float4 *velocity ; // vx,vy,vz,neardensity

extern float4 *accelration ; // ax,ay,az,heat in heat

extern int *ncount ; // saves nighbor count per particle to apply airdrag later

// stroage for sorting
extern float4 *positions_sorted ;
extern float4 *velocity_sorted ;
extern float4* accelration_sorted ;
extern float3* xsph_delta ;

extern __constant__ data d;
   extern data h;

    //helpers
	extern int* d_cob ;

    //vs
    extern float* voxelgrid ;
  
    

extern int d_count;
extern size_t free_mem, total_mem;


bool geterror(const char* label ,cudaError_t err);
