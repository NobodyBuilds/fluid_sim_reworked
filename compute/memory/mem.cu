#include "mem.cuh"
#include "state.cuh"
#include <cuda_runtime.h>
#include <iostream>

bool initgpu(int count)
{

  if (!geterror("position alloc", cudaMalloc(&positions, count * sizeof(float4))))
    return false;
  if (!geterror("velocity alloc", cudaMalloc(&velocity, count * sizeof(float4))))
    return false;
  if (!geterror("acellration alloc", cudaMalloc(&accelration, count * sizeof(float4))))
    return false;
  if (!geterror("position sorted alloc", cudaMalloc(&positions_sorted, count * sizeof(float4))))
    return false;
  if (!geterror("velocity sorted alloc", cudaMalloc(&velocity_sorted, count * sizeof(float4))))
    return false;
  if (!geterror("acellration sorted alloc", cudaMalloc(&accelration_sorted, count * sizeof(float4))))
    return false;
  if (!geterror("n count alloc", cudaMalloc(&ncount, count * sizeof(int))))
    return false;
  if (!geterror("d_cob alloc", cudaMalloc(&d_cob, count * sizeof(int))))
    return false;
  if (!geterror("xsph delta alloc", cudaMalloc(&xsph_delta, count * sizeof(float3))))
    return false;

  if (!geterror("velocity sorted memset", cudaMemset(velocity_sorted, 0, count * sizeof(float4))))
    return false;

  size_t voxelbytes = settings.x * settings.y * settings.z * sizeof(float);

  if (!geterror("voxel grid malloc", cudaMalloc(&voxelgrid, voxelbytes)))
    return false;

  if(settings.debug)printf("particles mem : %3f MB\n",((count *sizeof(float4 ) *6) + count*2 *sizeof(int) + count* sizeof(float3) + voxelbytes)/ (1024.0f*1024.0f));


  return true;
}

void freegpu()
{

  cudaFree(positions);
  cudaFree(positions_sorted);
  cudaFree(velocity);
  cudaFree(velocity_sorted);
  cudaFree(accelration);
  cudaFree(accelration_sorted);

  cudaFree(ncount);
  cudaFree(xsph_delta);
  cudaFree(d_cob);
  cudaFree(voxelgrid);
  voxelgrid = nullptr;
  d_cob = nullptr;
  positions = nullptr;
  velocity = nullptr;
  accelration = nullptr;
  accelration_sorted = nullptr;
  ncount = nullptr;
  cudaError_t err =cudaGetLastError();
  if(err!= cudaSuccess) printf("free mem failed \n");
}