#pragma once
#include "controls.h"
#include <cmath>
#include <cstring>

namespace {
// Match getcompressionvalues() in the debug panel and separately track the
// most compressed particle. Read just eight bytes per simulated frame.
struct DensityStats { unsigned maxBits; float sum; };
DensityStats* filmMaxDensity=nullptr;

__global__ void filmDensityStats(const float4* p,int count,float rest,DensityStats* result) {
    __shared__ DensityStats lane[256];
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    const unsigned t=threadIdx.x;
    float rho=i<count?p[i].w:rest;
    bool valid=isfinite(rho) && rho>0.f;
    lane[t]={valid?__float_as_uint(rho):0xffffffffu,valid?fabsf(rho-rest)/rho:0.f};
    __syncthreads();
    for(unsigned span=128;span;span>>=1) {
        if(t<span) {
            lane[t].maxBits=max(lane[t].maxBits,lane[t+span].maxBits);
            lane[t].sum+=lane[t+span].sum;
        }
        __syncthreads();
    }
    if(!t) {
        atomicMax(&result->maxBits,lane[0].maxBits);
        atomicAdd(&result->sum,lane[0].sum);
    }
}

cudaError_t measureFilmDensity(int count) {
    if(!settings.sph || count<=0) {
        filmControl.peak=-1.f;
        return cudaDeviceSynchronize();
    }
    DensityStats stats{};
    cudaError_t err=cudaSuccess;
    if(!filmMaxDensity) err=cudaMalloc(&filmMaxDensity,sizeof(stats));
    if(err==cudaSuccess) err=cudaMemset(filmMaxDensity,0,sizeof(stats));
    if(err!=cudaSuccess) return err;
    filmDensityStats<<<(count+255)/256,256>>>(positions_sorted,count,settings.rest_density,filmMaxDensity);
    err=cudaGetLastError();
    if(err!=cudaSuccess) return err;
    err=cudaMemcpy(&stats,filmMaxDensity,sizeof(stats),cudaMemcpyDeviceToHost);
    if(err!=cudaSuccess) return err;
    if(stats.maxBits==0xffffffffu || !std::isfinite(stats.sum)) return cudaErrorInvalidValue;
    float rho;
    std::memcpy(&rho,&stats.maxBits,sizeof(float));
    settings.compression=stats.sum/count;
    filmControl.peak=100.f*fmaxf(0.f,rho/settings.rest_density-1.f);
    return cudaSuccess;
}
}
