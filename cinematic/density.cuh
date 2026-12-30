#pragma once
namespace {
// Only one scalar crosses the PCIe bus per simulated frame. Density lives
// in the sorted prediction buffer, not in the native display positions.
unsigned* filmMaxDensity=nullptr;
__global__ void filmDensityMax(const float4* p,int count,unsigned* result) {
    __shared__ unsigned lane[256];
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    unsigned t=threadIdx.x;
    float rho=i<count?p[i].w:0.f;
    lane[t]=isfinite(rho) && rho>=0.f ? __float_as_uint(rho) : 0xffffffffu;
    __syncthreads();
    for(unsigned span=128;span;span>>=1) {
        if(t<span) lane[t]=max(lane[t],lane[t+span]);
        __syncthreads();
    }
    if(!t) atomicMax(result,lane[0]);
}

cudaError_t measureFilmDensity(int count) {
    if(!settings.sph || count<=0) {
        filmControl.peak=-1.f;
        return cudaDeviceSynchronize();
    }
    cudaError_t err=cudaSuccess;
    if(!filmMaxDensity) err=cudaMalloc(&filmMaxDensity,sizeof(unsigned));
    if(err==cudaSuccess) err=cudaMemset(filmMaxDensity,0,sizeof(unsigned));
    if(err!=cudaSuccess) return err;
    filmDensityMax<<<(count+255)/256,256>>>(positions_sorted,count,filmMaxDensity);
    err=cudaGetLastError();
    if(err!=cudaSuccess) return err;
    float rho=0;
    err=cudaMemcpy(&rho,filmMaxDensity,sizeof(float),cudaMemcpyDeviceToHost);
    if(err!=cudaSuccess) return err;
    if(!std::isfinite(rho)) return cudaErrorInvalidValue;
    filmControl.peak=100.f*fmaxf(0.f,rho/settings.rest_density-1.f);
    return cudaSuccess;
}

}
