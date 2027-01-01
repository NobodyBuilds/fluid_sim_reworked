#include <cuda_runtime.h>
#include "state.cuh"
#include <iostream>
#include "debug.cuh"
// debug
__device__ int min_nb, max_nb, avg_nb = 0;
__device__ float min_Density, max_Density, avg_Density = 0;
__device__ float min_nearDensity, max_nearDensity, avg_nearDensity = 0;
__device__ float compression = 0.0f;



__device__ void atomicMinFloat(float *addr, float val)
{
    int *addr_i = (int *)addr;
    int old = *addr_i, assumed;
    do
    {
        assumed = old;
        if (__int_as_float(assumed) <= val)
            break;
        old = atomicCAS(addr_i, assumed, __float_as_int(val));
    } while (assumed != old);
}

__device__ void atomicMaxFloat(float *addr, float val)
{
    int *addr_i = (int *)addr;
    int old = *addr_i, assumed;
    do
    {
        assumed = old;
        if (__int_as_float(assumed) >= val)
            break;
        old = atomicCAS(addr_i, assumed, __float_as_int(val));
    } while (assumed != old);
}




__global__ void debug(int n, const float4 *__restrict__ pos,
                      const float4 *__restrict__ vel, const int *__restrict__ ncount)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;

    int nc = ncount[i];
    float d = pos[i].w;
    float nd = vel[i].w;

    atomicMin(&min_nb, nc);
    atomicMax(&max_nb, nc);
    atomicAdd(&avg_nb, nc);

    atomicMinFloat(&min_Density, d);
    atomicMaxFloat(&max_Density, d);
    atomicAdd(&avg_Density, d);

    atomicMinFloat(&min_nearDensity, nd);
    atomicMaxFloat(&max_nearDensity, nd);
    atomicAdd(&avg_nearDensity, nd);
}



__global__ void getcompressionvalues(const float4 *__restrict__ pos) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d.count) return;
    float density = __ldg(&pos[i].w);
    float val = fabsf(density - d.restDensity) / density;
    atomicAdd(&compression, val);
}



void debugfluid(bool x ){

    if (x==false)return;
    
        static int framecount = 0;
        ++framecount;
        if (framecount >= 100 )
        {
		
           
            int izero = 0, ibig = INT_MAX;
            float fzero = 0.0f, fbig = FLT_MAX, fnbig = -FLT_MAX;

            cudaMemcpyToSymbol(min_nb, &ibig, sizeof(int));
            cudaMemcpyToSymbol(max_nb, &izero, sizeof(int));
            cudaMemcpyToSymbol(avg_nb, &izero, sizeof(int));

            cudaMemcpyToSymbol(min_Density, &fbig, sizeof(float));
            cudaMemcpyToSymbol(max_Density, &fnbig, sizeof(float));
            cudaMemcpyToSymbol(avg_Density, &fzero, sizeof(float));

            cudaMemcpyToSymbol(min_nearDensity, &fbig, sizeof(float));
            cudaMemcpyToSymbol(max_nearDensity, &fnbig, sizeof(float));
            cudaMemcpyToSymbol(avg_nearDensity, &fzero, sizeof(float));
            int blocks =(settings.count+255)/256;
            debug<<<blocks, 256>>>(settings.count, positions_sorted, velocity_sorted, ncount);
            float zero = 0.0f;
            cudaMemcpyToSymbol(compression, &zero, sizeof(float));
			getcompressionvalues << <blocks, THREADS >> > (positions_sorted);
			
            cudaDeviceSynchronize();

            // read back
            int h_minN, h_maxN, h_sumN;
            float h_minD, h_maxD, h_sumD;
            float h_minND, h_maxND, h_sumND;
			float h_compression;


            cudaMemcpyFromSymbol(&h_compression, compression, sizeof(float));
            cudaMemcpyFromSymbol(&h_minN, min_nb, sizeof(int));
            cudaMemcpyFromSymbol(&h_maxN, max_nb, sizeof(int));
            cudaMemcpyFromSymbol(&h_sumN, avg_nb, sizeof(int));

            cudaMemcpyFromSymbol(&h_minD, min_Density, sizeof(float));
            cudaMemcpyFromSymbol(&h_maxD, max_Density, sizeof(float));
            cudaMemcpyFromSymbol(&h_sumD, avg_Density, sizeof(float));

            cudaMemcpyFromSymbol(&h_minND, min_nearDensity, sizeof(float));
            cudaMemcpyFromSymbol(&h_maxND, max_nearDensity, sizeof(float));
            cudaMemcpyFromSymbol(&h_sumND, avg_nearDensity, sizeof(float));
            cudaError_t err = cudaGetLastError();
            if (err) {
                printf("ERROR: debug launch: %s\n", cudaGetErrorString(err));
            }
            // push to settings
			settings.compression = h_compression/settings.count;
			
            settings.min_n = h_minN;
            settings.max_n = h_maxN;
            settings.avg_n = (float)h_sumN / settings.count;

            settings.min_density = h_minD;
            settings.max_density = h_maxD;
            settings.avg_density = h_sumD / settings.count;

            settings.min_neardensity = h_minND;
            settings.max_neardensity = h_maxND;
            settings.avg_neardensity = h_sumND / settings.count;
            if (settings.tunepresssure) {
                float d_error = settings.avg_density - settings.rest_density;
                if (d_error > 0.0f) {
                    settings.pressure +=settings.tuneval;
                }
                else {
                    settings.pressure -= settings.tuneval;
                }
				syncstruct();
            }

            framecount = 0;
        }
}
