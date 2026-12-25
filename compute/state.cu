#include "state.cuh"
#include <cuda_runtime.h>
#include <cuda.h>
#include <iostream>
#include "spatial/spatial.cuh"

float4* positions = nullptr;
float4* velocity = nullptr;
float4* accelration = nullptr;

float4* positions_sorted = nullptr;
float4* velocity_sorted = nullptr;
float4* accelration_sorted = nullptr;

int* ncount = nullptr;
float3* xsph_delta = nullptr;



int* d_cob = nullptr;

size_t free_mem = 0;
size_t total_mem = 0;

float* voxelgrid = nullptr;


__constant__ data d;
data h{};


 
 void syncstruct() {
    h.dt = settings.fixedDt;
    h.downf = settings.gravityforce;
	h.particlemass = settings.particleMass;
	h.minX = settings.minX;
	h.minY = settings.minY;
	h.minZ = settings.minZ;
	h.maxX = settings.maxX;
	h.maxY = settings.maxY;
	h.maxZ = settings.maxz;
	h.mx = settings.mx;
	h.nx = settings.nx;
	h.my = settings.my;
	h.ny = settings.ny;
	h.mz = settings.mz;
	h.nz = settings.nz;
	h.restitution = settings.restitution;
	h.h = settings.h;
	h.spacing = settings.spacing;
	h.ndensity = settings.ndensity;
	h.sdensity = settings.Sdensity;
	h.h2 = settings.h2;
	h.pollycoef6 = settings.pollycoef6;
	h.spikycoef = settings.spikycoef;
	h.rep = settings.wallrep;
	h.dst = settings.walldst;
	h.pressure = settings.pressure;
	h.nearpressure = settings.nearpressure;
	h.restDensity = settings.rest_density;
	h.spikyGradv = settings.spikygradv;
	h.viscK = settings.visc;
	h.viscstrength = settings.viscosity;
	h.viscK = settings.visc;
    h.count = settings.count;
	h.flowcount = settings.flowcount;
	h.epsilon = settings.epsilon;
    h.scale = settings.scale;
    h.neargrad = settings.neargrad;
   
	h.densityoffset = settings.densityoffset;
    h.stepsize = settings.stepsize;
    h.extinctionR = settings.extinctionR;
    h.extinctionG = settings.extinctionG;
    h.extinctionB = settings.extinctionB;
	h.variationStrength = settings.variationStrength;
	h.tilesize = settings.tilesize;
	h.col1 = make_float3(settings.color1R, settings.color1G, settings.color1B);
	h.col2 = make_float3(settings.color2R, settings.color2G, settings.color2B);
	h.col3 = make_float3(settings.color3R, settings.color3G, settings.color3B);
	h.col4 = make_float3(settings.color4R, settings.color4G, settings.color4B);
	h.centerx = (settings.floorbounx+(settings.floorboun_x))/2.0f;
	h.centerz = (settings.floorbounz+(settings.floorboun_z))/2.0f;
    h.grid_cellx=grid_cellx;
    h.grid_celly=grid_celly;
    h.grid_cellz=grid_cellz;
	h.total_cells=total_cells;


	cudaMemcpyToSymbol(d, &h, sizeof(data));

}

bool geterror(const char* label,cudaError_t err){
    if(cudaSuccess!=err){
    
        printf("%s :failed",label);
    
    return false;
    }
    return true;

    
        
}

