#include "compute.h"

#include <atomic>
#include <cuda_runtime.h>

#include <cuda_gl_interop.h>
#include <cuda_runtime_api.h>
#include <curand_kernel.h>
#include <device_launch_parameters.h>
#include <iostream>

#include <math_functions.h>
#include <vector>
#include "src/settings.cuh"
#include<fstream>

#include "state.cuh"
#include "mem.cuh"









// debug
__device__ int min_nb, max_nb, avg_nb = 0;
__device__ float min_Density, max_Density, avg_Density = 0;
__device__ float min_nearDensity, max_nearDensity, avg_nearDensity = 0;
__device__ float compression = 0.0f;






extern "C" bool initgpu(int count)
{
    
   
    return initmem(count);
}
extern "C" void freegpu()
{
    freemem();
};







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

__global__ void debug(int n, float4 *pos, float4 *vel, int *ncount)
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

__global__ void checkOutOfBounds(int n, float4* pos, int* cob)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    float4 p = __ldg(&pos[i]);

    if (p.x < d.minX || p.x > d.maxX ||
        p.y < d.minY || p.y > d.maxY ||
        p.z < d.minZ || p.z > d.maxZ)
    {
        atomicOr(cob, 1);  // safe, no race
    }
}
// update
__global__ void updateKernel( float dt,float4 *pos, float4 *vel, float4 *acl,float4 target,float radius,bool t,float omega,float steer
    )
{
    // Vec3 acc_new;

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d.count)
        return;

    float4 p = __ldg(&pos[i]);
    float4 vl = __ldg(&vel[i]);
    float4 a = __ldg(&acl[i]);
    vl.x += a.x * dt * 0.5f;
    vl.y += (a.y - d.downf) * dt * 0.5f;
    vl.z += a.z * dt * 0.5f;
   
    

    /*if (ncount[i] < 5)
    {
        float drag = expf(-coeff * dt);
        vl.x *= drag;
        vl.y *= drag;
        vl.z *= drag;
    }*/

    p.x +=   vl.x* dt;
    p.y +=   vl.y* dt;
    p.z +=   vl.z* dt;

    if (t)
    {
        float dx = p.x - target.x;
        float dz = p.z - target.z;
        float r2 = dx * dx + dz * dz;
        float rr = radius * radius;
        if (r2 < rr && r2 > 1e-6f &&
            p.y >= 0.0f && p.y <= target.w)
        {
            float invR = rsqrtf(r2);   // fast, already have r2

            float tx = -dz * invR;
            float tz = dx * invR;

            float curTang = vl.x * tx + vl.z * tz;
            float targetTang = omega * sqrtf(r2);
            float deltaV = (targetTang - curTang) * steer * dt;

            vl.x += tx * deltaV;
            vl.z += tz * deltaV;
        }
    }
    a.x = 0;
    a.y = 0;
    a.z = 0;

    const float friction = 0.1f; // Surface friction coefficient

    // ---- X bounds ----
    if (p.x <= d.minX)
    {
        p.x = d.minX;
        float normalVel = vl.x;

        if (normalVel < 0.0f)
        {
            // Normal component (bounce)
            vl.x = -normalVel * d.restitution;

            // Tangential friction
            float tangentSpeed = sqrtf(vl.y * vl.y + vl.z * vl.z);
            if (tangentSpeed > 1e-6f)
            {
                float frictionMag = fminf(friction * fabsf(normalVel), tangentSpeed);
                vl.y *= (1.0f - frictionMag / tangentSpeed);
                vl.z *= (1.0f - frictionMag / tangentSpeed);
            }
        }
    }
    else if (p.x >= d.maxX)
    {
        p.x = d.maxX;
        float normalVel = vl.x;

        if (normalVel > 0.0f)
        {
            // Normal component (bounce)
            vl.x = -normalVel * d.restitution;

            // Tangential friction
            float tangentSpeed = sqrtf(vl.y * vl.y + vl.z * vl.z);
            if (tangentSpeed > 1e-6f)
            {
                float frictionMag = fminf(friction * fabsf(normalVel), tangentSpeed);
                vl.y *= (1.0f - frictionMag / tangentSpeed);
                vl.z *= (1.0f - frictionMag / tangentSpeed);
            }
        }
    }

    // ---- Y bounds ----
    if (p.y <= d.minY)
    {
        p.y = d.minY;
        float normalVel = vl.y;

        if (normalVel < 0.0f)
        {
            vl.y = -normalVel * d.restitution;

            float tangentSpeed = sqrtf(vl.x * vl.x + vl.z * vl.z);
            if (tangentSpeed > 1e-6f)
            {
                float frictionMag = fminf(friction * fabsf(normalVel), tangentSpeed);
                vl.x *= (1.0f - frictionMag / tangentSpeed);
                vl.z *= (1.0f - frictionMag / tangentSpeed);
            }
        }
    }
    else if (p.y >= d.maxY)
    {
        p.y = d.maxY;
        float normalVel = vl.y;

        if (normalVel > 0.0f)
        {
            vl.y = -normalVel * d.restitution;

            float tangentSpeed = sqrtf(vl.x * vl.x + vl.z * vl.z);
            if (tangentSpeed > 1e-6f)
            {
                float frictionMag = fminf(friction * fabsf(normalVel), tangentSpeed);
                vl.x *= (1.0f - frictionMag / tangentSpeed);
                vl.z *= (1.0f - frictionMag / tangentSpeed);
            }
        }
    }

    // ---- Z bounds (floor/ceiling) ----
    if (p.z <= d.minZ)
    {
        p.z = d.minZ;
        float normalVel = vl.z;

        if (normalVel < 0.0f)
        {
            vl.z = -normalVel * d.restitution;

            // Extra friction on floor (prevents sliding)
            float tangentSpeed = sqrtf(vl.x * vl.x + vl.y * vl.y);
            if (tangentSpeed > 1e-6f)
            {
                //  float floorFriction = friction * 2.0f; // Stronger floor friction
                float frictionMag = fminf(friction * fabsf(normalVel), tangentSpeed);
                vl.x *= (1.0f - frictionMag / tangentSpeed);
                vl.y *= (1.0f - frictionMag / tangentSpeed);
            }

            //// Stop tiny vibrations (resting particles)
            // if (fabsf(vl.z) < 0.1f) {
            //     vl.z = 0.0f;
            //     vl.x *= damping;
            //     vl.y *= damping;
            // }
        }
    }
    else if (p.z >= d.maxZ)
    {
        p.z = d.maxZ;
        float normalVel = vl.z;

        if (normalVel > 0.0f)
        {
            vl.z = -normalVel * d.restitution;

            float tangentSpeed = sqrtf(vl.x * vl.x + vl.y * vl.y);
            if (tangentSpeed > 1e-6f)
            {
                float frictionMag = fminf(friction * fabsf(normalVel), tangentSpeed);
                vl.x *= (1.0f - frictionMag / tangentSpeed);
                vl.y *= (1.0f - frictionMag / tangentSpeed);
            }
        }
    }

    pos[i] = p;
    vel[i] = vl;
    acl[i] = a;
}


// emitter
__global__ void addparticles(float4 *position, float4 *velocity, float4 *accelration)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= d.flowcount)
        return;
    int k = d.count + i;
    float x, y, z;
    float particle_spacing = d.h * d.spacing;
    int nx = (int)ceilf(sqrtf((float)d.flowcount));
    int ix = i % nx;
    int iz = i / nx;

    float gridSizeX = (nx - 1) * particle_spacing;
    float gridSizeZ = (nx - 1) * particle_spacing;

    x = (d.maxX + d.minX) * 0.5f - gridSizeX * 0.5f + ix * particle_spacing;
    z = (d.maxZ + d.minZ) * 0.5f - gridSizeZ * 0.5f + iz * particle_spacing;
    y = d.maxY - particle_spacing;

    position[k].x = x;
    position[k].y = y;
    position[k].z = z;

    position[k].w = 0.0f; // w used for particle density

    velocity[k].x = 0.0f;
    velocity[k].z = 0.0f;
    velocity[k].y = -98.0f;

    velocity[k].w = 0.0f; // w used for particle neardensity

    accelration[k].x = 0.0f;
    accelration[k].y = 0.0f;
    accelration[k].z = 0.0f;

    accelration[k].w = 0.0f; // heat
}

__global__ void registerKernel( float4 *position, float4 *velocity, float4 *accelration)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d.count)
        return;

    float x, y, z;
    float particle_spacing = d.h * 0.6f;
    float Lx = d.mx - d.nx;
    float Ly = d.my - d.ny;
    float Lz = d.mz - d.nz;
    // Distribute particles proportionally to box shape
    float cbrtN = cbrtf((float)d.count);
    float scale = cbrtf(Lx * Ly * Lz); // geometric mean volume
    int nx = max(1, (int)roundf(cbrtN * (Lx / scale)));
    int ny = max(1, (int)roundf(cbrtN * (Ly / scale)));
    int nz = max(1, (int)ceilf((float)d.count / (nx * ny))); // nz fills remainder
    // Clamp to physical box limits
    nx = min(nx, max(1, (int)floorf(Lx) + 1));
    ny = min(ny, max(1, (int)floorf(Ly) + 1));
    nz = min(nz, max(1, (int)floorf(Lz) + 1));
    // 3D 
    int ix = i % nx;
    int iy = (i / nx) % ny;
    int iz = i / (nx * ny);
    // Actual grid footprint
    float gridSizeX = (nx - 1) * particle_spacing;
    float gridSizeY = (ny - 1) * particle_spacing;
    float gridSizeZ = (nz - 1) * particle_spacing;
    // Center the grid in the box on ALL 3 axes
    float cx = (d.nx + d.mx) * 0.5f;
    float cy = (d.ny + d.my) * 0.5f;
    float cz = (d.nz + d.mz) * 0.5f;
    float startX = cx - gridSizeX * 0.5f;
    float startY = cy - gridSizeY * 0.5f;
    float startZ = cz - gridSizeZ * 0.5f;
    x = startX + ix * particle_spacing;
    y = startY + iy * particle_spacing;
    z = startZ + iz * particle_spacing; // Start at maxZ with offset, go downward

    position[i].x = x;
    position[i].y = y;
    position[i].z = z;

    position[i].w = 0.0f; // w used for particle density

    velocity[i].x = 0.0f;
    velocity[i].y = 0.0f;
    velocity[i].z = 0.0f;

    velocity[i].w = 0.0f; // w used for particle neardensity

    accelration[i].x = 0.0f;
    accelration[i].y = 0.0f;
    accelration[i].z = 0.0f;

    accelration[i].w = 0.0f; // heat
}


extern "C" void registerBodies()
{
    int Block = (settings.count + THREADS - 1) / THREADS;
    registerKernel<<<Block, THREADS>>>(
                                       positions, velocity, accelration);
}















__global__ void getcompressionvalues(float4* __restrict__ pos) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d.count) return;
    float density = __ldg(&pos[i].w);
    float val = fabsf(density - d.restDensity) / density;
    atomicAdd(&compression, val);
}

extern "C" void computephysics(float dt)
{
    int blocks = (settings.count + THREADS - 1) / THREADS;
    int totalBodies = settings.count;
    // cudaError_t err;
    float d_cellsize = settings.h * settings.cellSize; // tweaak it gng

    //  float subdt = settings.fixedDt / settings.substeps;
    float deltaTime = dt / settings.substeps;


    if (!settings.pause)
    {
        for (int i = 0; i < settings.substeps; i++)
        {




            // update pos
            updateKernel<<<blocks, THREADS>>>( deltaTime,positions, velocity, accelration,make_float4(0.0f,0.0f,0.0f,settings.ylevel),settings.zoneradius,settings.turbulence,settings.omega,settings.steer);
            // acelrations reset

            if (settings.sph)
            {
                // builds grid and sorted arrays with pridicted positions
                 buildDynamicGrid(d_cellsize, positions, deltaTime); 

                // uses p pos for stability
                computeDensity<<<blocks, THREADS>>>( d_cellsize, positions_sorted, velocity_sorted, HASH_TABLE_SIZE, d_cellStart, d_cellEnd, d_particleIndex);



               





                
                    computePressure << <blocks, THREADS >> > (d_cellsize, positions_sorted, accelration_sorted, velocity_sorted, HASH_TABLE_SIZE, d_cellStart, d_cellEnd, d_particleIndex, ncount, xsph_delta);
                

               


                scatterarray << <blocks, THREADS >> > (totalBodies, deltaTime, accelration_sorted, accelration, velocity, d_particleIndex,xsph_delta);

            
            }

        }
        // DEBUG INFO no always active
        static int framecount = 0;
        ++framecount;
        if (framecount >= 100 && settings.debug == true)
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

            debug<<<blocks, THREADS>>>(totalBodies, positions_sorted, velocity_sorted, ncount);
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
            settings.avg_n = (float)h_sumN / totalBodies;

            settings.min_density = h_minD;
            settings.max_density = h_maxD;
            settings.avg_density = h_sumD / totalBodies;

            settings.min_neardensity = h_minND;
            settings.max_neardensity = h_maxND;
            settings.avg_neardensity = h_sumND / totalBodies;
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
       
        // prevents buffer overlow when particles reach 98.5% of buffer size or the maxframetime set by user is reached, also prevents adding too many particles at once which causes instability, also adding particles gradually looks better
        if (settings.addParticle == true)
        {
            static float frametime = 0.0f;
            static int framecount = 0;
            framecount++;
            frametime += dt;
            if (frametime >= settings.flowrate)
            {
                addparticles<<<blocks, THREADS>>>(
                                                  positions, velocity, accelration);
                settings.samplecount += settings.flowcount;
                settings.totalBodies += settings.flowcount;
                settings.count = settings.totalBodies;
                syncstruct();
                frametime = 0;
            }
        }
    }
    else {
        cudaMemset(d_cob, 0, sizeof(int));

        checkOutOfBounds << <blocks, THREADS >> > (totalBodies, positions, d_cob);

        int h_result = 0;
        cudaMemcpy(&h_result, d_cob, sizeof(int), cudaMemcpyDeviceToHost);
        settings.h_cob = (h_result != 0);
    }

    raymarchingrender();

    
}



