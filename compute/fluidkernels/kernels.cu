#include <cuda_runtime.h>
#include "spatial/spatial.cuh"
#include "helpers.cuh"
#include "state.cuh"
#include "kernels.cuh"

__device__ float solvedensity(float4 p, float4 pj, float &rho, float &rhon, int &ncount)
{

    float dx_val = p.x - pj.x;
    float dy_val = p.y - pj.y;
    float dz_val = p.z - pj.z;
    float r2 = dx_val * dx_val + dy_val * dy_val + dz_val * dz_val;

    if (r2 < d.h2)
    {
        float invR = rsqrtf(r2 + 1e-12f);
        float r = r2 * invR;
        float v = d.h2 - r2;

        float vcube = v * v * v;

        float D = d.pollycoef6 * vcube;

        float m_j = d.particlemass;
        rho += m_j * D;
        float x = d.h - r;
        float nd = d.spikycoef * x * x * x;
        rhon += m_j * nd;
        ncount++;
    }
}

__global__ void computeDensity(float cellSize,  float4 *pos, float4 *vel, int* start,int*end)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d.count)
        return;

    float4 p = __ldg(&pos[i]);
    float xi = p.x;
    float yi = p.y;
    float zi = p.z;

    int3 c = getcellcords(p, cellSize);

    int neighborCount = 0;
    int cellsChecked = 0;
    int cellsWithParticles = 0;

    float m_i = d.particlemass;

    float rhon = m_i * d.ndensity;
    float rho = m_i * d.sdensity;

#pragma unroll 3

    for (int dz = -1; dz <= 1; dz++)
    {
#pragma unroll 3

        for (int dy = -1; dy <= 1; dy++)
        {
#pragma unroll 3

            for (int dx = -1; dx <= 1; dx++)
            {

                int nx = c.x + dx;
                int ny = c.y + dy;
                int nz = c.z + dz;

                int idx = getcellidx({nx, ny, nz});
                int startidx =start[idx];
                int endidx =end[idx];
                if (startidx == -1)
                    continue;
                cellsChecked++;

                if (startidx > 0)
                    cellsWithParticles++;

             

                for (int k = startidx; k < endidx; k++)
                {
                    int j = k;

                    if (j == i)
                        continue;

                    float4 pj = pos[j];

                    solvedensity(p,pj,rho,rhon,neighborCount);
                }
            }
        }
    }

    pos[i].w = fmaxf(rho, 0.0001f);
    vel[i].w = fmaxf(rhon, 0.0001f);
}


__device__ void solvepressure(float4 p,float4 pj,float4 vj, float3 vi,int &ncount,float& prho_i,float& nrho_i,float3& force, float3& delta,float3& visc){


                    float dx_val = p.x - pj.x;
                    float dy_val = p.y - pj.y;
                    float dz_val = p.z - pj.z;
                    float r2 = dx_val * dx_val + dy_val * dy_val + dz_val * dz_val;

                    if (r2 < d.h2 && r2 > 1e-9f)
                    {

                        float invR = rsqrtf(r2 + 1e-12f);
                        float r = r2 * invR;

                        float p_j = d.pressure * (pj.w - d.restDensity);
                        float np_j = d.nearpressure * vj.w;

                        float3 dir = {dx_val * invR, dy_val * invR, dz_val * invR};

                        ncount++;

                        float rho_j = pj.w;
                        float nrho_j = vj.w;
                        float x = d.h - r;
                        float gradW = d.spikyGradv * x * x; // precomputed gradw in negative value
                        float ngrad = d.neargrad * x * x * x;
                        float pressureterm = prho_i + p_j / (rho_j * rho_j);
                        float npressureterm = nrho_i + np_j / (nrho_j * nrho_j);

                        float m_j = d.particlemass; // particle mass

                        force += -m_j * pressureterm * gradW * dir;

                        force += m_j * npressureterm * ngrad * dir;

                        float3 vxj = make_float3(vj.x, vj.y, vj.z);
                        float3 vij = (vxj - vi);

                        float lapW = d.viscK * x;
                        float viscosityCoeff = d.viscstrength;
                        visc += viscosityCoeff * m_j * vij / rho_j * lapW;

                        float v = d.h2 - r2;
                        float W = d.pollycoef6 * v * v * v;

                        float coeff = (d.particlemass / rho_j) * W;
                        delta.x += coeff * (vj.x - vi.x);
                        delta.y += coeff * (vj.y - vi.y);
                        delta.z += coeff * (vj.z - vi.z);
                    }
}


__global__ void computePressure(float cellSize, const float4 *__restrict__ pos, float4 *acl, float4 *vel, int* startidx ,int* endidx, int *ncount, float3 *xsph)
{

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d.count)
        return;

    float4 p = __ldg(&pos[i]);
    float4 v = __ldg(&vel[i]);
    float xi = p.x;
    float yi = p.y;
    float zi = p.z;

    float3 force = {0.0f, 0.0f, 0.0f};
    float wallForce = d.rep;
    float wallDst = d.dst * d.h;
    if (xi - d.minX < wallDst)
        force.x += wallForce * (1.0f - (xi - d.minX) / wallDst);
    if (d.maxX - xi < wallDst)
        force.x -= wallForce * (1.0f - (d.maxX - xi) / wallDst);
    if (yi - d.minY < wallDst)
        force.y += wallForce * (1.0f - (yi - d.minY) / wallDst);
    if (d.maxY - yi < wallDst)
        force.y -= wallForce * (1.0f - (d.maxY - yi) / wallDst);
    if (zi - d.minZ < wallDst)
        force.z += wallForce * (1.0f - (zi - d.minZ) / wallDst);
    if (d.maxZ - zi < wallDst)
        force.z -= wallForce * (1.0f - (d.maxZ - zi) / wallDst);

    float p_i = d.pressure * (p.w - d.restDensity);
    float pn_i = d.nearpressure * (v.w - d.restDensity);

    float3 visc = {0.0f, 0.0f, 0.0f};
    float3 delta = {0.0f, 0.0f, 0.0f};

    float3 vi = make_float3(v.x, v.y, v.z);

    int3 c = getcellcords(p, cellSize);

    int neighborCount = 0;
    int cellsChecked = 0;
    int cellsWithParticles = 0;
    float rho_i = p.w;
    float nrho_i = v.w;

    float pressuretermRho_i = p_i / (rho_i * rho_i);
    float NpressuretermRho_i = (pn_i * p_i) * 0.5f;
#pragma unroll 3
    for (int dz = -1; dz <= 1; dz++)
    {
#pragma unroll 3

        for (int dy = -1; dy <= 1; dy++)
        {
#pragma unroll 3

            for (int dx = -1; dx <= 1; dx++)
            {
                int nx = c.x + dx;
                int ny = c.y + dy;
                int nz = c.z + dz;

                int idx = getcellidx({nx, ny, nz});
                int start =startidx[idx];
                int end=endidx[idx];
                if (start == -1)
                    continue;

                cellsChecked++;

                if (start > 0)
                    cellsWithParticles++;
               
                for (int k = start; k < end; k++)
                {
                    int j =k;

                    if (j == i)
                        continue;
                    float4 pj = __ldg(&pos[j]);
                    float4 vj = __ldg(&vel[j]);
                    solvepressure(p,pj,vj,vi,neighborCount,pressuretermRho_i,NpressuretermRho_i,force,delta,visc);
                }
            }
        }
    }

    float4 accl;

    accl.z = (force.z + visc.z) / rho_i;
    accl.x = (force.x + visc.x) / rho_i;
    accl.y = (force.y + visc.y) / rho_i;
    accl.w = 0.0f;

    float eps = d.epsilon;
    xsph[i] = eps * delta;

    ncount[i] = neighborCount;
    acl[i] += accl;
}

__global__ void scatterarray(int numParticles, float dt, float4 *aclin, float4 *aclout, float4 *vel, float3 *xsph,int* index)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= numParticles)
        return;
        int org=index[i];
    float4 accl = __ldg(&aclin[i]);
    float3 vx = xsph[i];
    float4 v;
    v.x = accl.x * dt * 0.5;
    v.y = (accl.y - d.downf) * dt * 0.5;
    v.z = accl.z * dt * 0.5;

    v.x += vx.x;
    v.y += vx.y;
    v.z += vx.z;
    aclout[org]=accl;
    vel[org] += v;
}

void fluidfuctions(float d_cellsize, float deltaTime)
{

    int blocks = (settings.count + 256 - 1) / 256;

    computeDensity<<<blocks, THREADS>>>(d_cellsize, positions_sorted, velocity_sorted, startidx,endidx);

    computePressure<<<blocks, THREADS>>>(d_cellsize, positions_sorted, accelration_sorted, velocity_sorted, startidx,endidx, ncount, xsph_delta);

    scatterarray<<<blocks, THREADS>>>(settings.count, deltaTime, accelration, accelration_sorted, velocity, xsph_delta,particleindex);
}