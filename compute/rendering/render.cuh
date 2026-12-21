#pragma once
#include <cuda_runtime.h>

struct GLVertex
{
    float px, py, pz;
    float radius;
    float cr, cg, cb, ca;
    float ox, oy;
    float wx, xy, xz;
};

void  registerGLBuffer(unsigned int vboId);


void nregisterGLBuffer();

__global__ void packToVBOKernel(
    int n,
    const float4* __restrict__ pos,
    const float4* __restrict__ vel,
    float4* acl,

    GLVertex* vbo, bool heat, float heatMultipler, float dt, float heatDecay, float size,
    float R, float G, float B
);