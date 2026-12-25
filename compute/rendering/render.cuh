#pragma once
#include <cuda_runtime.h>

bool registerGLBuffer(unsigned int vboId);
void unregisterGLBuffer();
void initraymarch(unsigned int rayPBO, unsigned int rayTex);
void unregisterraymarch();
bool render();
void reallocgrid();

struct GLVertex
{
    float px, py, pz;
    float radius;
    float cr, cg, cb, ca;
    float ox, oy;
    float wx, xy, xz;
};

__global__ void packToVBOKernel(
    int n,
    const float4* __restrict__ pos,
    const float4* __restrict__ vel,
    float4* acl,

    GLVertex* vbo, bool heat, float heatMultipler, float dt, float heatDecay, float size,
    float R, float G, float B
);
