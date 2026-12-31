#pragma once
#include <cuda_runtime.h>

bool render(unsigned int vbo, unsigned int rayTex);
void releaseParticleBuffer();
void releaseRendering();
void reallocgrid();

struct RayRows { int start, count; };
extern RayRows rayRows;

// Each renderer owns a separate pixel unpack buffer. CUDA owns the mapped
// storage only between map() and present(). Release before destroying GL.
class InteropPixels {
    unsigned int buffer = 0;
    cudaGraphicsResource* resource = nullptr;
    size_t capacity = 0;
public:
    InteropPixels() = default;
    InteropPixels(const InteropPixels&) = delete;
    InteropPixels& operator=(const InteropPixels&) = delete;
    uchar4* map(int width, int height);
    bool present(unsigned int texture, int width, int firstRow, int rows);
    void release();
};
