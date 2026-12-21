#include <cuda.h>



__host__ __device__ inline float clamp(float x, float lo, float hi)
{
    return x < lo ? lo : (x > hi ? hi : x);
}
__host__ __device__ inline float3 operator+(float3 a, float3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
__host__ __device__ inline float3 operator-(float3 a, float3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
__host__ __device__ inline float3 operator*(float3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
__host__ __device__ inline float3 operator+(float3 a, float s) { return {a.x + s, a.y + s, a.z + s}; }
__host__ __device__ inline float3 operator/(float3 a, float s) { return {a.x / s, a.y / s, a.z / s}; }
__host__ __device__ inline float3 operator*(float s, float3 a)
{
    return {a.x * s, a.y * s, a.z * s};
}
__host__ __device__ inline float3 operator-(float3 v)
{
    return {-v.x, -v.y, -v.z};
}
__host__ __device__ inline float3 &operator+=(float3 &a, const float3 &b)
{
    a.x += b.x;
    a.y += b.y;
    a.z += b.z;
    return a;
}
__host__ __device__ inline float4 &operator+=(float4 &a, const float4 &b)
{
    a.x += b.x;
    a.y += b.y;
    a.z += b.z;
    a.w += b.w;
    return a;
}

__host__ __device__ inline float3 &operator-=(float3 &a, const float3 &b)
{
    a.x -= b.x;
    a.y -= b.y;
    a.z -= b.z;
    return a;
}
__host__ __device__ inline float3 &operator*=(float3 &v, float s)
{
    v.x *= s;
    v.y *= s;
    v.z *= s;
    return v;
}
__host__ __device__ inline float dot(float3 a, float3 b)
{
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
__host__ __device__ inline float length(float3 v)
{
    return sqrt(dot(v, v));
}
__host__ __device__ inline float3 normalize(float3 v)
{
    float l = length(v);
    return (l > 0.0f) ? v / l : float3{0, 0, 0};
}
__device__ __forceinline__ float lerp(float a, float b, float t)
{
    return a + t * (b - a);
}

__device__ inline float randf(unsigned int seed)
{
    seed ^= seed << 13;
    seed ^= seed >> 17;
    seed ^= seed << 5;
    return (float)(seed & 0xFFFFFF) / (float)0xFFFFFF;
}