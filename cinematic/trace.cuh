#pragma once
// Included after the existing ray marcher helpers in render.cu.
namespace film {
struct Scene {
    float *grid;
    int nx,ny,nz,width,height,bounces;
    float cell,step,radius,threshold,tanHalf,aspect;
    float absorption,scatter,gain,sunPower;
    float3 eye,forward,right,up,sun;
};

__global__ void deposit(Scene s,const float4* pos,int count) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count) return;
    auto p=pos[i];
    float3 a={(p.x-d.minX)/s.cell-.5f,(p.y-d.minY)/s.cell-.5f,(p.z-d.minZ)/s.cell-.5f};
    float r=s.radius/s.cell;
    int x1=min(s.nx-1,(int)floorf(a.x+r));
    int y1=min(s.ny-1,(int)floorf(a.y+r));
    int z1=min(s.nz-1,(int)floorf(a.z+r));
    for(int z=max(0,(int)ceilf(a.z-r));z<=z1;++z)
    for(int y=max(0,(int)ceilf(a.y-r));y<=y1;++y)
    for(int x=max(0,(int)ceilf(a.x-r));x<=x1;++x) {
        float3 b={x-a.x,y-a.y,z-a.z};
        float w=1-dot(b,b)/(r*r);
        if(w>0) atomicAdd(s.grid+(z*s.ny+y)*s.nx+x,w*w*w*w);
    }
}

__device__ float field(const Scene& s,float3 p) {
    return sampleVoxelsTrilinear(s.grid,p,s.cell,s.nx,s.ny,s.nz);
}

__device__ float3 normalAt(const Scene& s,float3 p) {
    float h=fmaxf(s.cell,.24f*s.radius);
    float3 x={h,0,0},y={0,h,0},z={0,0,h};
    return normalize({field(s,p-x)-field(s,p+x),field(s,p-y)-field(s,p+y),
                      field(s,p-z)-field(s,p+z)});
}

__device__ bool slab(float p,float v,float low,float high,float& start,float& end) {
    if(fabsf(v)<1.e-8f) return p>=low && p<=high;
    float a=(low-p)/v,b=(high-p)/v;
    start=fmaxf(start,fminf(a,b));
    end=fminf(end,fmaxf(a,b));
    return end>=start;
}

// Refine the first threshold crossing so changing march size doesn't quantize highlights.
__device__ bool hit(const Scene& s,float3 p,float3 v,bool inside,float& dist) {
    float a=0,b=1.e20f;
    if(!slab(p.x,v.x,d.minX,d.maxX,a,b) || !slab(p.y,v.y,d.minY,d.maxY,a,b)
        || !slab(p.z,v.z,d.minZ,d.maxZ,a,b)) return false;
    float lo=a;
    int steps=(int)ceilf((b-a)/s.step);
    for(int i=0;i<=steps;++i) {
        float hi=fminf(b,a+i*s.step);
        if((field(s,p+hi*v)>=s.threshold)!=inside) {
            for(int j=0;j<6;++j) {
                float mid=(lo+hi)*.5f;
                if((field(s,p+mid*v)>=s.threshold)==inside) lo=mid;
                else hi=mid;
            }
            dist=(lo+hi)*.5f;
            return true;
        }
        lo=hi;
    }
    dist=b;
    return inside;
}

__device__ float random01(unsigned& state) {
    state=state*1664525u+1013904223u;
    unsigned x=state;
    x=(x^(x>>16))*0x7feb352du;
    return ((x^(x>>15))>>8)*(1.f/16777216.f);
}

__device__ float3 product(float3 a,float3 b) {
    return {a.x*b.x,a.y*b.y,a.z*b.z};
}

__device__ float3 trace(const Scene& s,float3 v,unsigned& seed) {
    float3 p=s.eye,through={1,1,1},light={0,0,0};
    bool inside=field(s,p)>=s.threshold;
    for(int k=0;k<s.bounces;++k) {
        float distance=0;
        if(!hit(s,p,v,inside,distance)) break;
        if(inside) {
            float tau=distance*s.absorption;
            float3 tr={expf(-.14f*tau),expf(-.044f*tau),expf(-.021f*tau)};
            float3 lost=through-product(through,tr);
            light+=s.scatter*product(lost,{.004f,.071f,.16f});
            through=product(through,tr);
        }
        p+=distance*v;
        float3 n=normalAt(s,p);
        if(dot(n,n)<.01f) n=-v;
        if(dot(n,v)>0) n=-n;
        float cosI=clamp(-dot(n,v),0.f,1.f);
        float eta=inside?1.333f:1.f/1.333f;
        float cosT2=1-eta*eta*(1-cosI*cosI);
        float fresnel=.02037f+.97963f*powf(1-cosI,5.f);
        bool reflectRay=cosT2<=0 || random01(seed)<fresnel;
        if(reflectRay) v=normalize(v+2*cosI*n);
        else {
            v=normalize(eta*v+(eta*cosI-sqrtf(cosT2))*n);
            inside=!inside;
        }
        p+=(reflectRay?.04f:-.04f)*s.cell*n;
    }
    float3 env=getSkyColor(v,s.sun);
    if(v.y<-.0001f && p.y>d.minY-1) {
        float3 floorPoint=p+((d.minY-1-p.y)/v.y)*v;
        env=sampleFloorColor(floorPoint.x,floorPoint.z,s.sun)*s.sunPower;
    } else {
        env+=float3{1.f,.87f,.68f}*(5*s.sunPower*powf(clamp(dot(v,s.sun),0.f,1.f),1600.f));
    }
    return light+product(through,env);
}

__global__ void sampleTile(Scene s,float3* sum,int first,int n,int sample) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    i+=first;
    unsigned seed=(unsigned)i*0x9e3779b9u+(unsigned)sample*0xa511e9b3u;
    float x=(2*(i%s.width+random01(seed))/s.width-1)*s.tanHalf*s.aspect;
    float y=(1-2*(i/s.width+random01(seed))/s.height)*s.tanHalf;
    float3 rgb=trace(s,normalize(s.forward+x*s.right+y*s.up),seed);
    sum[i]=sample?sum[i]+rgb:rgb;
}

__device__ unsigned char channel(float c) {
    return (unsigned char)(255.f*sqrtf(clamp(c/(1.f+c),0.f,1.f))+.5f);
}

__global__ void present(const float3* sum,uchar4* out,int n,float scale) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    float3 rgb=sum[i]*scale;
    out[i]={channel(rgb.x),channel(rgb.y),channel(rgb.z),255};
}
} // namespace film
