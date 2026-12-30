// CPU approximation for the published kernels. Use test_compression.py to
// extract the solver bodies and compile this file. Not a GPU benchmark.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include "controls.h"
using namespace std;
struct float4{float x,y,z,w; void operator+=(float4 a){x+=a.x;y+=a.y;z+=a.z;w+=a.w;}};
struct float3{float x,y,z;void operator+=(float3 a){x+=a.x;y+=a.y;z+=a.z;}};
float3 operator*(float a,float3 b){return {a*b.x,a*b.y,a*b.z};}
float3 operator*(float3 b,float a){return a*b;}
float3 operator/(float3 b,float a){return (1/a)*b;}
float3 operator-(float3 a,float3 b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
float3 make_float3(float x,float y,float z){return {x,y,z};}
#define __global__
#define __ldg(p) (*(p))
float rsqrtf(float a){return 1.f/sqrtf(a);}
struct dim{int x=0;}; dim threadIdx,blockIdx,blockDim;
constexpr int N=10*8*8;
struct Data{int count=N;float h=4,h2=16,particlemass=.2f,restDensity=.018f,pollycoef6=315/(64*3.141592653589793*262144),sdensity=pollycoef6*4096,spikycoef=15/(3.141592653589793*4096),ndensity=spikycoef*1024,spikyGradv=-45/(3.141592653589793*1024),neargrad=45/(3.141592653589793*4096),rep=58,dst=.25f,downf=98,minX=-30,minZ=-30,maxX=30,maxZ=30,minY=0,maxY=64,restitution=.8,viscK=0,viscstrength=0,pressure=170,nearpressure=40,epsilon=.018;};
Data d;
void getCell(float x,float y,float z,float s,int& a,int& b,int& c){a=floor(x/s)+9;b=floor(y/s)+1;c=floor(z/s)+9;}
int spatialHash(int x,int y,int z,int hs){return (unsigned(x)>=20 || unsigned(y)>=20 || unsigned(z)>=20) ? 7999 : (x*20+y)*20+z;}

#include "solver.inc"

void run(int sub,float pressure,float nearP,float eps,float vy){
 d.pressure=pressure;d.nearpressure=nearP;d.epsilon=eps;
 float4 x[N]={},v[N]={},a[N]={},xp[N],vp[N],ap[N];float3 delta[N];int neighbors[N],idx[N],keys[N],st[8000],end[8000];
 for(int i=0;i<N;i++){x[i]={(i%10-4.5f)*2.4f,(i/10%8)*2.4f+1.f,(i/80-3.5f)*2.4f,0}; v[i].y=vy;}
 float dt=1.f/(60*sub),maxcomp=0,maxspeed=0; double rms=0;
 for(int frame=0;frame<24;frame++){
  for(int t=0;t<sub;t++){
   memset(st,255,sizeof st);
   for(int i=0;i<N;i++){threadIdx.x=i;updateKernel(dt,x,v,a,{},1,false,0,0);int b,c,e;getCell(x[i].x,x[i].y,x[i].z,4,b,c,e);keys[i]=spatialHash(b,c,e,0);idx[i]=i;}
   stable_sort(idx,idx+N,[&](int i,int j){return keys[i]<keys[j];});
   for(int i=0;i<N;i++){int j=idx[i],k=keys[j];if(st[k]==-1)st[k]=i;end[k]=i+1;xp[i]=x[j];vp[i]=v[j];ap[i]=a[j];xp[i].x+=dt*v[j].x;xp[i].y+=dt*v[j].y;xp[i].z+=dt*v[j].z;}
   for(int i=0;i<N;i++){threadIdx.x=i;computeDensity(4,xp,vp,0,st,end,idx);}
   for(int i=0;i<N;i++){threadIdx.x=i;computePressure(4,xp,ap,vp,0,st,end,idx,neighbors,delta);}
   for(int i=0;i<N;i++){threadIdx.x=i;scatterarray(N,dt,ap,a,v,idx,delta);
    float comp=max(0.f,xp[i].w/d.restDensity-1);maxcomp=max(maxcomp,comp);rms+=comp*comp;
    maxspeed=max(maxspeed,sqrtf(v[i].x*v[i].x+v[i].y*v[i].y+v[i].z*v[i].z));}
  }
 }
 printf("%d %.0f %.0f %.4f %.0f %.3f %.3f %.1f\n",sub,pressure,nearP,eps,vy,100*maxcomp,100*sqrt(rms/(24*N*sub)),maxspeed);
}

int main() {
    puts("steps pressure near XSPH vy peak% rms% maxSpeed");
    FilmFluid film;
    film.tune();
    for (float vy : {0.f,-70.f}) {
        run(3,170,40,.018f,vy);
        run(16,500,40,.14f,vy);
        run(film.steps,film.pressure,film.nearK,film.xsph,vy);
    }
}
