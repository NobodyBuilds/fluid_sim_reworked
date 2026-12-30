#pragma once
#include "branch.h"
#include "trace.cuh"

namespace film {
static Scene scene{};
static float3* sum=nullptr;
static size_t cells=0,pixels=0;

static bool check(cudaError_t error) {
    if(error==cudaSuccess) return true;
    progress.error=cudaGetErrorString(error);
    return false;
}

template<class T>
static bool reserve(T*& ptr,size_t& capacity,size_t n) {
    if(capacity>=n) return true;
    if(ptr && !check(cudaFree(ptr))) return false;
    ptr=nullptr;
    capacity=0;
    if(!check(cudaMalloc(&ptr,n*sizeof(T)))) return false;
    capacity=n;
    return true;
}

// Map the same write-discard PBO as Ray Marcher only for the finished sample.
// Keep accumulation separate so the preview can reuse that PBO while paused.
static bool display() {
    if(!rayPBOResource || !check(cudaGraphicsMapResources(1,&rayPBOResource))) {
        if(!progress.error) progress.error="Ray PBO unavailable";
        return false;
    }
    uchar4* out=nullptr;
    size_t bytes=0;
    int n=scene.width*scene.height;
    if(check(cudaGraphicsResourceGetMappedPointer((void**)&out,&bytes,rayPBOResource))) {
        if(bytes<size_t(n)*sizeof(uchar4)) progress.error="Window changed during rendering";
        else {
            present<<<(n+255)/256,256>>>(sum,out,n,scene.gain/progress.sample);
            check(cudaGetLastError());
        }
    }
    if(!check(cudaGraphicsUnmapResources(1,&rayPBOResource)) || progress.error) return false;
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER,s_rayPBO);
    glBindTexture(GL_TEXTURE_2D,s_rayTex);
    glTexSubImage2D(GL_TEXTURE_2D,0,0,0,scene.width,scene.height,GL_RGBA,GL_UNSIGNED_BYTE,nullptr);
    glBindTexture(GL_TEXTURE_2D,0);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER,0);
    return true;
}
}

void releaseCinema() {
    if(film::scene.grid) cudaFree(film::scene.grid);
    if(film::sum) cudaFree(film::sum);
    film::scene={};
    film::sum=nullptr;
    film::cells=film::pixels=0;
}

void beginCinemaFrame() {
    auto& s=film::scene;
    progress.complete=progress.dirty=false;
    progress.sample=progress.pixel=0;
    s.width=(int)settings.sw;
    s.height=(int)settings.sh;
    s.cell=cinema.voxel;
    s.step=fminf(cinema.march,s.cell);
    s.radius=settings.h*filmControl.radius;
    s.threshold=filmControl.threshold;
    s.bounces=cinema.bounces;
    s.tanHalf=tanf(settings.Fov*.00872664626f);
    s.aspect=settings.Aspect;
    s.eye=settings.campos;
    s.forward=settings.Forward;
    s.up=settings.Up;
    s.right=settings.Right;
    s.sun=settings.sundir;
    s.sunPower=settings.sunIntensity;
    s.gain=exp2f(cinema.exposure);
    s.scatter=cinema.scatter;
    s.absorption=cinema.absorption;
    s.nx=(int)ceilf((settings.maxX-settings.minX)/s.cell);
    s.ny=(int)ceilf((settings.maxY-settings.minY)/s.cell);
    s.nz=(int)ceilf((settings.maxz-settings.minZ)/s.cell);
    if(s.nx<1 || s.ny<1 || s.nz<1 || s.nx>32768 || s.ny>32768 || s.nz>32768 ||
       (size_t)s.nx*s.ny*s.nz>268435456u || s.width<1 || s.height<1 ||
       (size_t)s.width*s.height>67108864u || s.radius<=0) {
        progress.error="Invalid dimensions or grid over 1 GiB. Increase voxel size";
        return;
    }
    size_t n=(size_t)s.nx*s.ny*s.nz;
    if(!film::reserve(s.grid,film::cells,n) ||
       !film::reserve(film::sum,film::pixels,(size_t)s.width*s.height) ||
       !film::check(cudaMemset(s.grid,0,n*sizeof(float)))) return;
    if(settings.count>0) {
        film::deposit<<<(settings.count+255)/256,256>>>(s,positions,settings.count);
        film::check(cudaGetLastError());
    }
}

void sampleCinema() {
    auto& s=film::scene;
    int n=s.width*s.height;
    int count=n-progress.pixel;
    if(count>16384) count=16384;
    film::sampleTile<<<(count+255)/256,256>>>(s,film::sum,progress.pixel,count,progress.sample);
    // Bound the queue so Pause doesn't have to wait for a whole frame.
    if(!film::check(cudaGetLastError()) || !film::check(cudaDeviceSynchronize())) return;
    progress.pixel+=count;
    if(progress.pixel==n) {
        ++progress.sample;
        progress.pixel=0;
        if(film::display()) progress.complete=progress.sample>=cinema.samples;
    }
}
