#pragma once
#include "controls.h"
// Interface for the branch that predates the standalone Cinematic backend.
constexpr int Cinematic=3;
struct CinemaOptions {
    int preset=0, samples=16, bounces=4;
    float voxel=.65f, march=.38f, absorption=1, scatter=1, exposure=0;
};
struct CinemaProgress {
    int frame=0, sample=0, pixel=0;
    double started=0, elapsed=0, simulated=0, physicsMs=0, renderMs=0, totalMs=0;
    bool complete=false, dirty=false;
    const char* error=nullptr;
};
inline CinemaOptions cinema;
inline CinemaProgress progress;
void releaseCinema();
void beginCinemaFrame();
void sampleCinema();
