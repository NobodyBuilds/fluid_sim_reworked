#pragma once
#include <cstddef>

// Host-only controls. These never enter the solver's constant buffer.
struct CinemaOptions {
    int preset = 0, samples = 16, bounces = 4;
    int width = 1280, height = 640;
    float voxel = 0.65f, march = 0.38f;
    float absorption = 1.f, scatter = 1.f, exposure = 0.f;
    bool denoise = true;
};

struct CinemaProgress {
    int frame = 0, sample = 0, pixel = 0;
    double started = 0, physicsMs = 0, renderMs = 0, totalMs = 0;
    double simulated = 0, elapsed = 0;
    bool complete = false, dirty = true;
    float voxel = 0;
    std::size_t bytes = 0;
    const char* error = nullptr;
};

extern CinemaOptions cinema;
extern CinemaProgress progress;
void selectCinema();
void leaveCinema();
void releaseCinema();
void beginCinemaFrame();
void sampleCinema();
unsigned int cinemaTexture();

