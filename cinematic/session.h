#pragma once
// Included once from main.cu, after the existing simulation/camera helpers.
#include "controls.h"
#include <cmath>

namespace {
struct BeforeFilm {
    decltype(settings.shaderType) mode;
    FilmFluid fluid;
    bool longRun,paused,spawn,emit,autoPressure,debug,sph;
    float accumulator,intensity,compression;
    glm::vec3 sun;
    Camera cameraState;
} beforeFilm;

Camera filmCamera;
double filmStart,renderStart,pausedAt;
bool firstFilmFrame;

bool filmMoved() {
    return filmCamera.position!=camera.position || filmCamera.yaw!=camera.yaw ||
           filmCamera.pitch!=camera.pitch || filmCamera.fov!=camera.fov;
}
}

void selectCinema() {
    if(settings.shaderType==Cinematic) return;
    beforeFilm={settings.shaderType,{},settings.recordSim,settings.pause,settings.spawnstate,
        settings.addParticle,settings.tunepresssure,settings.debug,settings.sph,settings.accumulator,
        settings.sunIntensity,settings.compression,sky.sunDir,camera};
    beforeFilm.fluid.read(settings);
    if(!filmControl.initialized) {
        // Preserve scene-specific gravity, rest density, walls and viscosity.
        auto& f=filmControl.fluid;
        f=beforeFilm.fluid;
        f.tune();
        if(!(f.rest>0.f)) f.rest=.018f;
        filmControl.initialized=true;
    }
    settings.shaderType=Cinematic;
    settings.sph=true;
    settings.recordSim=true;
    settings.tunepresssure=false;
    settings.debug=false;
    settings.accumulator=0;
    filmControl.fluid.apply(settings);
    stopFilm();
    syncstruct();
}

void stopFilm() {
    if(settings.shaderType!=Cinematic) return;
    releaseCinema();
    if(filmMaxDensity) cudaFree(filmMaxDensity);
    filmMaxDensity=nullptr;
    filmControl.stop();
    filmControl.fluidChanged=true;
    settings.pause=true;
    progress={};
    firstFilmFrame=true;
    filmCamera=camera;
}

void leaveCinema() {
    if(settings.shaderType!=Cinematic) return;
    stopFilm();
    beforeFilm.fluid.apply(settings);
    settings.shaderType=beforeFilm.mode;
    settings.recordSim=beforeFilm.longRun;
    settings.pause=beforeFilm.paused;
    settings.spawnstate=beforeFilm.spawn;
    settings.addParticle=beforeFilm.emit && settings.count<settings.maxparticles*.98f &&
                         settings.flowcount<=settings.maxparticles-settings.count;
    settings.tunepresssure=beforeFilm.autoPressure;
    settings.debug=beforeFilm.debug;
    settings.sph=beforeFilm.sph;
    settings.compression=beforeFilm.compression;
    settings.accumulator=beforeFilm.accumulator;
    settings.sunIntensity=beforeFilm.intensity;
    sky.sunDir=beforeFilm.sun;
    camera=beforeFilm.cameraState;
    syncstruct();
}

void toggleFilm() {
    if(settings.shaderType!=Cinematic) return;
    auto& c=filmControl;
    double now=glfwGetTime();
    if(c.running()) {
        c.pause();
        pausedAt=now;
        settings.pause=true;
        return;
    }
    if(settings.h_cob || progress.error) return;
    if(c.state==FilmState::Setup) progress.started=now;
    else {
        double delay=now-pausedAt;
        progress.started+=delay; filmStart+=delay; renderStart+=delay;
    }
    if(filmMoved()) progress.dirty=true;
    filmCamera=camera;
    c.state=FilmState::Running;
    settings.pause=false;
}

static void tickCinema() {
    auto& c=filmControl;
    if(!c.running() || settings.sw<1 || settings.sh<1) return;
    if(settings.count<=0 || settings.count>settings.maxparticles) {
        progress.error="Invalid particle count";
        toggleFilm();
        return;
    }
    if(filmMoved()) {
        progress.dirty=true;
        toggleFilm();
        return;
    }
    progress.elapsed=glfwGetTime()-progress.started;
    if(firstFilmFrame || progress.dirty || progress.complete) {
        // An edit while paused re-exposes this state. Resume without edits
        // continues unfinished samples without spending another physics tick.
        bool advance=c.advance(firstFilmFrame,progress.complete,progress.dirty);
        filmStart=glfwGetTime();
        if(advance && c.fluidChanged) {
            c.fluid.apply(settings);
            syncstruct();
            c.fluidChanged=false;
        }
        if(advance) {
            beforeFilm.spawn=false;
            settings.spawnstate=false;
            if(settings.movingbox) changeboundsdynamic();
            int count=settings.count;
            if(count>=settings.maxparticles*.98f || settings.flowcount>settings.maxparticles-count)
                settings.addParticle=false;
            computephysics(settings.fixedDt);
            auto status=measureFilmDensity(count);
            if(status!=cudaSuccess) {
                progress.error=cudaGetErrorString(status);
                toggleFilm();
                return;
            }
            ++progress.frame;
            progress.simulated+=settings.fixedDt;
        }
        firstFilmFrame=false;
        renderStart=glfwGetTime();
        progress.physicsMs=(renderStart-filmStart)*1000;
        beginCinemaFrame();
    }
    double deadline=glfwGetTime()+.011;
    if(!progress.error && !progress.complete) {
        do { sampleCinema(); }
        while(!progress.error && !progress.complete && glfwGetTime()<deadline);
    }
    double now=glfwGetTime();
    progress.renderMs=(now-renderStart)*1000;
    progress.totalMs=(now-filmStart)*1000;
    if(progress.error) toggleFilm();
}
