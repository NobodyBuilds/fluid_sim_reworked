#pragma once
#include <cstddef>

// Shared across all four image presets. XSPH is applied once per substep.
struct FilmFluid {
    int steps = 16;
    float pressure = 5000.f, nearK = 15.f, xsph = .14f;
    float rest = .018f, gravity = 98.f, viscosity = 0.f, laplacian = 0.f;
    float bounce = .8f, wall = 58.f, wallDistance = .25f;

    void tune() {
        steps=16; pressure=5000.f; nearK=15.f; xsph=.14f;
    }

    template<class Settings> void read(const Settings& s) {
        steps=s.substeps; pressure=s.pressure; nearK=s.nearpressure; xsph=s.epsilon;
        rest=s.rest_density; gravity=s.gravityforce;
        viscosity=s.visc; laplacian=s.viscosity;
        bounce=s.restitution; wall=s.wallrep; wallDistance=s.walldst;
    }
    template<class Settings> void apply(Settings& s) const {
        s.substeps=steps; s.pressure=pressure; s.nearpressure=nearK; s.epsilon=xsph;
        s.rest_density=rest; s.gravityforce=gravity;
        s.visc=viscosity; s.viscosity=laplacian;
        s.restitution=bounce; s.wallrep=wall; s.walldst=wallDistance;
    }
};

enum class FilmState { Setup, Running, Paused };
struct FilmControl {
    FilmState state=FilmState::Setup;
    FilmFluid fluid;
    bool initialized=false, fluidChanged=true;
    float radius=1.14f, threshold=.78f;
    float peak=-1.f;
    bool advance(bool first,bool complete,bool dirty) const {
        return running() && (first || (complete && !dirty));
    }
    bool running() const { return state==FilmState::Running; }
    bool preview() const { return !running(); }
    void pause() { if(running()) state=FilmState::Paused; }
    void stop() { state=FilmState::Setup; peak=-1.f; }
};

inline FilmControl filmControl;

template<class Options> void chooseFilmQuality(Options& q, int preset) {
    q.preset=preset;
    if(preset<0 || preset>2) return;
    q.samples=16<<(2*preset);
    q.bounces=4+4*preset;
    q.voxel=preset==0?.65f:preset==1?.5f:.4f;
    q.march=preset==0?.38f:preset==1?.25f:.15f;
}

void selectCinema();
void leaveCinema();
void toggleFilm();
void stopFilm();
