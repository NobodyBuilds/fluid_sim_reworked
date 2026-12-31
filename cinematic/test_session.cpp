// C++17 host test. Run the production scheduler with a fake clock and backend.
#include "controls.h"
#include "../compute/rendering/cinematic.cuh"
constexpr int Cinematic=3;
CinemaOptions cinema;
CinemaProgress progress;
#include <initializer_list>
#include <cassert>
namespace glm { struct vec3 { float x,y,z; }; }
struct Camera { float position=2,yaw=5,pitch=10,fov=60; } camera;
struct { glm::vec3 sunDir{}; } sky;
struct Settings {
    int shaderType=1, count=400, flowcount=2, maxparticles=1000, substeps=3;
    float pressure=170, nearpressure=41, epsilon=.018f, rest_density=.018f;
    float gravityforce=3, visc=.1f, viscosity=.2f, restitution=.5f, wallrep=44, walldst=.3f;
    bool pause=false, spawnstate=true, addParticle=true, tunepresssure=true;
    bool debug=true, sph=false, recordSim=false, movingbox=false, h_cob=false;
    float fixedDt=1.f/60, accumulator=.01f, sunIntensity=2, compression=.1f, sw=800, sh=400;
} settings;
int physics=0, starts=0, samples=0;
unsigned* filmMaxDensity=nullptr;
constexpr int cudaSuccess=0;
void cudaFree(unsigned*) {}
const char* cudaGetErrorString(int) { return "error"; }
int measureFilmDensity(int) { return 0; }
void syncstruct() {}
void changeboundsdynamic() {}
void computephysics(float dt) { assert(dt==settings.fixedDt && !settings.pause); ++physics; }
double glfwGetTime() { static double now=0; return now+=.02; }
void releaseCinema() {}
void beginCinemaFrame() {
    ++starts;
    progress.dirty=progress.complete=false;
    progress.sample=0;
}
void sampleCinema() {
    ++samples;
    if(++progress.sample==3) progress.complete=true;
}
#include "session.h"

int main() {
    for(int mode : {1,2}) {
        physics=starts=samples=0;
        settings.shaderType=mode;
        settings.substeps=mode+2;
        selectCinema();
        tickCinema();
        assert(filmControl.preview() && !physics && !samples && !starts);
        assert(settings.recordSim && settings.sph && !settings.tunepresssure);
        const int wanted=mode==1?16:21;
        for(int i=0;i<4;i++) {
            chooseFilmQuality(cinema,i);
            assert(filmControl.fluid.steps==wanted);
            assert(filmControl.fluid.pressure==FilmFluid{}.pressure);
        }
        toggleFilm();
        tickCinema();
        assert(physics==1 && starts==1 && samples==1);
        toggleFilm();
        tickCinema();
        assert(filmControl.preview() && samples==1);
        toggleFilm();
        tickCinema();
        assert(physics==1 && starts==1 && samples==2);
        camera.position=9;
        tickCinema();
        assert(filmControl.preview() && samples==2);
        toggleFilm();
        tickCinema();
        assert(physics==1 && starts==2 && progress.sample==1);
        tickCinema(); tickCinema();
        assert(physics==1 && progress.complete);
        toggleFilm();
        filmControl.fluid.steps=21;
        filmControl.fluid.gravity=80;
        filmControl.fluidChanged=true;
        chooseFilmQuality(cinema,2);
        toggleFilm();
        tickCinema();
        assert(settings.substeps==21 && physics==2 && settings.gravityforce==80);
        stopFilm();
        tickCinema();
        assert(samples==6 && physics==2 && progress.frame==0);
        settings.h_cob=true;
        toggleFilm();
        assert(filmControl.preview());
        settings.h_cob=false;
        leaveCinema();
        assert(settings.shaderType==mode && settings.substeps==mode+2);
        assert(settings.pressure==170 && settings.nearpressure==41 && settings.epsilon==.018f);
        assert(settings.gravityforce==3 && settings.tunepresssure && settings.debug && !settings.sph);
        assert(!settings.pause && !settings.recordSim && settings.accumulator==.01f);
        assert(camera.position==2);
    }
}
