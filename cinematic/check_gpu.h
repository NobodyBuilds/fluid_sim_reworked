#pragma once
// Run the production CUDA and interop paths without entering the interactive loop.
static bool checkCinemaGPU() {
    printf("Renderer %s, n=%d\n", glGetString(GL_RENDERER), settings.count);
    #define FILM_CHECK(expr) do { if(!(expr)) {printf("FAIL %d %s: %s\n",__LINE__,#expr,progress.error?progress.error:"");return false;} }while(0)
    syncstruct();
    FilmFluid orig;
    orig.read(settings);
    std::vector<float4> host(settings.count);
    struct Case { int steps; float pressure,nearK,eps; };
    const FilmFluid tuned;
    Case cases[]={{orig.steps,orig.pressure,orig.nearK,orig.xsph},
                  {tuned.steps,tuned.pressure,tuned.nearK,tuned.xsph}};
    for(auto c: cases) {
        settings.pause=false;
        settings.substeps=c.steps;settings.pressure=c.pressure;
        settings.nearpressure=c.nearK;settings.epsilon=c.eps;
        syncstruct(); registerBodies();
        double sum=0,peak=0;
        for(int f=0;f<90;f++){
            computephysics(settings.fixedDt);
            if(f%3!=2)continue;
            FILM_CHECK(cudaMemcpy(host.data(),positions_sorted,host.size()*sizeof(float4),cudaMemcpyDeviceToHost)==cudaSuccess);
            for(auto p:host){
                FILM_CHECK(p.w>0 && std::isfinite(p.w) && std::isfinite(p.x+p.y+p.z));
                sum+=fabs(p.w-settings.rest_density)/p.w;
                peak=std::max(peak,double(p.w/settings.rest_density-1));
            }
        }
        printf("steps %d k %.0f near %.0f xsph %.3f mean %.3f%% peak %.3f%%\n",c.steps,c.pressure,c.nearK,c.eps,100*sum/(host.size()*30),peak*100);
        fflush(stdout);
    }
    orig.apply(settings);settings.pause=true;syncstruct();registerBodies();
    FILM_CHECK(render(vbo,rayTex));
    selectCinema();
    ImGui_ImplOpenGL3_NewFrame(); ImGui_ImplGlfw_NewFrame(); ImGui::NewFrame(); ui_init(); ImGui::Render();
    for(int i=0;i<4;i++){chooseFilmQuality(cinema,i);FILM_CHECK(filmControl.fluid.steps==tuned.steps && filmControl.fluid.pressure==tuned.pressure);}
    chooseFilmQuality(cinema,0);
    tickCinema();FILM_CHECK(!progress.frame && !progress.sample && !cinemaTexture());
    FILM_CHECK(drawCinemaPreview());
    toggleFilm();tickCinema();
    FILM_CHECK(!progress.error && progress.frame==1 && !progress.complete);
    int pixel1=progress.pixel,sp=progress.sample;
    toggleFilm(); tickCinema();
    FILM_CHECK(filmControl.preview() && pixel1==progress.pixel && sp==progress.sample);
    toggleFilm();tickCinema();
    FILM_CHECK(progress.frame==1 && !progress.error);
    camera.yaw+=1;tickCinema();
    FILM_CHECK(filmControl.preview());
    camera.yaw-=1;
    toggleFilm();
    for(int i=0;i<3000 && !progress.complete && !progress.error;i++) tickCinema();
    FILM_CHECK(progress.complete && progress.frame==1 && !progress.error);
    drawAll();
    printf("frame done %d spp %.1fms peak %.2f%%\n",progress.sample,progress.totalMs,filmControl.peak);
    FILM_CHECK(cinemaTexture()!=0);
    toggleFilm();
    filmControl.fluid.steps=13;
    filmControl.fluidChanged=true;
    cinema.width=320;
    cinema.height=640;
    progress.dirty=true;
    FILM_CHECK(drawCinemaPreview() && settings.shaderType==Cinematic);
    toggleFilm();
    tickCinema();
    FILM_CHECK(progress.frame==1 && !progress.error);
    for(int i=0;i<3000 && !progress.complete && !progress.error;i++) tickCinema();
    FILM_CHECK(progress.complete && progress.frame==1);
    tickCinema();
    FILM_CHECK(progress.frame==2 && settings.substeps==13 && !progress.error);
    stopFilm();tickCinema();FILM_CHECK(!progress.frame && !cinemaTexture());
    leaveCinema();
    FILM_CHECK(settings.shaderType==Native && settings.substeps==orig.steps && settings.pressure==orig.pressure && render(vbo,rayTex));
    settings.shaderType=RayMarcher;selectCinema();leaveCinema();
    FILM_CHECK(settings.shaderType==RayMarcher && settings.substeps==orig.steps && render(vbo,rayTex));
    FILM_CHECK(cudaDeviceSynchronize()==cudaSuccess);
    printf("PASS preview, start, pause/resume, camera pause, no duplicate physics, interop, stop and restoration\n");
    #undef FILM_CHECK
    return true;
}
