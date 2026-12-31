#pragma once
#include "controls.h"
#include <cmath>

// Renderer options never write solver values.
static void DrawCinemaPanel(float width,float height) {
    auto& c=filmControl;
    auto& f=c.fluid;
    ImGui::SetNextWindowPos(ImVec2(0,0));
    ImGui::SetNextWindowSize(ImVec2(fminf(368.f,width),height));
    if(!ImGui::Begin("Cinematic",nullptr,ImGuiWindowFlags_NoMove |
            ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoCollapse)) {
        ImGui::End();
        return;
    }
    if(ImGui::Button("Back")) {
        leaveCinema();
        ImGui::End();
        return;
    }
    ImGui::SameLine();
    ImGui::BeginDisabled(!c.running() && (settings.h_cob || progress.error));
    if(ImGui::Button(c.running()?"Pause":c.state==FilmState::Setup?"Start":"Resume",
                     ImVec2(100,0))) toggleFilm();
    ImGui::EndDisabled();
    ImGui::SameLine();
    if(ImGui::Button("Stop")) stopFilm();
    if(progress.error) ImGui::TextWrapped("%s. Press Stop to reset.",progress.error);
    else if(settings.h_cob) ImGui::TextWrapped("Fix particles outside bounds before starting.");
    else if(c.preview()) ImGui::TextWrapped("Camera preview | Physics frozen. Space to run.");
    else ImGui::TextWrapped("Rendering | Move the camera or press Space to pause.");
    ImGui::Text("Frame %d    Samples %d / %d",progress.frame,progress.sample,cinema.samples);
    float fraction=progress.pixel/float(cinema.width*cinema.height);
    ImGui::ProgressBar((progress.sample+fraction)/cinema.samples,ImVec2(-1,5),"");
    ImGui::Text("Sim %.3fs    Elapsed %.1fs",progress.simulated,progress.elapsed);
    ImGui::Text("Physics %.2f ms    Render %.2f s",progress.physicsMs,progress.renderMs*.001);
    ImGui::Text("Total %.1f ms    VRAM %.1f MiB",progress.totalMs,progress.bytes/1048576.);
    if(progress.voxel>cinema.voxel+.001f)
        ImGui::TextDisabled("Effective voxel size %.3f (memory cap)",progress.voxel);
    if(c.peak>=0) {
        ImGui::Text("Compression %.2f%%    Peak %.2f%%",settings.compression*100.f,c.peak);
        ImGui::SetItemTooltip("Debug compression and largest positive density error at the last substep.");
    }
    if(c.running()) ImGui::TextDisabled("Pause to adjust settings.");
    ImGui::BeginDisabled(c.running());
    ImGui::PushItemWidth(154);
    constexpr auto clampInput=ImGuiSliderFlags_AlwaysClamp;
    bool image=false;
    int quality=cinema.preset;
    if(ImGui::Combo("Image quality",&quality,"High\0Ultra\0Extreme\0Custom\0")) {
        chooseFilmQuality(cinema,quality);
        image=true;
    }
    if(cinema.preset==3) {
        image|=ImGui::SliderInt("Samples",&cinema.samples,1,1024,"%d",clampInput);
        image|=ImGui::SliderInt("Bounces",&cinema.bounces,2,24,"%d",clampInput);
        image|=ImGui::SliderFloat("Voxel size",&cinema.voxel,.3f,1.f,"%.2f",clampInput);
        image|=ImGui::SliderFloat("March step",&cinema.march,.08f,.65f,"%.2f",clampInput);
    }
    if(ImGui::CollapsingHeader("Fluid | all qualities",ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::TextDisabled("Changes apply on the next physics step.");
        bool edit=ImGui::SliderInt("Substeps",&f.steps,1,64,"%d",clampInput);
        edit|=ImGui::DragFloat("Stiffness",&f.pressure,2,0,5000,"%.1f",clampInput);
        edit|=ImGui::DragFloat("Near pressure",&f.nearK,1,0,5000,"%.1f",clampInput);
        edit|=ImGui::DragFloat("XSPH",&f.xsph,.001f,0,1,"%.4f",clampInput);
        edit|=ImGui::DragFloat("Rest density",&f.rest,.0001f,.00001f,10,"%.5f",clampInput);
        edit|=ImGui::DragFloat("Gravity",&f.gravity,1,0,1000,"%.1f",clampInput);
        edit|=ImGui::DragFloat("Viscosity",&f.viscosity,.001f,0,10,"%.4f",clampInput);
        edit|=ImGui::DragFloat("Viscosity scale",&f.laplacian,.001f,0,100,"%.5f",clampInput);
        ImGui::SetItemTooltip("Both viscosity factors must be nonzero to apply viscosity.");
        edit|=ImGui::SliderFloat("Restitution",&f.bounce,0,1,"%.3f",clampInput);
        edit|=ImGui::DragFloat("Wall force",&f.wall,.1f,0,10000,"%.1f",clampInput);
        edit|=ImGui::DragFloat("Wall distance",&f.wallDistance,.01f,.001f,10,"%.3f",clampInput);
        if(ImGui::Button("Low compression")) { f.tune(); edit=true; }
        ImGui::SameLine();
        if(ImGui::Button("Lower stiffness")) {
            f.tune(); f.pressure=1200.f; edit=true;
        }
        c.fluidChanged|=edit;
    }
    if(ImGui::CollapsingHeader("Surface",ImGuiTreeNodeFlags_DefaultOpen)) {
        image|=ImGui::SliderFloat("Radius / h",&c.radius,.95f,1.55f,"%.2f",clampInput);
        image|=ImGui::SliderFloat("Iso threshold",&c.threshold,.55f,.88f,"%.2f",clampInput);
        ImGui::SetItemTooltip("Raise to separate droplets. Lower to fill gaps.");
        image|=ImGui::SliderFloat("Absorption",&cinema.absorption,.1f,3,"%.2f",clampInput);
        image|=ImGui::SliderFloat("Scatter",&cinema.scatter,0,2,"%.2f",clampInput);
        image|=ImGui::SliderFloat("Exposure",&cinema.exposure,-3,3,"%.2f EV",clampInput);

        image|=ImGui::Checkbox("Denoise",&cinema.denoise);
        image|=ImGui::SliderInt("Width",&cinema.width,160,3840,"%d",clampInput);
        image|=ImGui::SliderInt("Height",&cinema.height,90,2160,"%d",clampInput);

        if(ImGui::Button("Reset surface shape")) { c.radius=1.14f; c.threshold=.78f; image=true; }
    }
    if(ImGui::CollapsingHeader("Lighting")) {
        image|=ImGui::SliderFloat("Sun intensity",&settings.sunIntensity,0,10,"%.2f",clampInput);
        const auto dir=sky.sunDir;
        float az=atan2f(dir.z,dir.x), el=asinf(fminf(1.f,fmaxf(-1.f,dir.y)));
        bool sun=ImGui::SliderAngle("Azimuth",&az,-180,180);
        sun|=ImGui::SliderAngle("Elevation",&el,-89,89);
        if(sun) {
            sky.sunDir=glm::vec3(cosf(az)*cosf(el),sinf(el),sinf(az)*cosf(el));
            image=true;
        }
    }
    if(image) progress.dirty=true;
    ImGui::PopItemWidth();
    ImGui::EndDisabled();
    ImGui::End();
}
