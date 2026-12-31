#include <glad/glad.h>
#include <GLFW/glfw3.h>
#include  <glm\gtc\type_ptr.hpp>
#include <glm\gtc\matrix_transform.hpp>
#include "imgui.h"
#include "imgui_impl_glfw.h"
#include "imgui_impl_opengl3.h"
#include "cinematic.cuh"
#include "main.h"
#include "ui.h"
#include <string>
#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <optional>
#include <functional>
#include <chrono>
#include "camera.h"
#include "render.cuh"
#include "compute/spatial/spatial.cuh"
#include "mem.cuh"
#include "state.cuh"
#include "floor.cuh"
#include "sky.h"
#include "particle.cuh"
#include "compute.h"
#include "buttons.h"
#define _USE_MATH_DEFINES
int currentWidth = (int)screenWidth;
int currentHeight = (int)screenHeight;



// CHANGE: OpenGL resources
GLuint vao = 0, vbo = 0;
size_t vbo_capacity = 0;
GLuint program = 0;
GLuint bboxProgram = 0;
GLuint bboxVAO = 0;
GLuint bboxVBO = 0;

GLint loc_uProj = -1, loc_uView = -1;
GLint loc_uLightDir = -1, loc_uCameraPos = -1;
static GLint loc_uPointMode = -1, loc_uViewportHeight = -1, loc_uParticleRadius = -1;
static GLfloat nativePointRange[2] = {1.0f, 1.0f};
GLint bloc_uProj = -1, bloc_uView = -1, bloc_uColor = -1;

const char *boxvert = R"glsl(
#version 330 core
layout (location = 0) in vec3 aPos;

uniform mat4 uProj;
uniform mat4 uView;

void main() {
    gl_Position = uProj * uView * vec4(aPos, 1.0);
}

)glsl";
const char *boxfrag = R"glsl(
#version 330 core
out vec4 FragColor;
uniform vec3 uColor;

void main() {
    FragColor = vec4(uColor, 1.1);
}


)glsl";

const char *vertexShaderSource = R"glsl(
#version 330 core
layout(location=0) in vec3 inCenterWorld;
uniform float uParticleRadius;
layout(location=2) in vec4 inColor;

uniform mat4 uProj;
uniform mat4 uView;
uniform bool uPointMode;
uniform float uViewportHeight;

flat out vec3 vColor;
out vec2 vOffset;

void main() {
    vec4 center = uView * vec4(inCenterWorld, 1.0);
    vColor = inColor.rgb;
    if (uPointMode) {
        // One vertex per instance, hardware-expanded into a camera-facing
        // square. The fragment shader still draws the same lit sphere.
        gl_Position = uProj * center;
        gl_PointSize = uProj[1][1]*uParticleRadius*uViewportHeight/max(-center.z,0.0001);
        vOffset = vec2(0.0);
    } else {
        // Tight quad fallback for particles near the camera or frustum edge.
        vec2 corner = vec2(float(gl_VertexID & 1),float((gl_VertexID >> 1) & 1))*2.0-1.0;
        center.xy += corner*uParticleRadius;
        gl_Position = uProj*center;
        vOffset = corner;
    }
}
)glsl";

const char *fragmentShaderSource = R"glsl(
#version 330 core
in vec2 vOffset;
flat in vec3 vColor;
out vec4 FragColor;
uniform vec3 uLightDir;
uniform bool uPointMode;

void main() {
    vec2 offset = uPointMode ? vec2(gl_PointCoord.x,1.0-gl_PointCoord.y)*2.0-1.0 : vOffset;
    float r2 = dot(offset,offset);
    if (r2 > 1.0) discard;
    // Unit sphere normal in the same view space as the light direction.
    vec3 normal = vec3(offset, sqrt(max(0.0,1.0-r2)));
    float light = 0.3 + 0.7 * max(dot(normal, uLightDir), 0.1);
    FragColor = vec4(vColor * light, 1.0);
}
)glsl";

GLuint quadShader = 0;
static GLint rayTextureLocation = -1;

void initQuadShader() {
    if (quadShader)
        return;

    const char* vsrc = R"(
        #version 330 core
        out vec2 uv;
        void main() {
            vec2 pos = vec2((gl_VertexID & 1) * 2, (gl_VertexID >> 1) * 2);
            uv = pos;
            gl_Position = vec4(pos * 2.0 - 1.0, 0.0, 1.0);
        }
    )";

    const char* fsrc = R"(
        #version 330 core
        in vec2 uv;
        out vec4 fragColor;
        uniform sampler2D rayTexture;
        void main() {
            fragColor = texture(rayTexture, vec2(uv.x, 1.0 - uv.y));
            if (fragColor.a <= 0.0) discard;
        }
    )";

    GLuint vs = glCreateShader(GL_VERTEX_SHADER);
    glShaderSource(vs, 1, &vsrc, nullptr);
    glCompileShader(vs);

    GLuint fs = glCreateShader(GL_FRAGMENT_SHADER);
    glShaderSource(fs, 1, &fsrc, nullptr);
    glCompileShader(fs);

    quadShader = glCreateProgram();
    glAttachShader(quadShader, vs);
    glAttachShader(quadShader, fs);
    glLinkProgram(quadShader);
    rayTextureLocation = glGetUniformLocation(quadShader, "rayTexture");

    glDeleteShader(vs);
    glDeleteShader(fs);
}
GLuint rayTex = 0;


void rayinit(int width, int height) {
    settings.sw = (float)width;
    settings.sh = (float)height;
    if (rayTex)
    {
        glDeleteTextures(1, &rayTex);
        rayTex = 0;
    }

    glGenTextures(1, &rayTex);
    glBindTexture(GL_TEXTURE_2D, rayTex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, width, height, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glBindTexture(GL_TEXTURE_2D, 0);

}

// CHANGE: Shader compilation helper
static GLuint compileShader(GLenum type, const char *src)
{
    GLuint s = glCreateShader(type);
    glShaderSource(s, 1, &src, nullptr);
    glCompileShader(s);
    GLint ok;
    glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    if (!ok)
    {
        char buf[1024];
        glGetShaderInfoLog(s, 1024, nullptr, buf);
        std::cerr << "Shader compile error: " << buf << "\n";
    }
    return s;
}

static GLuint createProgram(const char *vs, const char *fs)
{
    GLuint a = compileShader(GL_VERTEX_SHADER, vs);
    GLuint b = compileShader(GL_FRAGMENT_SHADER, fs);
    GLuint p = glCreateProgram();
    glAttachShader(p, a);
    glAttachShader(p, b);
    glLinkProgram(p);
    GLint ok;
    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    if (!ok)
    {
        char buf[1024];
        glGetProgramInfoLog(p, 1024, nullptr, buf);
        std::cerr << "Program link error: " << buf << "\n";
    }
    glDeleteShader(a);
    glDeleteShader(b);
    return p;
}

bool ensureVBOCapacity(size_t verts)
{
    // verts now counts particle instances, not expanded billboard vertices.
    if (verts <= vbo_capacity && vbo)
        return false;

    const size_t newCapacity = verts * 2 + 256;
    GLuint newVBO = 0;
    glGenBuffers(1, &newVBO);
    glBindBuffer(GL_ARRAY_BUFFER, newVBO);
    const size_t bufferSize = newCapacity * sizeof(float4);
    glBufferData(GL_ARRAY_BUFFER, bufferSize, nullptr, GL_STREAM_DRAW);
    const GLenum err = glGetError();
    if (err != GL_NO_ERROR)
    {
        printf("ERROR: OpenGL instance buffer allocation failed: %x\n", err);
        glDeleteBuffers(1, &newVBO);
        glBindBuffer(GL_ARRAY_BUFFER, 0);
        return false;
    }

    if (vbo)
    {
        releaseParticleBuffer();
        glDeleteBuffers(1, &vbo);
    }
    vbo = newVBO;
    vbo_capacity = newCapacity;
    printf("Allocating VBO with capacity for %zu instances (%.2f MB)\n",
           vbo_capacity, bufferSize / (1024.0 * 1024.0));

    if (vao == 0) glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    const GLsizei stride = sizeof(float4);

    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, stride, nullptr);
    glVertexAttribDivisor(0, 1);
    glDisableVertexAttribArray(1); // one uniform radius for all instances
    glEnableVertexAttribArray(2);
    glVertexAttribPointer(2, 4, GL_UNSIGNED_BYTE, GL_TRUE, stride, (void*)(3*sizeof(float)));
    glVertexAttribDivisor(2, 1);
    glDisableVertexAttribArray(3); // billboard offset comes from gl_VertexID

    glBindVertexArray(0);
    glBindBuffer(GL_ARRAY_BUFFER, 0);
    return true;
}

// CHANGE: Orthographic projection matrix
void setOrtho(float left, float right, float bottom, float top, float nearv, float farv, float *out4x4)
{
    float dx = right - left;
    float dy = top - bottom;
    float dz = farv - nearv;
    for (int i = 0; i < 16; ++i)
        out4x4[i] = 0.0f;
    out4x4[0] = 2.0f / dx;
    out4x4[5] = 2.0f / dy;
    out4x4[10] = -2.0f / dz;
    out4x4[12] = -(right + left) / dx;
    out4x4[13] = -(top + bottom) / dy;
    out4x4[14] = -(farv + nearv) / dz;
    out4x4[15] = 1.0f;
}

// CHANGE: World to screen coordinate conversion
inline void worldToScreen_topLeft(float wx, float wy, float &sx, float &sy, const View &v)
{
    float halfH = v.height * 0.5f * v.zoom;
    float halfW = v.width() * 0.5f * v.zoom;
    float left = v.cx - halfW;
    float top = v.cz - halfH;
    float scale = (float)currentHeight / (v.height * v.zoom);
    sx = (wx - left) * scale;
    sy = (wy - top) * scale;
}

float y, p;


void restartSimulation()
{   if(settings.maxparticles <settings.totalBodies)settings.maxparticles =settings.totalBodies *5;
    settings.count = settings.totalBodies;
    releaseRendering();
    freegrid();
    settings.samplecount = 0;
    freegpu();
    syncstruct();
    if (!initgpu(settings.maxparticles))
    {
        printf("Failed to allocate GPU memory for %d particles\n", settings.maxparticles);
        
    }
    if (!initlizegrid(settings.h*settings.cellSize))
    {
        printf("Failed to allocate dynamic grid for %d particles\n", settings.maxparticles);
        freegpu();
        return;
    }
   
    initFloor();
    registerBodies();
    settings.pause = true;
    settings.spawnstate = true;
}

void updatePhysics(float dt)
{
    if (settings.fuc_ms > settings.maxframetime)
        settings.addParticle = false;

    computephysics(dt);
}
void initBoundingBox()
{

    if (bboxVAO)
    {
        glDeleteVertexArrays(1, &bboxVAO);
        bboxVAO = 0;
    }
    if (bboxVBO)
    {
        glDeleteBuffers(1, &bboxVBO);
        bboxVBO = 0;
    }

    float boxVerts[] = {
        // bottom rectangle
        settings.minX, settings.minY, settings.minZ, settings.maxX, settings.minY, settings.minZ,
        settings.maxX, settings.minY, settings.minZ, settings.maxX, settings.maxY, settings.minZ,
        settings.maxX, settings.maxY, settings.minZ, settings.minX, settings.maxY, settings.minZ,
        settings.minX, settings.maxY, settings.minZ, settings.minX, settings.minY, settings.minZ,

        // top rectangle
        settings.minX, settings.minY, settings.maxz, settings.maxX, settings.minY, settings.maxz,
        settings.maxX, settings.minY, settings.maxz, settings.maxX, settings.maxY, settings.maxz,
        settings.maxX, settings.maxY, settings.maxz, settings.minX, settings.maxY, settings.maxz,
        settings.minX, settings.maxY, settings.maxz, settings.minX, settings.minY, settings.maxz,

        // vertical edges
        settings.minX, settings.minY, settings.minZ, settings.minX, settings.minY, settings.maxz,
        settings.maxX, settings.minY, settings.minZ, settings.maxX, settings.minY, settings.maxz,
        settings.maxX, settings.maxY, settings.minZ, settings.maxX, settings.maxY, settings.maxz,
        settings.minX, settings.maxY, settings.minZ, settings.minX, settings.maxY, settings.maxz,

        // mini spawn box verts
        settings.nx, settings.ny, settings.nz, settings.mx, settings.ny, settings.nz,
        settings.mx, settings.ny, settings.nz, settings.mx, settings.my, settings.nz,
        settings.mx, settings.my, settings.nz, settings.nx, settings.my, settings.nz,
        settings.nx, settings.my, settings.nz, settings.nx, settings.ny, settings.nz,

        settings.nx, settings.ny, settings.mz, settings.mx, settings.ny, settings.mz,
        settings.mx, settings.ny, settings.mz, settings.mx, settings.my, settings.mz,
        settings.mx, settings.my, settings.mz, settings.nx, settings.my, settings.mz,
        settings.nx, settings.my, settings.mz, settings.nx, settings.ny, settings.mz,

        settings.nx, settings.ny, settings.nz, settings.nx, settings.ny, settings.mz,
        settings.mx, settings.ny, settings.nz, settings.mx, settings.ny, settings.mz,
        settings.mx, settings.my, settings.nz, settings.mx, settings.my, settings.mz,
        settings.nx, settings.my, settings.nz, settings.nx, settings.my, settings.mz



    };

    glGenVertexArrays(1, &bboxVAO);
    glGenBuffers(1, &bboxVBO);

    glBindVertexArray(bboxVAO);
    glBindBuffer(GL_ARRAY_BUFFER, bboxVBO);
    glBufferData(GL_ARRAY_BUFFER, sizeof(boxVerts), boxVerts, GL_STATIC_DRAW);

    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 3 * sizeof(float), (void *)0);

    glBindVertexArray(0);


    settings.x = (int)ceil((settings.maxX - settings.minX) / settings.voxelSize);
    settings.y = (int)ceil((settings.maxY - settings.minY) / settings.voxelSize);
    settings.z = (int)ceil((settings.maxz - settings.minZ) / settings.voxelSize);

    if (settings.shaderType == RayMarcher) {
        reallocgrid();
    }

    if (positions) resizegrid(settings.h*settings.cellSize);
}
void calcKernels()
{
    float h2 = settings.h * settings.h;
    float h3 = settings.h * settings.h * settings.h;
    float h4 = h2 * h2;
    float h5 = h2 * h3;
    float h6 = h3 * h3;
    float h9 = h3 * h3 * h3;

    //  settings.rest_density = 0.1036f * powf(3.5f / settings.h, 3.0f);
    
    settings.pollycoef6 = 315.0f / (64.0f* settings.pi * h9);
    // settings.spikycoef2 = 15.0f / (2.0f*settings.pi * h5);  //density
    settings.Sdensity = settings.pollycoef6 * h6; // self density at r=0
    settings.spikycoef = 15.0f / (settings.pi * h6);
    settings.ndensity = settings.spikycoef * h5; // near self density at r=0
    settings.spikygradv = -45 / (settings.pi * h5);
    settings.neargrad = 45 / (settings.pi * h6);
    settings.h2 = settings.h * settings.h;

   
}
GLuint emptyvao;


static void drawImage(GLuint image)
{
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    // Composite the resolved frame over the scene without writing depth.
    glDisable(GL_DEPTH_TEST);
    glDepthMask(GL_FALSE);
    glUseProgram(quadShader);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, image);
    glUniform1i(rayTextureLocation, 0);
    glBindVertexArray(emptyvao);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glBindVertexArray(0);
    glUseProgram(0);
    glDepthMask(GL_TRUE);
    glEnable(GL_DEPTH_TEST);
    glDisable(GL_BLEND);
}

void drawAll()
{
    if (settings.shaderType == Cinematic) {
        glClearColor(0,0,0,1);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        if (cinemaTexture()) {
            float scale = std::min(float(currentWidth)/cinema.width, float(currentHeight)/cinema.height);
            int w = int(cinema.width*scale), h = int(cinema.height*scale);
            glViewport((currentWidth-w)/2, (currentHeight-h)/2, w, h);
            drawImage(cinemaTexture());
            glViewport(0,0,currentWidth,currentHeight);
        }
        return;
    }


    glEnable(GL_DEPTH_TEST);
    glEnable(GL_BLEND);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glm::mat4 proj = glm::perspective(
        glm::radians(camera.fov),
        (float)currentWidth / (float)currentHeight,
        1.0f,
        2000.0f);

    glm::mat4 viewMat = glm::lookAt(
        camera.position,
        camera.position + camera.forward,
        camera.up);
    glm::vec3 lightDir = glm::normalize(glm::vec3(1.0f, 0.6f, 1.0f));
    float aspect = (float)currentWidth / (float)currentHeight;
    const glm::mat4 invViewProj = glm::inverse(proj * viewMat);
    glm::vec2 resolution = glm::vec2(currentWidth, currentHeight);
    //   glm::vec4 invproj= 
    sky.render(invViewProj, sky.sunDir, resolution);

    if (settings.boundingBox)
    {
        // ── bounding box pass ────────────────────────────────────────────────────
        glUseProgram(bboxProgram);
        glUniformMatrix4fv(bloc_uProj, 1, GL_FALSE, glm::value_ptr(proj));
        glUniformMatrix4fv(bloc_uView, 1, GL_FALSE, glm::value_ptr(viewMat));
        glUniform3f(bloc_uColor, 1.0f, 1.0f, 1.0f);

        glBindVertexArray(bboxVAO);
        glLineWidth(1.0f);
        if (!settings.spawnstate)
        {

            glDrawArrays(GL_LINES, 0, 24);
        }
        else
        {
            glDrawArrays(GL_LINES, 0, 48);
        }

        glBindVertexArray(0);
        glUseProgram(0);
    }

    glDisable(GL_BLEND);
    glUseProgram(floorProgram);
    glUniformMatrix4fv(floor_uProj, 1, GL_FALSE, glm::value_ptr(proj));
    glUniformMatrix4fv(floor_uView, 1, GL_FALSE, glm::value_ptr(viewMat));
    glUniform3f(floor_uLightDir, sky.sunDir.x, sky.sunDir.y, sky.sunDir.z);
    glUniform1f(uTileSize, settings.tilesize);
    glUniform1f(uFloorSize, settings.floorbounds);
    glUniform1f(uVariation, settings.variationStrength);
    glUniform1f(uFloorCenterX, (settings.floorbounx + settings.floorboun_x) * 0.5f);
    glUniform1f(uFloorCenterY, (settings.floorbounz + settings.floorboun_z) * 0.5f);

    glUniform3f(uColor1, settings.color1R, settings.color1G, settings.color1B);
    glUniform3f(uColor2, settings.color2R, settings.color2G, settings.color2B);
    glUniform3f(uColor3, settings.color3R, settings.color3G, settings.color3B);
    glUniform3f(uColor4, settings.color4R, settings.color4G, settings.color4B);
    glBindVertexArray(floorVAO);
    glDrawArrays(GL_TRIANGLES, 0, floorverts_count / 3);
    glBindVertexArray(0);
    glUseProgram(0);

    if (settings.shaderType == Native)
    {
        glUseProgram(program);
        glUniformMatrix4fv(loc_uProj, 1, GL_FALSE, glm::value_ptr(proj));
        glUniformMatrix4fv(loc_uView, 1, GL_FALSE, glm::value_ptr(viewMat));
        const glm::vec3 lightDirView = glm::normalize(glm::vec3(viewMat * glm::vec4(sky.sunDir, 0.0f)));
        glUniform3fv(loc_uLightDir, 1, glm::value_ptr(lightDirView));
        glEnable(GL_DEPTH_TEST);
        glDepthMask(GL_TRUE);
        glDepthFunc(GL_LESS);

        // Point sprites are the cheapest billboards, but GL clips them by
        // their centers and limits their size. Use them only when even the
        // expanded simulation bounds are inside the frustum; otherwise the
        // same instance records are drawn as ordinary screen-facing quads.
        const glm::mat4 vp = proj * viewMat;
        const float r = settings.size;
        bool pointMode = nativePointRange[1] > 1.0f;
        float minW = 1e30f;
        for (int c=0; c<8 && pointMode; ++c)
        {
            const glm::vec4 corner(
                (c&1) ? settings.maxX+r : settings.minX-r,
                (c&2) ? settings.maxY+r : settings.minY-r,
                (c&4) ? settings.maxz+r : settings.minZ-r, 1.0f);
            const glm::vec4 clip = vp*corner;
            pointMode = clip.w>0.0f && fabsf(clip.x)<=clip.w &&
                        fabsf(clip.y)<=clip.w && fabsf(clip.z)<=clip.w;
            minW = fminf(minW, clip.w);
        }
        if (pointMode)
        {
            const float maxDiameter = r*proj[1][1]*(float)currentHeight/minW;
            pointMode = maxDiameter <= nativePointRange[1];
        }
        glUniform1i(loc_uPointMode, pointMode ? 1 : 0);
        glUniform1f(loc_uViewportHeight, (float)currentHeight);
        glUniform1f(loc_uParticleRadius, settings.size);
        glBindVertexArray(vao);
        if (pointMode)
        {
            glEnable(GL_PROGRAM_POINT_SIZE);
            glDrawArraysInstanced(GL_POINTS, 0, 1, settings.count);
            glDisable(GL_PROGRAM_POINT_SIZE);
        }
        else
        {
            glDrawArraysInstanced(GL_TRIANGLE_STRIP, 0, 4, settings.count);
        }
        glBindVertexArray(0);
        glUseProgram(0);
    }

    if (settings.shaderType == RayMarcher && rayRows.count) {
        glEnable(GL_SCISSOR_TEST);
        glScissor(0,currentHeight-rayRows.start-rayRows.count,currentWidth,rayRows.count);
        drawImage(rayTex);
        glDisable(GL_SCISSOR_TEST);
    }

}


float totalchange = 0.0f;
	bool decreasing = true;
    void changeboundsdynamic() {
		if (settings.pause) return;
        float dt = settings.fixedDt ;
        float value;

        value = settings.chnageamount * settings.fixedDt;
        if (totalchange >= settings.changelimit ) {
            decreasing = false;
        }
        if (totalchange <= -settings.changelimit) {
            decreasing = true;
        }
        if (decreasing) {
            settings.maxX -= value *dt;
            totalchange += value*dt;

        }
        else {
            settings.maxX += value*dt;
            totalchange -= value*dt;


        }
		initBoundingBox();


        syncstruct();
    }


#include "cinematic/density.cuh"
#include "cinematic/session.h"

// Frame the Ray Marcher preview like the output, including portrait and ultrawide.
static bool drawCinemaPreview()
{
    const float aspect = float(cinema.width) / cinema.height;
    const float screen = float(currentWidth) / currentHeight;
    const float fov = camera.fov;
    // Fit a wide shot horizontally, then crop unused rows or columns.
    if (aspect > screen)
        camera.fov = glm::degrees(2.f * atanf(tanf(glm::radians(.5f*fov)) * aspect/screen));
    settings.Fov = camera.fov;
    settings.shaderType = RayMarcher;
    bool ok = render(vbo, rayTex);
    if (ok) drawAll();
    settings.shaderType = Cinematic;
    settings.Fov = camera.fov = fov;
    if (!ok) return false;

    int w = std::min(currentWidth, int(currentHeight*aspect+.5f));
    int h = std::min(currentHeight, int(currentWidth/aspect+.5f));
    int x = (currentWidth-w)/2, y = (currentHeight-h)/2;
    glEnable(GL_SCISSOR_TEST);
    glClearColor(0,0,0,1);
    auto bar = [](int x, int y, int w, int h) {
        if (w>0 && h>0) {
            glScissor(x,y,w,h);
            glClear(GL_COLOR_BUFFER_BIT);
        }
    };
    bar(0,0,x,currentHeight);
    bar(x+w,0,currentWidth-x-w,currentHeight);
    bar(0,0,currentWidth,y);
    bar(0,y+h,currentWidth,currentHeight-y-h);
    glDisable(GL_SCISSOR_TEST);
    return true;
}


void updateCameraVectors(Camera &cam)
{
    float yawRad = glm::radians(cam.yaw);
    float pitchRad = glm::radians(cam.pitch);
    // Z-up world
    cam.forward = glm::normalize(glm::vec3(
        cos(yawRad) * cos(pitchRad),  // X
        sin(pitchRad),                // Y (UP)
        sin(yawRad) * cos(pitchRad)   // Z
    ));

    cam.right = glm::normalize(glm::cross(cam.forward, glm::vec3(0, 1, 0)));
    cam.up = glm::normalize(glm::cross(cam.right, cam.forward));
}
void cursorPosCallback(GLFWwindow *window, double xpos, double ypos)
{
    ImGuiIO &io = ImGui::GetIO();
    if (io.WantCaptureMouse)
        return;

    // Only rotate when holding left click
    if (!cameraRotating)
    {
        lastMouseX = xpos;
        lastMouseY = ypos;
        return;
    }

    if (firstMouse)
    {
        lastMouseX = xpos;
        lastMouseY = ypos;
        firstMouse = false;
    }

    float dx = (float)(xpos - lastMouseX);
    float dy = (float)(lastMouseY - ypos);

    lastMouseX = xpos;
    lastMouseY = ypos;

    dx *= mouseSensitivity;
    dy *= mouseSensitivity;

    camera.yaw += dx;
    camera.pitch += dy;

    if (camera.pitch > 89.0f)
        camera.pitch = 89.0f;
    if (camera.pitch < -89.0f)
        camera.pitch = -89.0f;

    updateCameraVectors(camera);
}
void mouseButtonCallback(GLFWwindow *window, int button, int action, int mods)
{
    ImGuiIO &io = ImGui::GetIO();
    if (io.WantCaptureMouse)
        return;

    if (button == GLFW_MOUSE_BUTTON_LEFT)
    {
        if (action == GLFW_PRESS)
        {
            cameraRotating = true;

            // 🔴 HARD RESET mouse origin
            glfwGetCursorPos(window, &lastMouseX, &lastMouseY);
            firstMouse = false;
        }
        else if (action == GLFW_RELEASE)
        {
            cameraRotating = false;
            firstMouse = true; // prepare for next drag
        }
    }
}
void scrollCallback(GLFWwindow *window, double xoffset, double yoffset)
{
    ImGuiIO &io = ImGui::GetIO();
    if (io.WantCaptureMouse)
        return;

    camera.fov -= (float)yoffset * scrollSensitivity;

    if (camera.fov < 15.0f)
        camera.fov = 15.0f;
    if (camera.fov > 120.0f)
        camera.fov = 120.0f;
}
void updateCameraMovement(GLFWwindow *window, float dt)
{

    float speed = 250.0f * dt; // tweak this

    if (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS)
        camera.position += camera.forward * speed;

    if (glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS)
        camera.position -= camera.forward * speed;

    if (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS)
        camera.position -= camera.right * speed;

    if (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS)
        camera.position += camera.right * speed;

    if (glfwGetKey(window, GLFW_KEY_Q) == GLFW_PRESS)
        camera.position += camera.up * speed;

    if (glfwGetKey(window, GLFW_KEY_E) == GLFW_PRESS)
        camera.position -= camera.up * speed;
}

void framebuffer_size_callback(GLFWwindow *w, int width, int height)
{
    if (width == 0 || height == 0)
        return;
    currentWidth = width;
    currentHeight = height;
    glViewport(0, 0, width, height);

    view.cx = width * 0.5f;
    view.cz = height * 0.5f;
    view.height = (float)height;
    view.aspect = (float)width / (float)height;

    settings.Fov = camera.fov;
    settings.Aspect = view.aspect;
    settings.Forward.x = camera.forward.x;
    settings.Forward.y = camera.forward.y;
    settings.Forward.z = camera.forward.z;
    settings.Up.x = camera.up.x;
    settings.Up.y = camera.up.y;
    settings.Up.z = camera.up.z;
    settings.Right.x = camera.right.x;
    settings.Right.y = camera.right.y;
    settings.Right.z = camera.right.z;
    settings.campos.x = camera.position.x;
    settings.campos.y = camera.position.y;
    settings.campos.z = camera.position.z;

    settings.x = (int)ceil((settings.maxX - settings.minX) / settings.voxelSize);
    settings.y = (int)ceil((settings.maxY - settings.minY) / settings.voxelSize);
    settings.z = (int)ceil((settings.maxz - settings.minZ) / settings.voxelSize);
    settings.sw = (float)width;
    settings.sh = (float)height;
    rayinit(width, height);


}
#include <cstring>
#include "cinematic/check_gpu.h"

int main(int argc, char** argv)
{
    const bool selfTest = argc==2 && std::strcmp(argv[1], "--cinematic-test")==0;
    bool passed = true;
    srand((unsigned)time(nullptr));
    // CHANGE: Initialize GLFW instead of SFML
    if (!glfwInit())
    {
        std::cerr << "Failed to init GLFW\n";
        return -1;
    }
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);

    if (selfTest) glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
    GLFWwindow *window = glfwCreateWindow(screenWidth, screenHeight, "fluid Simulation - OpenGL", nullptr, nullptr);
    if (!window)
    {
        std::cerr << "Failed create window\n";
        glfwTerminate();
        return -1;
    }
    glfwSetFramebufferSizeCallback(window, framebuffer_size_callback);
    glfwMakeContextCurrent(window);
    glfwSwapInterval(0);

    // CHANGE: Initialize GLAD instead of SFML GL
    if (!gladLoadGLLoader((GLADloadproc)glfwGetProcAddress))
    {
        std::cerr << "Failed to init GLAD\n";
        return -1;
    }
   // glEnable(GL_BLEND);
    //glBlendFunc(GL_SRC_ALPHA, GL_ONE);
    // glBlendFunc(GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
    
    glViewport(0, 0, screenWidth, screenHeight);

    // CHANGE: Setup callbacks before ImGui
    updateCameraVectors(camera);
    glfwSetCursorPosCallback(window, cursorPosCallback);
    glfwSetMouseButtonCallback(window, mouseButtonCallback);

    glfwSetScrollCallback(window, scrollCallback);


  

    // CHANGE: Initialize ImGui for GLFW+OpenGL3
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO &io = ImGui::GetIO();
    if (selfTest) io.IniFilename=nullptr;
    ImGui::StyleColorsDark();
    ImGui_ImplGlfw_InitForOpenGL(window, true);
    const char *glsl_version = "#version 330";
    ImGui_ImplOpenGL3_Init(glsl_version);

    // CHANGE: Create shader program
    program = createProgram(vertexShaderSource, fragmentShaderSource);
    bboxProgram = createProgram(boxvert, boxfrag);
    floorProgram = createProgram(floorVertexShader, floorFragmentShader);

    loc_uProj = glGetUniformLocation(program, "uProj");
    loc_uView = glGetUniformLocation(program, "uView");
    loc_uLightDir = glGetUniformLocation(program, "uLightDir");
    loc_uCameraPos = glGetUniformLocation(program, "uCameraPos");
    loc_uPointMode = glGetUniformLocation(program, "uPointMode");
    loc_uViewportHeight = glGetUniformLocation(program, "uViewportHeight");
    loc_uParticleRadius = glGetUniformLocation(program, "uParticleRadius");
    glGetFloatv(GL_ALIASED_POINT_SIZE_RANGE, nativePointRange);

    floor_uProj = glGetUniformLocation(floorProgram, "uProj");
    floor_uView = glGetUniformLocation(floorProgram, "uView");
    floor_uLightDir = glGetUniformLocation(floorProgram, "uLightDir");
    uTileSize = glGetUniformLocation(floorProgram, "uTileSize");
    uFloorSize = glGetUniformLocation(floorProgram, "uFloorSize");
    uVariation = glGetUniformLocation(floorProgram, "uVariation");
    uFloorCenterX = glGetUniformLocation(floorProgram, "uFloorCenterX");
    uFloorCenterY = glGetUniformLocation(floorProgram, "uFloorCenterY");
    uColor1 = glGetUniformLocation(floorProgram, "uColor1");
    uColor2 = glGetUniformLocation(floorProgram, "uColor2");
    uColor3 = glGetUniformLocation(floorProgram, "uColor3");
    uColor4 = glGetUniformLocation(floorProgram, "uColor4");

    bloc_uProj = glGetUniformLocation(bboxProgram, "uProj");
    bloc_uView = glGetUniformLocation(bboxProgram, "uView");
    bloc_uColor = glGetUniformLocation(bboxProgram, "uColor");

    settings.Fov = camera.fov;
    settings.Aspect = view.aspect;
    settings.Forward.x = camera.forward.x;
    settings.Forward.y = camera.forward.y;
    settings.Forward.z = camera.forward.z;
    settings.Up.x = camera.up.x;
    settings.Up.y = camera.up.y;
    settings.Up.z = camera.up.z;
    settings.Right.x = camera.right.x;
    settings.Right.y = camera.right.y;
    settings.Right.z = camera.right.z;
    settings.campos.x = camera.position.x;
    settings.campos.y = camera.position.y;
    settings.campos.z = camera.position.z;

	settings.sundir.x = sky.sunDir.x;
	settings.sundir.y = sky.sunDir.y;
	settings.sundir.z = sky.sunDir.z;
  





	syncstruct();
    calcKernels();
    initBoundingBox();
    sky.init();
    initFloor();

    if (!initgpu(settings.maxparticles))
    {
        printf("Failed to initialize GPU memory. Exiting.\n");
        return -1;
    }
    if (!initlizegrid(settings.h*settings.cellSize))
    {
        printf("Failed to initialize grid. Exiting.\n");
        freegpu();
        return -1;
    }
    if (!ensureVBOCapacity(settings.count)) return -1;
    initQuadShader();
	rayinit(currentWidth, currentHeight);
    glGenVertexArrays(1, &emptyvao);

    settings.samplecount = 0;
    registerBodies();


    double lastTime = glfwGetTime();
    double fpsClock = lastTime;

    view.cx = screenWidth * 0.5f;
    view.cz = screenHeight * 0.5f;
    view.height = (float)screenHeight;
    view.aspect = (float)screenWidth / (float)screenHeight;
    view.zoom = 1.0f;





  

    if (selfTest) passed=checkCinemaGPU();
    while (!selfTest && !glfwWindowShouldClose(window))
    {
        
        glfwPollEvents();
        ImGui_ImplOpenGL3_NewFrame();
        ImGui_ImplGlfw_NewFrame();
        ImGui::NewFrame();
        bool wasCinema = settings.shaderType == Cinematic;
        if (settings.gui) { ui_init(); }
        bool offline = settings.shaderType == Cinematic;

        if (!offline && settings.count >= (settings.maxparticles) * 0.98f)
        {
            settings.addParticle = false;
        }

        
        double now = glfwGetTime();
        double frameTime = now - lastTime;
        lastTime = now;
        if (!offline && !wasCinema) settings.accumulator += (float)frameTime;
        float dt = (float)frameTime;

        updateCameraMovement(window, dt);
        buttons(window);
        y = camera.yaw;
        p = camera.pitch;
        settings.wx = camera.position.x;
        settings.wy = camera.position.y;
        settings.wz = camera.position.z;

        settings.Fov = camera.fov;
        settings.Aspect = view.aspect;
        settings.Forward.x = camera.forward.x;
        settings.Forward.y = camera.forward.y;
        settings.Forward.z = camera.forward.z;
        settings.Up.x = camera.up.x;
        settings.Up.y = camera.up.y;
        settings.Up.z = camera.up.z;
        settings.Right.x = camera.right.x;
        settings.Right.y = camera.right.y;
        settings.Right.z = camera.right.z;
        settings.campos.x = camera.position.x;
        settings.campos.y = camera.position.y;
        settings.campos.z = camera.position.z;

        
        settings.sundir.x = sky.sunDir.x;
        settings.sundir.y = sky.sunDir.y;
        settings.sundir.z = sky.sunDir.z;



		
        
        if (offline) tickCinema();
        else if (wasCinema) { /* Present the restored mode before the next physics tick. */ }
        else if (settings.recordSim)
        {
            if (settings.movingbox)changeboundsdynamic();
            updatePhysics(settings.fixedDt);
            settings.accumulator = 0.0f;
        }
        else
        {

            while (settings.accumulator >= settings.fixedDt)
            {
                if (settings.movingbox)changeboundsdynamic();
                updatePhysics(settings.fixedDt);

                settings.accumulator -= settings.fixedDt;
                
             
            }
            
        }
        if (settings.shaderType == Native && (size_t)settings.count > vbo_capacity &&
            !ensureVBOCapacity(settings.count)) break;
        const bool preview = offline && filmControl.preview();
        glClearColor(settings.bgColorR, settings.bgColorG, settings.bgColorB, 1.0f);
        if (preview) {
            if (!drawCinemaPreview()) break;
        } else {
            if (!offline && !render(vbo, rayTex)) break;
            drawAll();
        }

        ImGui::Render();
        ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());

        glfwSwapBuffers(window);
        if (preview)
            glfwWaitEventsTimeout(.006);

        // FPS measurement
        double elapsed = now - fpsClock;
        fpsClock = now;
        settings.fps = (elapsed > 0.0) ? 1.0 / elapsed : settings.fps;
        settings.fpsTimer += (float)elapsed;
        settings.fpsCount++;
        if (settings.fps > settings.maxFps)
            settings.maxFps = (float)settings.fps;
        if (settings.fps < settings.minFps)
            settings.minFps = (float)settings.fps;
        if (settings.fpsTimer >= 0.5f)
        {
            settings.avgFps = settings.fpsCount / settings.fpsTimer;
            settings.fpsTimer = 0.f;
            settings.fpsCount = 0;
        }
        settings.fuc_ms = (settings.avgFps > 0.0f) ? 1000.0f / settings.avgFps : 0.0f;
    }
   

    leaveCinema();
    releaseRendering();
    freegrid();
    freegpu();
    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();

    glDeleteProgram(bboxProgram);
    glDeleteProgram(floorProgram);
    glDeleteBuffers(1, &floorVBO);
    glDeleteBuffers(1, &bboxVBO);
    glDeleteVertexArrays(1, &floorVAO);
    glDeleteVertexArrays(1, &bboxVAO);
    glDeleteVertexArrays(1, &emptyvao);
    if (program)
        glDeleteProgram(program);
    if (quadShader)
        glDeleteProgram(quadShader);
    if (rayTex)
        glDeleteTextures(1, &rayTex);
    if (vbo)
        glDeleteBuffers(1, &vbo);
  
    if (vao)
        glDeleteVertexArrays(1, &vao);

    glfwDestroyWindow(window);
    glfwTerminate();

    return passed ? 0 : 2;
}
