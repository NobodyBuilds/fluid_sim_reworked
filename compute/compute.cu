#include "compute.h"

#include <atomic>
#include <cuda_runtime.h>

#include <cuda_runtime_api.h>
#include <curand_kernel.h>
#include <device_launch_parameters.h>
#include <iostream>

#include <vector>
#include "src/settings.cuh"
#include<fstream>

#include "state.cuh"
#include "mem.cuh"
#include "spatial.cuh"
#include "particle.cuh"
#include "kernels.cuh"
#include "debug.cuh"

extern "C" void computephysics(float dt)
{
    int blocks = (settings.count + THREADS - 1) / THREADS;
    int totalBodies = settings.count;
   
    float d_cellsize = settings.h * settings.cellSize; // tweaak it gng

   
    float deltaTime = dt / settings.substeps;


    if (!settings.pause)
    {
        for (int i = 0; i < settings.substeps; i++)
        {



            updatebodies(deltaTime);
              // acelrations reset

            if (settings.sph)
            {
                // builds grid and sorted arrays with pridicted positions
                 buildDynamicGrid(d_cellsize, positions, deltaTime); 


                fluidfuctions(d_cellsize,deltaTime);

                
               
            }

        }

        debugfluid(settings.debug);
        
       
       addmoreparticles(settings.addParticle,dt);
    }
    else {
       checkbounds();
    }

   

    
}



