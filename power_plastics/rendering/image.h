#pragma once
#include <optix.h>
#include <cuda_runtime.h>
struct Scene {
    OptixTraversableHandle handle;
    float3 *tri, *norm, *out;
    int *material;
    float3 origin, direction, right, up;
    int width, height, samples, scene;
    float focal, film, intensity, haze, roughness;
    int first, total;
};
