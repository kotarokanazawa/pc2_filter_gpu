#pragma once
#include <vector>
#include <cstdint>

extern "C" bool gpu_radius_outlier_filter_xyz(
    const float* h_x, const float* h_y, const float* h_z, int n,
    float radius, int min_neighbors, float voxel_size,
    std::vector<float>& out_x, std::vector<float>& out_y, std::vector<float>& out_z);
