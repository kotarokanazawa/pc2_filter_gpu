#pragma once
#include <vector>
#include <cstdint>

struct GpuBox
{
  float cx, cy, cz;     // center
  float hx, hy, hz;     // half extents
  // rotation matrix R (world <- local), row-major
  // local = R^T (p - c) を使うので、ここは world<-local を持っておけばOK
  float r00, r01, r02;
  float r10, r11, r12;
  float r20, r21, r22;
};

extern "C" bool gpu_filter_points_xyz_remove_inside_boxes(
    const float* h_x, const float* h_y, const float* h_z, int n,
    const GpuBox* h_boxes, int m,
    std::vector<float>& out_x, std::vector<float>& out_y, std::vector<float>& out_z);
