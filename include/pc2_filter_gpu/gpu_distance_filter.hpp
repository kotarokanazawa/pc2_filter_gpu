#pragma once
#include <vector>

extern "C" bool gpu_transform_and_aabb_filter_xyz(
  const float* h_x, const float* h_y, const float* h_z, int n,
  const float T_rowmajor_4x4[16],   // dst_frame <- src_frame
  float min_x, float max_x,
  float min_y, float max_y,
  float min_z, float max_z,
  std::vector<float>& out_x,
  std::vector<float>& out_y,
  std::vector<float>& out_z);
