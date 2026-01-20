#pragma once
#include <vector>

extern "C" bool gpu_transform_xyz_only(
  const float* h_x, const float* h_y, const float* h_z, int n,
  const float T_rowmajor_4x4[16],     // output_frame <- input_frame
  std::vector<float>& out_x,
  std::vector<float>& out_y,
  std::vector<float>& out_z);
