#pragma once
#include <vector>

extern "C" bool gpu_transform_and_merge_xyz(
  const float* h_x1, const float* h_y1, const float* h_z1, int n1,
  const float* h_x2, const float* h_y2, const float* h_z2, int n2,
  const float T1_rowmajor_4x4[16],   // target <- frame1
  const float T2_rowmajor_4x4[16],   // target <- frame2
  std::vector<float>& out_x,
  std::vector<float>& out_y,
  std::vector<float>& out_z);
