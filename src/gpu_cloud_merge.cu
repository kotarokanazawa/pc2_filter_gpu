#include <cuda_runtime.h>
#include <thrust/device_vector.h>
#include <thrust/copy.h>

#include <vector>
#include <cmath>

#include "pc2_filter_gpu/gpu_cloud_merge.hpp"

__global__ void transform_xyz_kernel_merge(
    const float* xs, const float* ys, const float* zs, int n,
    const float* T,
    float* out_x, float* out_y, float* out_z,
    int out_offset)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;

  float x = xs[i], y = ys[i], z = zs[i];
  if (!isfinite(x) || !isfinite(y) || !isfinite(z)) {
    // NaNはそのまま出す（必要なら除外に変更可）
    out_x[out_offset + i] = x;
    out_y[out_offset + i] = y;
    out_z[out_offset + i] = z;
    return;
  }

  float X = T[0]*x + T[1]*y + T[2]*z + T[3];
  float Y = T[4]*x + T[5]*y + T[6]*z + T[7];
  float Z = T[8]*x + T[9]*y + T[10]*z + T[11];

  out_x[out_offset + i] = X;
  out_y[out_offset + i] = Y;
  out_z[out_offset + i] = Z;
}

extern "C" bool gpu_transform_and_merge_xyz(
  const float* h_x1, const float* h_y1, const float* h_z1, int n1,
  const float* h_x2, const float* h_y2, const float* h_z2, int n2,
  const float T1_rowmajor_4x4[16],
  const float T2_rowmajor_4x4[16],
  std::vector<float>& out_x,
  std::vector<float>& out_y,
  std::vector<float>& out_z)
{
  if (n1 < 0 || n2 < 0) return false;
  const int out_n = n1 + n2;

  out_x.resize(out_n);
  out_y.resize(out_n);
  out_z.resize(out_n);
  if (out_n == 0) return true;

  try {
    thrust::device_vector<float> d_x1(h_x1, h_x1 + n1);
    thrust::device_vector<float> d_y1(h_y1, h_y1 + n1);
    thrust::device_vector<float> d_z1(h_z1, h_z1 + n1);

    thrust::device_vector<float> d_x2(h_x2, h_x2 + n2);
    thrust::device_vector<float> d_y2(h_y2, h_y2 + n2);
    thrust::device_vector<float> d_z2(h_z2, h_z2 + n2);

    thrust::device_vector<float> d_T1(16), d_T2(16);
    thrust::copy(T1_rowmajor_4x4, T1_rowmajor_4x4 + 16, d_T1.begin());
    thrust::copy(T2_rowmajor_4x4, T2_rowmajor_4x4 + 16, d_T2.begin());

    thrust::device_vector<float> d_out_x(out_n), d_out_y(out_n), d_out_z(out_n);

    // cloud1
    {
      int threads = 256;
      int blocks  = (n1 + threads - 1) / threads;
      transform_xyz_kernel_merge<<<blocks, threads>>>(
        thrust::raw_pointer_cast(d_x1.data()),
        thrust::raw_pointer_cast(d_y1.data()),
        thrust::raw_pointer_cast(d_z1.data()),
        n1,
        thrust::raw_pointer_cast(d_T1.data()),
        thrust::raw_pointer_cast(d_out_x.data()),
        thrust::raw_pointer_cast(d_out_y.data()),
        thrust::raw_pointer_cast(d_out_z.data()),
        0);
      cudaError_t e = cudaGetLastError();
      if (e != cudaSuccess) return false;
    }

    // cloud2
    {
      int threads = 256;
      int blocks  = (n2 + threads - 1) / threads;
      transform_xyz_kernel_merge<<<blocks, threads>>>(
        thrust::raw_pointer_cast(d_x2.data()),
        thrust::raw_pointer_cast(d_y2.data()),
        thrust::raw_pointer_cast(d_z2.data()),
        n2,
        thrust::raw_pointer_cast(d_T2.data()),
        thrust::raw_pointer_cast(d_out_x.data()),
        thrust::raw_pointer_cast(d_out_y.data()),
        thrust::raw_pointer_cast(d_out_z.data()),
        n1);
      cudaError_t e = cudaGetLastError();
      if (e != cudaSuccess) return false;
    }

    cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) return false;

    thrust::copy(d_out_x.begin(), d_out_x.end(), out_x.begin());
    thrust::copy(d_out_y.begin(), d_out_y.end(), out_y.begin());
    thrust::copy(d_out_z.begin(), d_out_z.end(), out_z.begin());
    return true;

  } catch (...) {
    return false;
  }
}
