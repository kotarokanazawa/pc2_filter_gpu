#include <cuda_runtime.h>
#include <thrust/device_vector.h>
#include <thrust/copy.h>

#include <vector>
#include <cmath>

#include "pc2_filter_gpu/gpu_pc2_transform.hpp"

__global__ void transform_xyz_kernel_tfonly(
    const float* xs, const float* ys, const float* zs, int n,
    const float* T, // 4x4 row-major
    float* out_x, float* out_y, float* out_z)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;

  float x = xs[i], y = ys[i], z = zs[i];
  if (!isfinite(x) || !isfinite(y) || !isfinite(z)) {
    out_x[i]=x; out_y[i]=y; out_z[i]=z;
    return;
  }

  float X = T[0]*x + T[1]*y + T[2]*z + T[3];
  float Y = T[4]*x + T[5]*y + T[6]*z + T[7];
  float Z = T[8]*x + T[9]*y + T[10]*z + T[11];

  out_x[i]=X; out_y[i]=Y; out_z[i]=Z;
}

extern "C" bool gpu_transform_xyz_only(
  const float* h_x, const float* h_y, const float* h_z, int n,
  const float T_rowmajor_4x4[16],
  std::vector<float>& out_x,
  std::vector<float>& out_y,
  std::vector<float>& out_z)
{
  if (n < 0) return false;
  out_x.resize(n); out_y.resize(n); out_z.resize(n);
  if (n == 0) return true;

  try {
    thrust::device_vector<float> d_x(h_x, h_x+n);
    thrust::device_vector<float> d_y(h_y, h_y+n);
    thrust::device_vector<float> d_z(h_z, h_z+n);

    thrust::device_vector<float> d_T(16);
    thrust::copy(T_rowmajor_4x4, T_rowmajor_4x4+16, d_T.begin());

    thrust::device_vector<float> d_ox(n), d_oy(n), d_oz(n);

    int threads=256, blocks=(n+threads-1)/threads;
    transform_xyz_kernel_tfonly<<<blocks,threads>>>(
      thrust::raw_pointer_cast(d_x.data()),
      thrust::raw_pointer_cast(d_y.data()),
      thrust::raw_pointer_cast(d_z.data()),
      n,
      thrust::raw_pointer_cast(d_T.data()),
      thrust::raw_pointer_cast(d_ox.data()),
      thrust::raw_pointer_cast(d_oy.data()),
      thrust::raw_pointer_cast(d_oz.data())
    );

    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return false;
    e = cudaDeviceSynchronize();
    if (e != cudaSuccess) return false;

    thrust::copy(d_ox.begin(), d_ox.end(), out_x.begin());
    thrust::copy(d_oy.begin(), d_oy.end(), out_y.begin());
    thrust::copy(d_oz.begin(), d_oz.end(), out_z.begin());
    return true;
  } catch (...) {
    return false;
  }
}
