#include <cuda_runtime.h>
#include <thrust/device_vector.h>
#include <thrust/copy.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/execution_policy.h>

#include <vector>
#include <cstdint>
#include <cmath>

#include "pc2_filter_gpu/gpu_distance_filter.hpp"

__global__ void mark_keep_kernel_dist(
    const float* xs, const float* ys, const float* zs, int n,
    const float* T,   // 4x4 row-major
    float min_x, float max_x,
    float min_y, float max_y,
    float min_z, float max_z,
    uint8_t* keep)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;

  float x = xs[i], y = ys[i], z = zs[i];
  if (!isfinite(x) || !isfinite(y) || !isfinite(z)) { keep[i]=0; return; }

  // dst = T * [x y z 1]^T
  float X = T[0]*x + T[1]*y + T[2]*z + T[3];
  float Y = T[4]*x + T[5]*y + T[6]*z + T[7];
  float Z = T[8]*x + T[9]*y + T[10]*z + T[11];

  keep[i] = (X>=min_x && X<=max_x &&
             Y>=min_y && Y<=max_y &&
             Z>=min_z && Z<=max_z) ? 1 : 0;
}

__global__ void gather_xyz_kernel_dist(
    const int* idx, int out_n,
    const float* xs, const float* ys, const float* zs, int n,
    const float* T,
    float* out_x, float* out_y, float* out_z)
{
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= out_n) return;

  int i = idx[j];
  if (i < 0 || i >= n) return;

  float x = xs[i], y = ys[i], z = zs[i];

  float X = T[0]*x + T[1]*y + T[2]*z + T[3];
  float Y = T[4]*x + T[5]*y + T[6]*z + T[7];
  float Z = T[8]*x + T[9]*y + T[10]*z + T[11];

  out_x[j]=X; out_y[j]=Y; out_z[j]=Z;
}

struct KeepPredicateDist
{
  const uint8_t* keep;
  __host__ __device__ bool operator()(int idx) const { return keep[idx] != 0; }
};

extern "C" bool gpu_transform_and_aabb_filter_xyz(
  const float* h_x, const float* h_y, const float* h_z, int n,
  const float T_rowmajor_4x4[16],
  float min_x, float max_x,
  float min_y, float max_y,
  float min_z, float max_z,
  std::vector<float>& out_x,
  std::vector<float>& out_y,
  std::vector<float>& out_z)
{
  if (n <= 0) { out_x.clear(); out_y.clear(); out_z.clear(); return true; }

  try {
    thrust::device_vector<float> d_x(h_x, h_x+n);
    thrust::device_vector<float> d_y(h_y, h_y+n);
    thrust::device_vector<float> d_z(h_z, h_z+n);

    thrust::device_vector<float> d_T(16);
    thrust::copy(T_rowmajor_4x4, T_rowmajor_4x4+16, d_T.begin());

    thrust::device_vector<uint8_t> d_keep(n, 0);

    // mark keep
    {
      int threads=256, blocks=(n+threads-1)/threads;
      mark_keep_kernel_dist<<<blocks,threads>>>(
        thrust::raw_pointer_cast(d_x.data()),
        thrust::raw_pointer_cast(d_y.data()),
        thrust::raw_pointer_cast(d_z.data()),
        n,
        thrust::raw_pointer_cast(d_T.data()),
        min_x,max_x,min_y,max_y,min_z,max_z,
        thrust::raw_pointer_cast(d_keep.data()));
      cudaError_t e = cudaGetLastError();
      if (e != cudaSuccess) return false;
      e = cudaDeviceSynchronize();
      if (e != cudaSuccess) return false;
    }

    // compact indices
    thrust::device_vector<int> d_out_idx(n);
    auto begin = thrust::make_counting_iterator<int>(0);
    auto end   = begin + n;
    KeepPredicateDist pred{ thrust::raw_pointer_cast(d_keep.data()) };
    auto it_end = thrust::copy_if(thrust::device, begin, end, d_out_idx.begin(), pred);
    int out_n = (int)(it_end - d_out_idx.begin());
    d_out_idx.resize(out_n);

    // gather transformed xyz
    thrust::device_vector<float> d_out_x(out_n), d_out_y(out_n), d_out_z(out_n);
    {
      int threads=256, blocks=(out_n+threads-1)/threads;
      gather_xyz_kernel_dist<<<blocks,threads>>>(
        thrust::raw_pointer_cast(d_out_idx.data()), out_n,
        thrust::raw_pointer_cast(d_x.data()),
        thrust::raw_pointer_cast(d_y.data()),
        thrust::raw_pointer_cast(d_z.data()),
        n,
        thrust::raw_pointer_cast(d_T.data()),
        thrust::raw_pointer_cast(d_out_x.data()),
        thrust::raw_pointer_cast(d_out_y.data()),
        thrust::raw_pointer_cast(d_out_z.data()));
      cudaError_t e = cudaGetLastError();
      if (e != cudaSuccess) return false;
      e = cudaDeviceSynchronize();
      if (e != cudaSuccess) return false;
    }

    out_x.resize(out_n); out_y.resize(out_n); out_z.resize(out_n);
    thrust::copy(d_out_x.begin(), d_out_x.end(), out_x.begin());
    thrust::copy(d_out_y.begin(), d_out_y.end(), out_y.begin());
    thrust::copy(d_out_z.begin(), d_out_z.end(), out_z.begin());
    return true;

  } catch (...) {
    return false;
  }
}
