#include <cuda_runtime.h>
#include <thrust/device_vector.h>
#include <thrust/copy.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/execution_policy.h>

#include <vector>
#include <cstdint>
#include <cmath>

#include "pc2_filter_gpu/gpu_self_filter.hpp"

__device__ __forceinline__ bool inside_box(const GpuBox& b, const float3& p)
{
  float qx = p.x - b.cx;
  float qy = p.y - b.cy;
  float qz = p.z - b.cz;

  // local = R^T * q
  float lx = b.r00*qx + b.r10*qy + b.r20*qz;
  float ly = b.r01*qx + b.r11*qy + b.r21*qz;
  float lz = b.r02*qx + b.r12*qy + b.r22*qz;

  return (fabsf(lx) <= b.hx) && (fabsf(ly) <= b.hy) && (fabsf(lz) <= b.hz);
}

__global__ void mark_keep_kernel(
    const float* xs, const float* ys, const float* zs, int n,
    const GpuBox* boxes, int m,
    uint8_t* keep) // keep=1なら残す
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;

  float x = xs[i], y = ys[i], z = zs[i];
  if (!isfinite(x) || !isfinite(y) || !isfinite(z)) { keep[i]=0; return; }

  float3 p = make_float3(x,y,z);

  for (int k=0;k<m;++k){
    if (inside_box(boxes[k], p)) { keep[i]=0; return; }
  }
  keep[i]=1;
}

// out[j] = in[idx[j]]
__global__ void gather_xyz_kernel_self(
    const int* idx, int out_n,
    const float* in_x, const float* in_y, const float* in_z,
    float* out_x, float* out_y, float* out_z)
{
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= out_n) return;
  int i = idx[j];
  out_x[j] = in_x[i];
  out_y[j] = in_y[i];
  out_z[j] = in_z[i];
}

struct KeepPredicate
{
  const uint8_t* keep;
  __host__ __device__ bool operator()(int idx) const { return keep[idx] != 0; }
};

extern "C" bool gpu_filter_points_xyz_remove_inside_boxes(
    const float* h_x, const float* h_y, const float* h_z, int n,
    const GpuBox* h_boxes, int m,
    std::vector<float>& out_x, std::vector<float>& out_y, std::vector<float>& out_z)
{
  if (n <= 0) { out_x.clear(); out_y.clear(); out_z.clear(); return true; }
  if (m < 0) return false;

  try {
    thrust::device_vector<float> d_x(h_x, h_x + n);
    thrust::device_vector<float> d_y(h_y, h_y + n);
    thrust::device_vector<float> d_z(h_z, h_z + n);

    thrust::device_vector<GpuBox> d_boxes;
    if (m > 0) d_boxes = thrust::device_vector<GpuBox>(h_boxes, h_boxes + m);

    thrust::device_vector<uint8_t> d_keep(n);

    // mark keep/remove
    {
      int threads = 256;
      int blocks  = (n + threads - 1) / threads;
      const GpuBox* d_boxes_ptr = (m>0) ? thrust::raw_pointer_cast(d_boxes.data()) : nullptr;
      uint8_t* d_keep_ptr = thrust::raw_pointer_cast(d_keep.data());

      mark_keep_kernel<<<blocks, threads>>>(
          thrust::raw_pointer_cast(d_x.data()),
          thrust::raw_pointer_cast(d_y.data()),
          thrust::raw_pointer_cast(d_z.data()),
          n, d_boxes_ptr, m, d_keep_ptr);

      cudaError_t e = cudaGetLastError();
      if (e != cudaSuccess) return false;
      e = cudaDeviceSynchronize();
      if (e != cudaSuccess) return false;
    }

    // compact indices that keep==1
    thrust::device_vector<int> d_idx(n);
    auto begin = thrust::make_counting_iterator<int>(0);
    auto end   = begin + n;
    KeepPredicate pred{ thrust::raw_pointer_cast(d_keep.data()) };

    auto it_end = thrust::copy_if(thrust::device, begin, end, d_idx.begin(), pred);
    int out_n = (int)(it_end - d_idx.begin());
    d_idx.resize(out_n);

    // gather xyz by custom kernel
    thrust::device_vector<float> d_out_x(out_n), d_out_y(out_n), d_out_z(out_n);
    {
      int threads = 256;
      int blocks  = (out_n + threads - 1) / threads;
      gather_xyz_kernel_self<<<blocks, threads>>>(
          thrust::raw_pointer_cast(d_idx.data()), out_n,
          thrust::raw_pointer_cast(d_x.data()),
          thrust::raw_pointer_cast(d_y.data()),
          thrust::raw_pointer_cast(d_z.data()),
          thrust::raw_pointer_cast(d_out_x.data()),
          thrust::raw_pointer_cast(d_out_y.data()),
          thrust::raw_pointer_cast(d_out_z.data()));
      cudaError_t e = cudaGetLastError();
      if (e != cudaSuccess) return false;
      e = cudaDeviceSynchronize();
      if (e != cudaSuccess) return false;
    }

    // back to host
    out_x.resize(out_n);
    out_y.resize(out_n);
    out_z.resize(out_n);
    thrust::copy(d_out_x.begin(), d_out_x.end(), out_x.begin());
    thrust::copy(d_out_y.begin(), d_out_y.end(), out_y.begin());
    thrust::copy(d_out_z.begin(), d_out_z.end(), out_z.begin());

    return true;
  } catch (...) {
    return false;
  }
}