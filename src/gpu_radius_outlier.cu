#include <cuda_runtime.h>

#include <thrust/device_vector.h>
#include <thrust/sort.h>
#include <thrust/copy.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/execution_policy.h>

#include <vector>
#include <cstdint>
#include <cmath>
#include <limits>

#include "pc2_filter_gpu/gpu_radius_outlier.hpp"

// 3D voxel index -> 64-bit key (simple hashing)
// 注意：範囲が巨大だと衝突の可能性があるので、必要ならより堅牢な方法にする
__host__ __device__ __forceinline__ uint64_t hash3i(int vx, int vy, int vz)
{
  // 21 bits each (signed -> bias)
  const int B = 1 << 20; // bias
  uint64_t x = (uint64_t)(vx + B) & ((1ull<<21)-1);
  uint64_t y = (uint64_t)(vy + B) & ((1ull<<21)-1);
  uint64_t z = (uint64_t)(vz + B) & ((1ull<<21)-1);
  return (x << 42) | (y << 21) | z;
}

__global__ void build_keys_kernel(
    const float* xs, const float* ys, const float* zs, int n,
    float inv_vox,
    uint64_t* keys, int* idx)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;

  float x = xs[i], y = ys[i], z = zs[i];
  if (!isfinite(x) || !isfinite(y) || !isfinite(z)) {
    // invalid点は特殊keyにして後で弾く
    keys[i] = 0xffffffffffffffffull;
    idx[i]  = i;
    return;
  }

  int vx = (int)floorf(x * inv_vox);
  int vy = (int)floorf(y * inv_vox);
  int vz = (int)floorf(z * inv_vox);

  keys[i] = hash3i(vx, vy, vz);
  idx[i]  = i;
}

__global__ void mark_voxel_starts_kernel(
    const uint64_t* keys_sorted, int n,
    int* voxel_start, int* voxel_end,
    uint64_t* voxel_key_out, int* voxel_count)
{
  // keys_sorted の境界（新しいvoxelの開始点）を見つける
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;

  uint64_t k = keys_sorted[i];
  if (k == 0xffffffffffffffffull) return; // invalid

  bool is_start = (i == 0) || (keys_sorted[i-1] != k);
  bool is_end   = (i == n-1) || (keys_sorted[i+1] != k);

  if (is_start) {
    int v = atomicAdd(voxel_count, 1);
    voxel_key_out[v] = k;
    voxel_start[v]   = i;
  }
  if (is_end) {
    // end は「同じ key の voxel_index」に書く必要があるので、
    // ここでは一旦 voxel_end_tmp に書いておき、後で整列させるのが本来安全。
    // ただし start/end を同時に作る簡略化のため、endは別カーネルで作る。
  }
}

__global__ void mark_voxel_ends_kernel(
    const uint64_t* keys_sorted, int n,
    const uint64_t* voxel_keys, int voxel_n,
    int* voxel_end)
{
  // voxel_keys[v] の最後の位置+1 を voxel_end[v] に入れる
  // ここは二分探索でもよいが、簡単のため keys_sorted を走査して end を埋める
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;

  uint64_t k = keys_sorted[i];
  if (k == 0xffffffffffffffffull) return;

  bool is_end = (i == n-1) || (keys_sorted[i+1] != k);
  if (!is_end) return;

  // k が voxel_keys のどれかを探す（voxel_nは通常 n より小さい）
  // 実用ではハッシュ/二分探索にする。ここはサンプルとして線形探索（重い）。
  for (int v=0; v<voxel_n; ++v){
    if (voxel_keys[v] == k){
      voxel_end[v] = i + 1;
      break;
    }
  }
}

__device__ __forceinline__ void unhash3i(uint64_t key, int& vx, int& vy, int& vz)
{
  const int B = 1 << 20;
  uint64_t x = (key >> 42) & ((1ull<<21)-1);
  uint64_t y = (key >> 21) & ((1ull<<21)-1);
  uint64_t z = (key      ) & ((1ull<<21)-1);
  vx = (int)x - B;
  vy = (int)y - B;
  vz = (int)z - B;
}

__device__ __forceinline__ int find_voxel_index_linear(
    const uint64_t* voxel_keys, int voxel_n, uint64_t key)
{
  // サンプル用（線形探索）。実用は二分探索かハッシュにする。
  for (int v=0; v<voxel_n; ++v){
    if (voxel_keys[v] == key) return v;
  }
  return -1;
}

__global__ void count_neighbors_kernel(
    const float* xs, const float* ys, const float* zs, int n,
    float radius2, float inv_vox,
    const uint64_t* keys_sorted, const int* idx_sorted,
    const uint64_t* voxel_keys, const int* voxel_start, const int* voxel_end, int voxel_n,
    int min_neighbors,
    uint8_t* keep)
{
  int pi = blockIdx.x * blockDim.x + threadIdx.x;
  if (pi >= n) return;

  float x = xs[pi], y = ys[pi], z = zs[pi];
  if (!isfinite(x) || !isfinite(y) || !isfinite(z)) { keep[pi]=0; return; }

  int vx = (int)floorf(x * inv_vox);
  int vy = (int)floorf(y * inv_vox);
  int vz = (int)floorf(z * inv_vox);

  int cnt = 0;

  // 27近傍 voxel
  for (int dz=-1; dz<=1; ++dz){
    for (int dy=-1; dy<=1; ++dy){
      for (int dx=-1; dx<=1; ++dx){
        uint64_t nk = hash3i(vx+dx, vy+dy, vz+dz);
        int v = find_voxel_index_linear(voxel_keys, voxel_n, nk);
        if (v < 0) continue;

        int s = voxel_start[v];
        int e = voxel_end[v];
        for (int t=s; t<e; ++t){
          int pj = idx_sorted[t];
          if (pj == pi) continue;
          float qx = xs[pj] - x;
          float qy = ys[pj] - y;
          float qz = zs[pj] - z;
          float d2 = qx*qx + qy*qy + qz*qz;
          if (d2 <= radius2){
            cnt++;
            if (cnt >= min_neighbors){
              keep[pi]=1;
              return;
            }
          }
        }
      }
    }
  }

  keep[pi]=0;
}

__global__ void gather_xyz_kernel_ror(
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

extern "C" bool gpu_radius_outlier_filter_xyz(
    const float* h_x, const float* h_y, const float* h_z, int n,
    float radius, int min_neighbors, float voxel_size,
    std::vector<float>& out_x, std::vector<float>& out_y, std::vector<float>& out_z)
{
  if (n <= 0) { out_x.clear(); out_y.clear(); out_z.clear(); return true; }
  if (radius <= 0.0f) return false;
  if (voxel_size <= 0.0f) voxel_size = radius;

  try {
    thrust::device_vector<float> d_x(h_x, h_x + n);
    thrust::device_vector<float> d_y(h_y, h_y + n);
    thrust::device_vector<float> d_z(h_z, h_z + n);

    thrust::device_vector<uint64_t> d_keys(n);
    thrust::device_vector<int> d_idx(n);

    float inv_vox = 1.0f / voxel_size;

    // build keys
    {
      int threads=256, blocks=(n+threads-1)/threads;
      build_keys_kernel<<<blocks,threads>>>(
        thrust::raw_pointer_cast(d_x.data()),
        thrust::raw_pointer_cast(d_y.data()),
        thrust::raw_pointer_cast(d_z.data()),
        n, inv_vox,
        thrust::raw_pointer_cast(d_keys.data()),
        thrust::raw_pointer_cast(d_idx.data()));
      cudaDeviceSynchronize();
    }

    // sort by key
    thrust::sort_by_key(thrust::device, d_keys.begin(), d_keys.end(), d_idx.begin());

    // allocate voxel arrays (worst-case n voxels)
    thrust::device_vector<int> d_voxel_start(n, -1);
    thrust::device_vector<int> d_voxel_end(n, -1);
    thrust::device_vector<uint64_t> d_voxel_keys(n);
    thrust::device_vector<int> d_voxel_count(1, 0);

    // mark starts (voxel_count gives voxel_n)
    {
      int threads=256, blocks=(n+threads-1)/threads;
      mark_voxel_starts_kernel<<<blocks,threads>>>(
        thrust::raw_pointer_cast(d_keys.data()), n,
        thrust::raw_pointer_cast(d_voxel_start.data()),
        thrust::raw_pointer_cast(d_voxel_end.data()),
        thrust::raw_pointer_cast(d_voxel_keys.data()),
        thrust::raw_pointer_cast(d_voxel_count.data()));
      cudaDeviceSynchronize();
    }

    int voxel_n = 0;
    {
      thrust::host_vector<int> h_cnt = d_voxel_count;
      voxel_n = h_cnt[0];
      if (voxel_n < 0) voxel_n = 0;
      if (voxel_n > n) voxel_n = n;
    }

    d_voxel_start.resize(voxel_n);
    d_voxel_end.resize(voxel_n);
    d_voxel_keys.resize(voxel_n);

    // fill ends (サンプル用に線形探索で埋める)
    {
      int threads=256, blocks=(n+threads-1)/threads;
      mark_voxel_ends_kernel<<<blocks,threads>>>(
        thrust::raw_pointer_cast(d_keys.data()), n,
        thrust::raw_pointer_cast(d_voxel_keys.data()), voxel_n,
        thrust::raw_pointer_cast(d_voxel_end.data()));
      cudaDeviceSynchronize();
    }

    // count neighbors -> keep
    thrust::device_vector<uint8_t> d_keep(n, 0);
    {
      int threads=256, blocks=(n+threads-1)/threads;
      count_neighbors_kernel<<<blocks,threads>>>(
        thrust::raw_pointer_cast(d_x.data()),
        thrust::raw_pointer_cast(d_y.data()),
        thrust::raw_pointer_cast(d_z.data()),
        n,
        radius*radius, inv_vox,
        thrust::raw_pointer_cast(d_keys.data()),
        thrust::raw_pointer_cast(d_idx.data()),
        thrust::raw_pointer_cast(d_voxel_keys.data()),
        thrust::raw_pointer_cast(d_voxel_start.data()),
        thrust::raw_pointer_cast(d_voxel_end.data()),
        voxel_n,
        min_neighbors,
        thrust::raw_pointer_cast(d_keep.data()));
      cudaDeviceSynchronize();
    }

    // compact indices
    thrust::device_vector<int> d_out_idx(n);
    auto begin = thrust::make_counting_iterator<int>(0);
    auto end   = begin + n;
    KeepPredicate pred{ thrust::raw_pointer_cast(d_keep.data()) };
    auto it_end = thrust::copy_if(thrust::device, begin, end, d_out_idx.begin(), pred);
    int out_n = (int)(it_end - d_out_idx.begin());
    d_out_idx.resize(out_n);

    // gather xyz
    thrust::device_vector<float> d_out_x(out_n), d_out_y(out_n), d_out_z(out_n);
    {
      int threads=256, blocks=(out_n+threads-1)/threads;
      gather_xyz_kernel_ror<<<blocks,threads>>>(
        thrust::raw_pointer_cast(d_out_idx.data()), out_n,
        thrust::raw_pointer_cast(d_x.data()),
        thrust::raw_pointer_cast(d_y.data()),
        thrust::raw_pointer_cast(d_z.data()),
        thrust::raw_pointer_cast(d_out_x.data()),
        thrust::raw_pointer_cast(d_out_y.data()),
        thrust::raw_pointer_cast(d_out_z.data()));
      cudaDeviceSynchronize();
    }

    // back to host
    out_x.resize(out_n); out_y.resize(out_n); out_z.resize(out_n);
    thrust::copy(d_out_x.begin(), d_out_x.end(), out_x.begin());
    thrust::copy(d_out_y.begin(), d_out_y.end(), out_y.begin());
    thrust::copy(d_out_z.begin(), d_out_z.end(), out_z.begin());
    return true;

  } catch (...) {
    return false;
  }
}
