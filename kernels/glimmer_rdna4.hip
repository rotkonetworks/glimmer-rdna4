// RDNA 4 (gfx1201, wave32) kernel skeleton for Muse-Glimmer-1.5-30B.
// Compile with: hipcc -O3 --offload-arch=gfx1201 -c kernels/glimmer_rdna4.hip
// Status: skeleton C ABI entrypoints (untested on hardware in this VM).

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <stdint.h>

static constexpr int WAVE_SIZE = 32; // RDNA 4 native wave32

__device__ __forceinline__ float wave_reduce_sum(float v) {
    #pragma unroll
    for (int offset = WAVE_SIZE / 2; offset > 0; offset >>= 1) {
        v += __shfl_down(v, offset, WAVE_SIZE);
    }
    return v;
}

__global__ void rmsnorm_f16_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ w,
    __half* __restrict__ out,
    int dim,
    float eps
) {
    int row = blockIdx.x;
    const __half* xr = x + static_cast<size_t>(row) * dim;
    __half* orow = out + static_cast<size_t>(row) * dim;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = __half2float(xr[i]);
        sum_sq += v * v;
    }

    __shared__ float smem[32];
    int lane = threadIdx.x & (WAVE_SIZE - 1);
    int wid = threadIdx.x / WAVE_SIZE;
    sum_sq = wave_reduce_sum(sum_sq);
    if (lane == 0) smem[wid] = sum_sq;
    __syncthreads();

    float total = 0.0f;
    if (wid == 0) {
        int nwaves = blockDim.x / WAVE_SIZE;
        total = (lane < nwaves) ? smem[lane] : 0.0f;
        total = wave_reduce_sum(total);
        if (lane == 0) smem[0] = rsqrtf(total / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    float inv_rms = smem[0];

    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = __half2float(xr[i]) * inv_rms * __half2float(w[i]);
        orow[i] = __float2half(v);
    }
}

extern "C" int glimmer_rmsnorm_f16(
    const void* x,
    const void* w,
    void* out,
    int rows,
    int dim,
    float eps,
    hipStream_t stream
) {
    constexpr int BLOCK = 256;
    rmsnorm_f16_kernel<<<rows, BLOCK, 0, stream>>>(
        reinterpret_cast<const __half*>(x),
        reinterpret_cast<const __half*>(w),
        reinterpret_cast<__half*>(out),
        dim,
        eps
    );
    return static_cast<int>(hipGetLastError());
}
