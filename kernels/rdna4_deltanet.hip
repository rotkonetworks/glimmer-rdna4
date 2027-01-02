// kernels/rdna4_deltanet.hip — Isis Agora Lovecruft (isislovecruft)
// Fused Wave32 Gated DeltaNet single-token (M=1) and chunkwise (M=1..16) verify kernels
// for the 39/52 recurrent layers of Muse-Glimmer-1.5-30B (hidden=6656, head_dim=128, num_heads=52).
//
// State Memory Layout:
//   state: [num_heads, head_dim, head_dim] row-major fp32, S[h, i, j] = state[(h*D + i)*D + j]
//          i = value dim (rows), j = key dim (contiguous columns), updated in-place.
// VGPR/LDS Tile Ownership (D=128, 8 Wave32s = 256 threads/block):
//   Each wave owns 16 rows; each lane holds 1 float4 per row (64 VGPRs/lane = full 64 KB head state
//   in VGPRs). q, k, v, gate, beta for chunk_len<=16 are staged in LDS (~24.1 KB) for single-launch
//   execution with zero intermediate HBM round-trips. Portable Wave32 FMA fallback for gfx1102.

#include <hip/hip_runtime.h>
#include <cstdint>

namespace {

constexpr int kWave = 32;
constexpr int kMaxChunk = 16;
constexpr int kD128 = 128;
constexpr int kD128Threads = 256; // 8 Wave32s
constexpr int kD128RowsPerWave = 16;

__device__ __forceinline__ float wave_sum_all(float v) {
    v += __shfl_xor(v, 16, kWave);
    v += __shfl_xor(v,  8, kWave);
    v += __shfl_xor(v,  4, kWave);
    v += __shfl_xor(v,  2, kWave);
    v += __shfl_xor(v,  1, kWave);
    return v;
}

__device__ __forceinline__ float fma32(float a, float b, float c) {
#if defined(__gfx1201__)
    return __builtin_fmaf(a, b, c);
#else
    return fmaf(a, b, c);
#endif
}

// D=128 specialized float4 Wave32 kernel (handles M=1 and M=1..16 with full VGPR state residency)
#if defined(__gfx1201__)
__launch_bounds__(kD128Threads, 2)
#else
__launch_bounds__(kD128Threads, 1)
#endif
__global__ void deltanet_chunk_d128_kernel(
    float* __restrict__ state, const float* __restrict__ q, const float* __restrict__ k,
    const float* __restrict__ v, const float* __restrict__ gate, const float* __restrict__ beta,
    float* __restrict__ out, int chunk_len, int num_heads)
{
    const int h = blockIdx.x, tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    __align__(16) __shared__ float s_q[kMaxChunk][kD128];
    __align__(16) __shared__ float s_k[kMaxChunk][kD128];
    __align__(16) __shared__ float s_v[kMaxChunk][kD128];
    __shared__ float s_g[kMaxChunk], s_b[kMaxChunk];

    const int head_stride = num_heads * kD128;
    for (int idx = tid; idx < chunk_len * kD128; idx += kD128Threads) {
        int t = idx >> 7, d = idx & 127;
        size_t gi = static_cast<size_t>(t) * head_stride + h * kD128 + d;
        s_q[t][d] = q[gi]; s_k[t][d] = k[gi]; s_v[t][d] = v[gi];
    }
    if (tid < chunk_len) { s_g[tid] = gate[tid * num_heads + h]; s_b[tid] = beta[tid * num_heads + h]; }
    __syncthreads();

    const int row0 = wave * kD128RowsPerWave;
    float4* sh4 = reinterpret_cast<float4*>(state + static_cast<size_t>(h) * kD128 * kD128);
    float4 s_reg[kD128RowsPerWave];
    #pragma unroll
    for (int r = 0; r < kD128RowsPerWave; ++r) s_reg[r] = sh4[(row0 + r) * kWave + lane];

    for (int t = 0; t < chunk_len; ++t) {
        const float gt = s_g[t], bt = s_b[t];
        const float4 kr = reinterpret_cast<const float4*>(s_k[t])[lane];
        const float4 qr = reinterpret_cast<const float4*>(s_q[t])[lane];
        float* ot = out + static_cast<size_t>(t) * head_stride + h * kD128;

        #pragma unroll
        for (int r = 0; r < kD128RowsPerWave; ++r) {
            const int i = row0 + r;
            float4 s = s_reg[r];
            s.x *= gt; s.y *= gt; s.z *= gt; s.w *= gt;
            float vp = fma32(s.w, kr.w, fma32(s.z, kr.z, fma32(s.y, kr.y, s.x * kr.x)));
            const float delta = bt * (s_v[t][i] - wave_sum_all(vp));
            s.x = fma32(delta, kr.x, s.x); s.y = fma32(delta, kr.y, s.y);
            s.z = fma32(delta, kr.z, s.z); s.w = fma32(delta, kr.w, s.w);
            float acc = fma32(s.w, qr.w, fma32(s.z, qr.z, fma32(s.y, qr.y, s.x * qr.x)));
            const float o = wave_sum_all(acc);
            s_reg[r] = s;
            if (lane == 0) ot[i] = o;
        }
    }
    #pragma unroll
    for (int r = 0; r < kD128RowsPerWave; ++r) sh4[(row0 + r) * kWave + lane] = s_reg[r];
}

// Generic portable Wave32 kernel for any head_dim multiple of 32 (e.g. D=32, D=64 unit tests)
__global__ void deltanet_chunk_generic_kernel(
    float* __restrict__ state, const float* __restrict__ q, const float* __restrict__ k,
    const float* __restrict__ v, const float* __restrict__ gate, const float* __restrict__ beta,
    float* __restrict__ out, int chunk_len, int num_heads, int head_dim)
{
    extern __shared__ float smem[];
    float *s_q = smem, *s_k = smem + head_dim, *s_v = smem + 2 * head_dim;
    const int h = blockIdx.x, tid = threadIdx.x, wave = tid >> 5, nwaves = blockDim.x >> 5, lane = tid & 31;
    const size_t head_stride = static_cast<size_t>(num_heads) * head_dim;
    float* sh = state + static_cast<size_t>(h) * head_dim * head_dim;

    for (int t = 0; t < chunk_len; ++t) {
        size_t vb = static_cast<size_t>(t) * head_stride + h * head_dim;
        for (int idx = tid; idx < head_dim; idx += blockDim.x) {
            s_q[idx] = q[vb + idx]; s_k[idx] = k[vb + idx]; s_v[idx] = v[vb + idx];
        }
        __syncthreads();
        const float gt = gate[static_cast<size_t>(t) * num_heads + h];
        const float bt = beta[static_cast<size_t>(t) * num_heads + h];
        float* ot = out + vb;

        for (int i = wave; i < head_dim; i += nwaves) {
            float* row = sh + static_cast<size_t>(i) * head_dim;
            float vp = 0.0f;
            for (int j = lane; j < head_dim; j += kWave) {
                float s = row[j] * gt; row[j] = s; vp = fma32(s, s_k[j], vp);
            }
            const float delta = bt * (s_v[i] - wave_sum_all(vp));
            float acc = 0.0f;
            for (int j = lane; j < head_dim; j += kWave) {
                float s = fma32(delta, s_k[j], row[j]); row[j] = s; acc = fma32(s, s_q[j], acc);
            }
            const float o = wave_sum_all(acc);
            if (lane == 0) ot[i] = o;
        }
        __syncthreads();
    }
}

} // namespace

extern "C" int rdna4_deltanet_chunk_f32(
    float* state, const float* q, const float* k, const float* v,
    const float* gate, const float* beta, float* out,
    int chunk_len, int num_heads, int head_dim, void* stream)
{
    if (!state || !q || !k || !v || !gate || !beta || !out ||
        chunk_len <= 0 || chunk_len > kMaxChunk || num_heads <= 0 || head_dim <= 0 || (head_dim & 31))
        return static_cast<int>(hipErrorInvalidValue);
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    if (head_dim == kD128) {
        hipLaunchKernelGGL(deltanet_chunk_d128_kernel, dim3(num_heads), dim3(kD128Threads), 0, s,
            state, q, k, v, gate, beta, out, chunk_len, num_heads);
    } else {
        hipLaunchKernelGGL(deltanet_chunk_generic_kernel, dim3(num_heads), dim3(128),
            static_cast<size_t>(3) * head_dim * sizeof(float), s,
            state, q, k, v, gate, beta, out, chunk_len, num_heads, head_dim);
    }
    return static_cast<int>(hipGetLastError());
}

extern "C" int rdna4_deltanet_step_f32(
    float* state, const float* q, const float* k, const float* v,
    const float* gate, const float* beta, float* out,
    int num_heads, int head_dim, void* stream)
{
    return rdna4_deltanet_chunk_f32(state, q, k, v, gate, beta, out, 1, num_heads, head_dim, stream);
}
