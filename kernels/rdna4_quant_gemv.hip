// kernels/rdna4_quant_gemv.hip — Henry de Valence (hdevalence)
// RDNA 4 (gfx1201, Wave32) coalesced 4-bit packed (Q4_K + IQ4 LUT) GEMV (M=1)
// and small-batch GEMM (M=2..16 for DFlash-2 verify) with uint4 vectorized loads,
// LDS activation staging, gfx1201 WMMA fast path, and portable Wave32 FMA fallback (gfx1102).

#include <hip/hip_runtime.h>
#include <stdint.h>

namespace {

constexpr int WARP = 32;
constexpr int WAVES_PER_BLK = 4;
constexpr int MAX_M_REG = 16;

__device__ __forceinline__ float f16_to_f32(uint16_t b) {
    union { uint16_t u; _Float16 f; } v;
    v.u = b;
    return static_cast<float>(v.f);
}
__device__ __forceinline__ _Float16 f16_to_h(uint16_t b) {
    union { uint16_t u; _Float16 f; } v;
    v.u = b;
    return v.f;
}
__device__ __forceinline__ float wave_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down(v, off, WARP);
    return v;
}
__host__ __device__ __forceinline__ bool aligned16(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15ULL) == 0ULL;
}

template <bool IS_IQ4>
__global__ void quant_gemv_fma_kernel(
    const uint8_t* __restrict__ w_qs,
    const uint16_t* __restrict__ w_scales_f16,
    const uint16_t* __restrict__ w_mins_f16,
    const float* __restrict__ lut16,
    const uint16_t* __restrict__ x_f16,
    float* __restrict__ y_f32,
    int M, int N, int K, int use_vec16)
{
    __shared__ float s_lut[16];
    if constexpr (IS_IQ4) {
        if (threadIdx.x < 16) s_lut[threadIdx.x] = lut16[threadIdx.x];
        __syncthreads();
    }

    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * WAVES_PER_BLK + wave;
    if (n >= N) return;

    const uint8_t*  w_row = w_qs + static_cast<size_t>(n) * (K >> 1);
    const uint16_t* s_row = w_scales_f16 + static_cast<size_t>(n) * ((K + 31) >> 5);
    const uint16_t* m_row = IS_IQ4 ? nullptr : (w_mins_f16 + static_cast<size_t>(n) * ((K + 31) >> 5));

    for (int m0 = 0; m0 < M; m0 += MAX_M_REG) {
        const int mc = (M - m0 < MAX_M_REG) ? (M - m0) : MAX_M_REG;
        float acc[MAX_M_REG];
        #pragma unroll
        for (int mi = 0; mi < MAX_M_REG; ++mi) acc[mi] = 0.0f;

        if (use_vec16 && (K & 31) == 0) {
            const uint4* wv = reinterpret_cast<const uint4*>(w_row);
            const int nblk = K >> 5;
            for (int blk = lane; blk < nblk; blk += WARP) {
                const uint4 qv = wv[blk];
                const float d = f16_to_f32(s_row[blk]);
                const float mn = IS_IQ4 ? 0.0f : f16_to_f32(m_row[blk]);
                const uint32_t words[4] = { qv.x, qv.y, qv.z, qv.w };
                float w_reg[32];
                #pragma unroll
                for (int wi = 0; wi < 4; ++wi) {
                    uint32_t p = words[wi];
                    #pragma unroll
                    for (int bi = 0; bi < 4; ++bi) {
                        uint8_t b = static_cast<uint8_t>((p >> (bi * 8)) & 0xFFu);
                        int idx = (wi << 3) + (bi << 1);
                        if constexpr (IS_IQ4) {
                            w_reg[idx]     = d * s_lut[b & 0x0Fu];
                            w_reg[idx + 1] = d * s_lut[(b >> 4) & 0x0Fu];
                        } else {
                            w_reg[idx]     = d * static_cast<float>(b & 0x0Fu) - mn;
                            w_reg[idx + 1] = d * static_cast<float>((b >> 4) & 0x0Fu) - mn;
                        }
                    }
                }
                const int kb = blk << 5;
                for (int mi = 0; mi < mc; ++mi) {
                    const uint16_t* xp = x_f16 + static_cast<size_t>(m0 + mi) * K + kb;
                    float s = acc[mi];
                    #pragma unroll
                    for (int j = 0; j < 32; ++j) s = fmaf(w_reg[j], f16_to_f32(xp[j]), s);
                    acc[mi] = s;
                }
            }
        } else {
            for (int k = lane * 2; k < K; k += WARP * 2) {
                const uint8_t b = w_row[k >> 1];
                const int blk = k >> 5;
                const float d = f16_to_f32(s_row[blk]);
                const float w0 = IS_IQ4 ? (d * s_lut[b & 0x0Fu])
                                        : (d * static_cast<float>(b & 0x0Fu) - f16_to_f32(m_row[blk]));
                const float w1 = IS_IQ4 ? (d * s_lut[(b >> 4) & 0x0Fu])
                                        : (d * static_cast<float>((b >> 4) & 0x0Fu) - f16_to_f32(m_row[blk]));
                for (int mi = 0; mi < mc; ++mi) {
                    const uint16_t* xp = x_f16 + static_cast<size_t>(m0 + mi) * K + k;
                    float s = fmaf(w0, f16_to_f32(xp[0]), acc[mi]);
                    if (k + 1 < K) s = fmaf(w1, f16_to_f32(xp[1]), s);
                    acc[mi] = s;
                }
            }
        }
        for (int mi = 0; mi < mc; ++mi) {
            float tot = wave_sum(acc[mi]);
            if (lane == 0) y_f32[static_cast<size_t>(m0 + mi) * N + n] = tot;
        }
    }
}

#if defined(__gfx1201__)
typedef _Float16 half8_t  __attribute__((ext_vector_type(8)));
typedef float    float8_t __attribute__((ext_vector_type(8)));

template <bool IS_IQ4>
__global__ void quant_wmma_16x16_gfx12_kernel(
    const uint8_t* __restrict__ w_qs,
    const uint16_t* __restrict__ w_scales_f16,
    const uint16_t* __restrict__ w_mins_f16,
    const float* __restrict__ lut16,
    const uint16_t* __restrict__ x_f16,
    float* __restrict__ y_f32,
    int M, int N, int K)
{
    __shared__ _Float16 s_x[16][16];
    __shared__ float s_lut[16];
    const int lane = threadIdx.x & 31;
    const int lw = lane & 15;
    const int lg = lane >> 4;
    if constexpr (IS_IQ4) {
        if (lane < 16) s_lut[lane] = lut16[lane];
    }

    const int wn = blockIdx.x * 16 + lw;
    const int m0 = blockIdx.y * 16;
    const uint8_t*  w_row = w_qs + static_cast<size_t>(wn) * (K >> 1);
    const uint16_t* s_row = w_scales_f16 + static_cast<size_t>(wn) * ((K + 31) >> 5);
    const uint16_t* m_row = IS_IQ4 ? nullptr : (w_mins_f16 + static_cast<size_t>(wn) * ((K + 31) >> 5));

    float8_t c_frag = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int kt = 0; kt < K; kt += 16) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            int gm = m0 + lw;
            s_x[lw][lg * 8 + e] = (gm < M)
                ? f16_to_h(x_f16[static_cast<size_t>(gm) * K + kt + lg * 8 + e])
                : static_cast<_Float16>(0.0f);
        }
        __syncthreads();

        half8_t a_frag, b_frag;
        #pragma unroll
        for (int e = 0; e < 8; ++e) a_frag[e] = s_x[lw][lg * 8 + e];

        const int ks = kt + lg * 8;
        const int blk = ks >> 5;
        const float d = f16_to_f32(s_row[blk]);
        const float mn = IS_IQ4 ? 0.0f : f16_to_f32(m_row[blk]);
        const uint32_t packed = *reinterpret_cast<const uint32_t*>(w_row + (ks >> 1));
        #pragma unroll
        for (int bi = 0; bi < 4; ++bi) {
            uint8_t b = static_cast<uint8_t>((packed >> (bi * 8)) & 0xFFu);
            if constexpr (IS_IQ4) {
                b_frag[bi * 2]     = static_cast<_Float16>(d * s_lut[b & 0x0Fu]);
                b_frag[bi * 2 + 1] = static_cast<_Float16>(d * s_lut[(b >> 4) & 0x0Fu]);
            } else {
                b_frag[bi * 2]     = static_cast<_Float16>(d * static_cast<float>(b & 0x0Fu) - mn);
                b_frag[bi * 2 + 1] = static_cast<_Float16>(d * static_cast<float>((b >> 4) & 0x0Fu) - mn);
            }
        }
        c_frag = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_frag, b_frag, c_frag);
        __syncthreads();
    }
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        int gm = m0 + lg * 8 + e;
        if (gm < M) y_f32[static_cast<size_t>(gm) * N + wn] = c_frag[e];
    }
}
#endif

} // namespace

// Q4_K GEMV/GEMM: w_qs [N,K/2] (16B aligned), w_scales_f16 [N,K/32], w_mins_f16 [N,K/32], x_f16 [M,K], y_f32 [M,N]
extern "C" int rdna4_q4k_gemv_f16(
    const uint8_t* w_qs, const uint16_t* w_scales_f16, const uint16_t* w_mins_f16,
    const uint16_t* x_f16, float* y_f32, int M, int N, int K, void* stream)
{
    if (!w_qs || !w_scales_f16 || !w_mins_f16 || !x_f16 || !y_f32 || M <= 0 || N <= 0 || K <= 0 || (K & 1))
        return static_cast<int>(hipErrorInvalidValue);
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
#if defined(__gfx1201__)
    if (M >= 2 && (N % 16 == 0) && (K % 16 == 0)) {
        hipLaunchKernelGGL((quant_wmma_16x16_gfx12_kernel<false>),
            dim3(N / 16, (M + 15) / 16), dim3(WARP), 0, s,
            w_qs, w_scales_f16, w_mins_f16, nullptr, x_f16, y_f32, M, N, K);
        return static_cast<int>(hipGetLastError());
    }
#endif
    int vec16 = (aligned16(w_qs) && ((K & 31) == 0)) ? 1 : 0;
    hipLaunchKernelGGL((quant_gemv_fma_kernel<false>),
        dim3((N + WAVES_PER_BLK - 1) / WAVES_PER_BLK), dim3(WARP * WAVES_PER_BLK), 0, s,
        w_qs, w_scales_f16, w_mins_f16, nullptr, x_f16, y_f32, M, N, K, vec16);
    return static_cast<int>(hipGetLastError());
}

// IQ4 LUT GEMV/GEMM: w_qs [N,K/2], w_scales_f16 [N,K/32], lut16 [16], x_f16 [M,K], y_f32 [M,N]
extern "C" int rdna4_iq4_gemv_f16(
    const uint8_t* w_qs, const uint16_t* w_scales_f16, const float* lut16,
    const uint16_t* x_f16, float* y_f32, int M, int N, int K, void* stream)
{
    if (!w_qs || !w_scales_f16 || !lut16 || !x_f16 || !y_f32 || M <= 0 || N <= 0 || K <= 0 || (K & 1))
        return static_cast<int>(hipErrorInvalidValue);
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
#if defined(__gfx1201__)
    if (M >= 2 && (N % 16 == 0) && (K % 16 == 0)) {
        hipLaunchKernelGGL((quant_wmma_16x16_gfx12_kernel<true>),
            dim3(N / 16, (M + 15) / 16), dim3(WARP), 0, s,
            w_qs, w_scales_f16, nullptr, lut16, x_f16, y_f32, M, N, K);
        return static_cast<int>(hipGetLastError());
    }
#endif
    int vec16 = (aligned16(w_qs) && ((K & 31) == 0)) ? 1 : 0;
    hipLaunchKernelGGL((quant_gemv_fma_kernel<true>),
        dim3((N + WAVES_PER_BLK - 1) / WAVES_PER_BLK), dim3(WARP * WAVES_PER_BLK), 0, s,
        w_qs, w_scales_f16, nullptr, lut16, x_f16, y_f32, M, N, K, vec16);
    return static_cast<int>(hipGetLastError());
}
