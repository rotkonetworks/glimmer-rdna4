// kernels/rdna4_wmma_qattn.hip — Henry de Valence (hdevalence)
// RDNA 4 (gfx1201, Wave32) Q4/Q8 KV Flash-Decoding kernel (q_len=1..16, GQA 32Q/2KV, head_dim=128)
// for the 13 full-attention layers of Muse-Glimmer-1.5-30B with optional sliding window,
// zero-copy GQA broadcast, gfx1201 WMMA fast path, and portable Wave32 FMA fallback (gfx1102).

#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int WARP = 32;
constexpr int MAX_REG_D = 8;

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
__device__ __forceinline__ float wave_sum_all(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, WARP);
    return v;
}

template <bool IS_Q4>
__global__ void kv_flash_decode_fma_kernel(
    const uint16_t* __restrict__ q_f16,
    const void* __restrict__ k_quant, const uint16_t* __restrict__ k_scale_f16, const uint16_t* __restrict__ k_min_f16,
    const void* __restrict__ v_quant, const uint16_t* __restrict__ v_scale_f16, const uint16_t* __restrict__ v_min_f16,
    float* __restrict__ out_f32,
    int q_len, int kv_len, int num_q_heads, int num_kv_heads, int head_dim, int sliding_window, float sm_scale)
{
    const int qh = blockIdx.x, qi = blockIdx.y, lane = threadIdx.x & 31;
    if (qh >= num_q_heads || qi >= q_len) return;
    const int kvh = qh / (num_q_heads / num_kv_heads);
    const int q_pos = kv_len - q_len + qi;
    int t0 = (sliding_window > 0 && q_pos + 1 > sliding_window) ? (q_pos + 1 - sliding_window) : 0;
    const int t1 = (q_pos + 1 < kv_len) ? (q_pos + 1) : kv_len;

    const uint16_t* q_ptr = q_f16 + (static_cast<size_t>(qi) * num_q_heads + qh) * head_dim;
    float* o_ptr = out_f32 + (static_cast<size_t>(qi) * num_q_heads + qh) * head_dim;
    const int iters = (head_dim + WARP - 1) / WARP;

    float q_reg[MAX_REG_D], o_acc[MAX_REG_D];
    #pragma unroll
    for (int r = 0; r < MAX_REG_D; ++r) {
        int d = lane + r * WARP;
        q_reg[r] = (d < head_dim) ? f16_to_f32(q_ptr[d]) : 0.0f;
        o_acc[r] = 0.0f;
    }

    float m_run = -INFINITY, l_run = 0.0f;
    const int d_stride = IS_Q4 ? (head_dim >> 1) : head_dim;
    const size_t tok_stride = static_cast<size_t>(num_kv_heads) * d_stride;
    const size_t head_off = static_cast<size_t>(kvh) * d_stride;

    for (int t = t0; t < t1; ++t) {
        const size_t base = static_cast<size_t>(t) * tok_stride + head_off;
        const size_t si = static_cast<size_t>(t) * num_kv_heads + kvh;
        const float ks = f16_to_f32(k_scale_f16[si]), vs = f16_to_f32(v_scale_f16[si]);
        const float km = IS_Q4 ? f16_to_f32(k_min_f16[si]) : 0.0f;
        const float vm = IS_Q4 ? f16_to_f32(v_min_f16[si]) : 0.0f;

        float dot = 0.0f;
        for (int r = 0; r < iters; ++r) {
            int d = lane + r * WARP;
            if (d < head_dim) {
                float kv;
                if constexpr (IS_Q4) {
                    uint8_t b = reinterpret_cast<const uint8_t*>(k_quant)[base + (d >> 1)];
                    int nib = (d & 1) ? ((b >> 4) & 0x0F) : (b & 0x0F);
                    kv = ks * static_cast<float>(nib) - km;
                } else {
                    kv = static_cast<float>(reinterpret_cast<const int8_t*>(k_quant)[base + d]) * ks;
                }
                dot = fmaf(q_reg[r], kv, dot);
            }
        }
        const float score = wave_sum_all(dot) * sm_scale;
        const float m_new = fmaxf(m_run, score);
        const float alpha = (m_run == -INFINITY) ? 0.0f : expf(m_run - m_new);
        const float p = expf(score - m_new);
        l_run = l_run * alpha + p;
        m_run = m_new;

        for (int r = 0; r < iters; ++r) {
            int d = lane + r * WARP;
            if (d < head_dim) {
                float vv;
                if constexpr (IS_Q4) {
                    uint8_t b = reinterpret_cast<const uint8_t*>(v_quant)[base + (d >> 1)];
                    int nib = (d & 1) ? ((b >> 4) & 0x0F) : (b & 0x0F);
                    vv = vs * static_cast<float>(nib) - vm;
                } else {
                    vv = static_cast<float>(reinterpret_cast<const int8_t*>(v_quant)[base + d]) * vs;
                }
                o_acc[r] = fmaf(p, vv, o_acc[r] * alpha);
            }
        }
    }

    const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    for (int r = 0; r < iters; ++r) {
        int d = lane + r * WARP;
        if (d < head_dim) o_ptr[d] = o_acc[r] * inv_l;
    }
}

#if defined(__gfx1201__)
typedef _Float16 half8_t  __attribute__((ext_vector_type(8)));
typedef float    float8_t __attribute__((ext_vector_type(8)));

template <bool IS_Q4>
__global__ void kv_flash_decode_wmma_gfx12_kernel(
    const uint16_t* __restrict__ q_f16,
    const void* __restrict__ k_quant, const uint16_t* __restrict__ k_scale_f16, const uint16_t* __restrict__ k_min_f16,
    const void* __restrict__ v_quant, const uint16_t* __restrict__ v_scale_f16, const uint16_t* __restrict__ v_min_f16,
    float* __restrict__ out_f32,
    int q_len, int kv_len, int num_q_heads, int num_kv_heads, int head_dim, int sliding_window, float sm_scale)
{
    __shared__ _Float16 s_q[16][128], s_k[16][128], s_v[16][128], s_p[16][16];
    __shared__ float s_sc[16][16], s_o[16][128], s_m[16], s_l[16];

    const int qh = blockIdx.x;
    if (qh >= num_q_heads) return;
    const int lane = threadIdx.x & 31, lw = lane & 15, lg = lane >> 4;
    const int kvh = qh / (num_q_heads / num_kv_heads);

    for (int qi = 0; qi < 16; ++qi)
        for (int d = lane; d < head_dim; d += WARP) {
            s_q[qi][d] = (qi < q_len) ? f16_to_h(q_f16[(static_cast<size_t>(qi) * num_q_heads + qh) * head_dim + d])
                                      : static_cast<_Float16>(0.0f);
            s_o[qi][d] = 0.0f;
        }
    if (lane < 16) { s_m[lane] = -INFINITY; s_l[lane] = 0.0f; }
    __syncthreads();

    int t_start = 0;
    if (sliding_window > 0 && (kv_len - q_len) + 1 > sliding_window)
        t_start = (((kv_len - q_len) + 1 - sliding_window) / 16) * 16;

    const int d_stride = IS_Q4 ? (head_dim >> 1) : head_dim;
    const size_t tok_stride = static_cast<size_t>(num_kv_heads) * d_stride;
    const size_t head_off = static_cast<size_t>(kvh) * d_stride;

    for (int tb = t_start; tb < kv_len; tb += 16) {
        for (int ti = 0; ti < 16; ++ti) {
            int t = tb + ti;
            if (t < kv_len) {
                size_t base = static_cast<size_t>(t) * tok_stride + head_off;
                size_t si = static_cast<size_t>(t) * num_kv_heads + kvh;
                float ks = f16_to_f32(k_scale_f16[si]), vs = f16_to_f32(v_scale_f16[si]);
                float km = IS_Q4 ? f16_to_f32(k_min_f16[si]) : 0.0f;
                float vm = IS_Q4 ? f16_to_f32(v_min_f16[si]) : 0.0f;
                for (int d = lane; d < head_dim; d += WARP) {
                    if constexpr (IS_Q4) {
                        uint8_t kb = reinterpret_cast<const uint8_t*>(k_quant)[base + (d >> 1)];
                        uint8_t vb = reinterpret_cast<const uint8_t*>(v_quant)[base + (d >> 1)];
                        int kn = (d & 1) ? ((kb >> 4) & 0x0F) : (kb & 0x0F);
                        int vn = (d & 1) ? ((vb >> 4) & 0x0F) : (vb & 0x0F);
                        s_k[ti][d] = static_cast<_Float16>(ks * static_cast<float>(kn) - km);
                        s_v[ti][d] = static_cast<_Float16>(vs * static_cast<float>(vn) - vm);
                    } else {
                        s_k[ti][d] = static_cast<_Float16>(static_cast<float>(reinterpret_cast<const int8_t*>(k_quant)[base + d]) * ks);
                        s_v[ti][d] = static_cast<_Float16>(static_cast<float>(reinterpret_cast<const int8_t*>(v_quant)[base + d]) * vs);
                    }
                }
            } else {
                for (int d = lane; d < head_dim; d += WARP) { s_k[ti][d] = 0; s_v[ti][d] = 0; }
            }
        }
        __syncthreads();

        float8_t sf = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int dt = 0; dt < head_dim; dt += 16) {
            half8_t af, bf;
            #pragma unroll
            for (int e = 0; e < 8; ++e) { af[e] = s_q[lw][dt + lg * 8 + e]; bf[e] = s_k[lw][dt + lg * 8 + e]; }
            sf = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af, bf, sf);
        }
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            int qi = lg * 8 + e, t = tb + lw, q_pos = kv_len - q_len + qi;
            bool ok = (qi < q_len) && (t < kv_len) && (t <= q_pos) && (sliding_window <= 0 || t > q_pos - sliding_window);
            s_sc[qi][lw] = ok ? (sf[e] * sm_scale) : -INFINITY;
        }
        __syncthreads();

        if (lane < q_len) {
            float tmax = -INFINITY;
            for (int ti = 0; ti < 16; ++ti) tmax = fmaxf(tmax, s_sc[lane][ti]);
            float mold = s_m[lane], mnew = fmaxf(mold, tmax);
            float alpha = (mold == -INFINITY || mnew == -INFINITY) ? 0.0f : expf(mold - mnew);
            float tsum = 0.0f;
            for (int ti = 0; ti < 16; ++ti) {
                float p = (s_sc[lane][ti] == -INFINITY) ? 0.0f : expf(s_sc[lane][ti] - mnew);
                s_p[lane][ti] = static_cast<_Float16>(p);
                tsum += p;
            }
            s_l[lane] = s_l[lane] * alpha + tsum;
            s_m[lane] = mnew;
            s_sc[lane][0] = alpha;
        } else if (lane < 16) {
            for (int ti = 0; ti < 16; ++ti) s_p[lane][ti] = 0;
            s_sc[lane][0] = 1.0f;
        }
        __syncthreads();

        for (int dt = 0; dt < head_dim; dt += 16) {
            half8_t pf, vf;
            #pragma unroll
            for (int e = 0; e < 8; ++e) { pf[e] = s_p[lw][lg * 8 + e]; vf[e] = s_v[lg * 8 + e][dt + lw]; }
            float8_t pvf = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            pvf = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(pf, vf, pvf);
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                int qi = lg * 8 + e;
                if (qi < q_len) s_o[qi][dt + lw] = s_o[qi][dt + lw] * s_sc[qi][0] + pvf[e];
            }
        }
        __syncthreads();
    }

    for (int qi = 0; qi < q_len; ++qi) {
        float inv_l = (s_l[qi] > 0.0f) ? (1.0f / s_l[qi]) : 0.0f;
        float* op = out_f32 + (static_cast<size_t>(qi) * num_q_heads + qh) * head_dim;
        for (int d = lane; d < head_dim; d += WARP) op[d] = s_o[qi][d] * inv_l;
    }
}
#endif

} // namespace

extern "C" int rdna4_q8_kv_flash_decode_f16(
    const uint16_t* q_f16, const int8_t* k_q8, const uint16_t* k_scale_f16,
    const int8_t* v_q8, const uint16_t* v_scale_f16, float* out_f32,
    int q_len, int kv_len, int num_q_heads, int num_kv_heads, int head_dim,
    int sliding_window, float sm_scale, void* stream)
{
    if (!q_f16 || !k_q8 || !k_scale_f16 || !v_q8 || !v_scale_f16 || !out_f32 ||
        q_len <= 0 || kv_len < q_len || num_q_heads <= 0 || num_kv_heads <= 0 ||
        (num_q_heads % num_kv_heads) != 0 || head_dim <= 0 || head_dim > MAX_REG_D * WARP)
        return static_cast<int>(hipErrorInvalidValue);
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
#if defined(__gfx1201__)
    if (q_len >= 2 && q_len <= 16 && (head_dim % 16 == 0) && head_dim <= 128) {
        hipLaunchKernelGGL((kv_flash_decode_wmma_gfx12_kernel<false>), dim3(num_q_heads), dim3(WARP), 0, s,
            q_f16, k_q8, k_scale_f16, nullptr, v_q8, v_scale_f16, nullptr, out_f32,
            q_len, kv_len, num_q_heads, num_kv_heads, head_dim, sliding_window, sm_scale);
        return static_cast<int>(hipGetLastError());
    }
#endif
    hipLaunchKernelGGL((kv_flash_decode_fma_kernel<false>), dim3(num_q_heads, q_len), dim3(WARP), 0, s,
        q_f16, k_q8, k_scale_f16, nullptr, v_q8, v_scale_f16, nullptr, out_f32,
        q_len, kv_len, num_q_heads, num_kv_heads, head_dim, sliding_window, sm_scale);
    return static_cast<int>(hipGetLastError());
}

extern "C" int rdna4_q4_kv_flash_decode_f16(
    const uint16_t* q_f16, const uint8_t* k_q4, const uint16_t* k_scale_f16, const uint16_t* k_min_f16,
    const uint8_t* v_q4, const uint16_t* v_scale_f16, const uint16_t* v_min_f16, float* out_f32,
    int q_len, int kv_len, int num_q_heads, int num_kv_heads, int head_dim,
    int sliding_window, float sm_scale, void* stream)
{
    if (!q_f16 || !k_q4 || !k_scale_f16 || !k_min_f16 || !v_q4 || !v_scale_f16 || !v_min_f16 || !out_f32 ||
        q_len <= 0 || kv_len < q_len || num_q_heads <= 0 || num_kv_heads <= 0 ||
        (num_q_heads % num_kv_heads) != 0 || head_dim <= 0 || (head_dim & 1) || head_dim > MAX_REG_D * WARP)
        return static_cast<int>(hipErrorInvalidValue);
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
#if defined(__gfx1201__)
    if (q_len >= 2 && q_len <= 16 && (head_dim % 16 == 0) && head_dim <= 128) {
        hipLaunchKernelGGL((kv_flash_decode_wmma_gfx12_kernel<true>), dim3(num_q_heads), dim3(WARP), 0, s,
            q_f16, k_q4, k_scale_f16, k_min_f16, v_q4, v_scale_f16, v_min_f16, out_f32,
            q_len, kv_len, num_q_heads, num_kv_heads, head_dim, sliding_window, sm_scale);
        return static_cast<int>(hipGetLastError());
    }
#endif
    hipLaunchKernelGGL((kv_flash_decode_fma_kernel<true>), dim3(num_q_heads, q_len), dim3(WARP), 0, s,
        q_f16, k_q4, k_scale_f16, k_min_f16, v_q4, v_scale_f16, v_min_f16, out_f32,
        q_len, kv_len, num_q_heads, num_kv_heads, head_dim, sliding_window, sm_scale);
    return static_cast<int>(hipGetLastError());
}
