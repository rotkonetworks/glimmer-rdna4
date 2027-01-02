// kernels/rdna4_lm_head.hip — Deirdre Connolly (durumcrustulum)
// 1. rdna4_lm_head_q8_topk     — Fused 8-bit lm_head (202,048 x 6656) Wave32 GEMV + warp/block Top-K
// 2. rdna4_dflash2_verify_tree — DFlash-2 15-node masked-tree (1+10+4) rejection verification on GPU
// 3. rdna4_rope_fp64           — Cody-Waite 2pi FP64 range-reduced NeoX RoPE (256K-500K context)
// HIP-Graph capture safe (zero heap allocations inside launch wrappers). Targets gfx1201 & gfx1102.

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>

namespace {

constexpr int kWave = 32;
constexpr int kThreads = 256; // 8 Wave32 warps/block
constexpr int kWarps = kThreads / kWave;
constexpr int kMaxBlocks = 256;
constexpr int kMaxTopK = 64;
constexpr int kMaxSharedX = 8192;
constexpr int kMaxTreeNodes = 16;

// Static candidate scratch (256 * 64 * 8B = 128 KB) avoids full 202k-float HBM writes & hipMalloc.
static __device__ int32_t g_cand_ids[kMaxBlocks * kMaxTopK];
static __device__ float   g_cand_vals[kMaxBlocks * kMaxTopK];

__device__ __forceinline__ float f16_to_f32(uint16_t b) { return __half2float(__ushort_as_half(b)); }
__device__ __forceinline__ float neg_inf() { return -__builtin_inff(); }

__device__ __forceinline__ bool better(float va, int32_t ia, float vb, int32_t ib) {
    if (ib < 0) return ia >= 0;
    if (ia < 0) return false;
    return (va > vb) || (va == vb && ia < ib);
}

__device__ __forceinline__ int worst_slot(const float* v, const int32_t* id, int k) {
    int w = 0;
    for (int i = 1; i < k; ++i)
        if (better(v[w], id[w], v[i], id[i])) w = i;
    return w;
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down(v, off, kWave);
    return v;
}

__global__ __launch_bounds__(kThreads)
void lm_head_stage1_kernel(
    const int8_t* __restrict__ w_q8, const uint16_t* __restrict__ w_scale_f16,
    const uint16_t* __restrict__ x_f16, int vocab_size, int hidden_dim, int top_k)
{
    __shared__ float s_x[kMaxSharedX];
    __shared__ float s_wval[kWarps][kMaxTopK];
    __shared__ int32_t s_wid[kWarps][kMaxTopK];

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const bool use_sx = (hidden_dim <= kMaxSharedX);
    if (use_sx)
        for (int c = tid; c < hidden_dim; c += kThreads) s_x[c] = f16_to_f32(x_f16[c]);
    for (int i = lane; i < top_k; i += kWave) { s_wval[wid][i] = neg_inf(); s_wid[wid][i] = -1; }
    __syncthreads();

    const bool vec16 = (((reinterpret_cast<uintptr_t>(w_q8)) & 15u) == 0u) && ((hidden_dim & 15) == 0);
    const int gwarp = blockIdx.x * kWarps + wid, twarps = gridDim.x * kWarps;
    int wp = 0; float wv = neg_inf(); int32_t wi = -1;

    for (int v = gwarp; v < vocab_size; v += twarps) {
        const int8_t* row = w_q8 + static_cast<int64_t>(v) * hidden_dim;
        float acc = 0.0f;
        if (vec16) {
            const int4* rv = reinterpret_cast<const int4*>(row);
            const int nv = hidden_dim >> 4;
            for (int vi = lane; vi < nv; vi += kWave) {
                int4 q = rv[vi];
                const int8_t* qb = reinterpret_cast<const int8_t*>(&q);
                int bc = vi << 4;
                #pragma unroll
                for (int j = 0; j < 16; ++j)
                    acc = fmaf(static_cast<float>(qb[j]), use_sx ? s_x[bc + j] : f16_to_f32(x_f16[bc + j]), acc);
            }
        } else {
            for (int c = lane; c < hidden_dim; c += kWave)
                acc = fmaf(static_cast<float>(row[c]), use_sx ? s_x[c] : f16_to_f32(x_f16[c]), acc);
        }
        float dot = warp_sum(acc);
        if (lane == 0) {
            float logit = f16_to_f32(w_scale_f16[v]) * dot;
            if (better(logit, v, wv, wi)) {
                s_wval[wid][wp] = logit; s_wid[wid][wp] = v;
                wp = worst_slot(s_wval[wid], s_wid[wid], top_k);
                wv = s_wval[wid][wp]; wi = s_wid[wid][wp];
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        float bv[kMaxTopK]; int32_t bi[kMaxTopK];
        for (int i = 0; i < top_k; ++i) { bv[i] = neg_inf(); bi[i] = -1; }
        int bp = 0; float bmin = neg_inf(); int32_t bmini = -1;
        for (int w = 0; w < kWarps; ++w)
            for (int i = 0; i < top_k; ++i) {
                int32_t cid = s_wid[w][i]; float cv = s_wval[w][i];
                if (cid >= 0 && better(cv, cid, bmin, bmini)) {
                    bv[bp] = cv; bi[bp] = cid;
                    bp = worst_slot(bv, bi, top_k); bmin = bv[bp]; bmini = bi[bp];
                }
            }
        int base = blockIdx.x * top_k;
        for (int i = 0; i < top_k; ++i) { g_cand_ids[base + i] = bi[i]; g_cand_vals[base + i] = bv[i]; }
    }
}

__global__ __launch_bounds__(kThreads)
void lm_head_stage2_kernel(int32_t* __restrict__ out_ids, float* __restrict__ out_logits, int ncand, int top_k)
{
    if (threadIdx.x != 0) return;
    float fv[kMaxTopK]; int32_t fi[kMaxTopK];
    for (int i = 0; i < top_k; ++i) { fv[i] = neg_inf(); fi[i] = -1; }
    int wp = 0; float wv = neg_inf(); int32_t wi = -1;
    for (int idx = 0; idx < ncand; ++idx) {
        int32_t cid = g_cand_ids[idx]; float cv = g_cand_vals[idx];
        if (cid >= 0 && better(cv, cid, wv, wi)) {
            fv[wp] = cv; fi[wp] = cid;
            wp = worst_slot(fv, fi, top_k); wv = fv[wp]; wi = fi[wp];
        }
    }
    for (int i = 1; i < top_k; ++i) {
        float kv = fv[i]; int32_t ki = fi[i]; int j = i - 1;
        while (j >= 0 && better(kv, ki, fv[j], fi[j])) { fv[j + 1] = fv[j]; fi[j + 1] = fi[j]; --j; }
        fv[j + 1] = kv; fi[j + 1] = ki;
    }
    for (int i = 0; i < top_k; ++i) { out_ids[i] = fi[i]; out_logits[i] = fv[i]; }
}

__global__ __launch_bounds__(kWave)
void dflash2_verify_tree_kernel(
    const int32_t* __restrict__ draft_tokens, const int32_t* __restrict__ parent_idx,
    const int32_t* __restrict__ target_argmax, const float* __restrict__ target_probs,
    const float* __restrict__ draft_probs, const float* __restrict__ rand_u,
    int32_t* __restrict__ out_accepted_tokens, int32_t* __restrict__ out_accepted_len,
    int num_nodes, int greedy)
{
    __shared__ int32_t s_par[kMaxTreeNodes], s_ok[kMaxTreeNodes], s_reach[kMaxTreeNodes], s_dep[kMaxTreeNodes];
    const int i = threadIdx.x;
    if (i < num_nodes) {
        int32_t p = parent_idx[i]; s_par[i] = p;
        if (i == 0) s_ok[0] = 1;
        else if (p < 0 || p >= num_nodes || p == i) s_ok[i] = 0;
        else if (greedy != 0) s_ok[i] = (draft_tokens[i] == target_argmax[p]) ? 1 : 0;
        else s_ok[i] = (rand_u[i] <= fminf(1.0f, target_probs[i] / fmaxf(draft_probs[i], 1e-12f))) ? 1 : 0;
    }
    __syncthreads();
    if (i < num_nodes) {
        int cur = i, dep = 0, reach = 1;
        for (int step = 0; step < num_nodes && cur != 0; ++step) {
            if (cur < 0 || cur >= num_nodes || !s_ok[cur]) { reach = 0; break; }
            int p = s_par[cur];
            if (p < 0 || p >= num_nodes || p == cur) { reach = 0; break; }
            cur = p; ++dep;
        }
        if (cur != 0) reach = 0;
        s_reach[i] = reach; s_dep[i] = reach ? dep : -1;
    }
    __syncthreads();
    if (i == 0) {
        int best = 0, bdep = 0;
        for (int n = 1; n < num_nodes; ++n)
            if (s_reach[n] && s_dep[n] > bdep) { best = n; bdep = s_dep[n]; }
        int cur = best;
        for (int k = bdep - 1; k >= 0; --k) { out_accepted_tokens[k] = draft_tokens[cur]; cur = s_par[cur]; }
        out_accepted_tokens[bdep] = target_argmax[best];
        *out_accepted_len = bdep + 1;
    }
}

__global__ __launch_bounds__(256)
void rope_fp64_kernel(
    float* __restrict__ qk, const int32_t* __restrict__ positions,
    int num_tokens, int num_heads, int head_dim, double rope_theta, double freq_scale)
{
    constexpr double TWO_PI_HI = 0x1.921fb54442d18p+2;   // 6.283185307179586
    constexpr double TWO_PI_LO = 0x1.1a62633145c07p-52;  // 2.4492935982947064e-16
    constexpr double INV_TWO_PI = 1.0 / 6.28318530717958647692;
    const int half_d = head_dim >> 1;
    const int64_t total = static_cast<int64_t>(num_tokens) * num_heads * half_d;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const double inv_hd = 1.0 / static_cast<double>(head_dim);

    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        int d = static_cast<int>(idx % half_d);
        int64_t tmp = idx / half_d;
        int h = static_cast<int>(tmp % num_heads), t = static_cast<int>(tmp / num_heads);
        int64_t base = (static_cast<int64_t>(t) * num_heads + h) * head_dim;

        double inv_freq = 1.0 / pow(rope_theta, (2.0 * static_cast<double>(d)) * inv_hd);
        double angle = (static_cast<double>(positions[t]) * freq_scale) * inv_freq;
        double k = rint(angle * INV_TWO_PI);
        double r = (angle - k * TWO_PI_HI) - k * TWO_PI_LO;
        double c = cos(r), s = sin(r);
        double x0 = static_cast<double>(qk[base + d]), x1 = static_cast<double>(qk[base + d + half_d]);
        qk[base + d] = static_cast<float>(x0 * c - x1 * s);
        qk[base + d + half_d] = static_cast<float>(x0 * s + x1 * c);
    }
}

} // namespace

extern "C" int rdna4_lm_head_q8_topk(
    const int8_t* w_q8, const uint16_t* w_scale_f16, const uint16_t* x_f16,
    int32_t* out_ids, float* out_logits, int vocab_size, int hidden_dim, int top_k, void* stream)
{
    if (!w_q8 || !w_scale_f16 || !x_f16 || !out_ids || !out_logits ||
        vocab_size <= 0 || hidden_dim <= 0 || top_k < 1 || top_k > kMaxTopK)
        return static_cast<int>(hipErrorInvalidValue);
    hipStream_t s = static_cast<hipStream_t>(stream);
    int nblk = (vocab_size + kWarps - 1) / kWarps;
    if (nblk > kMaxBlocks) nblk = kMaxBlocks;
    if (nblk < 1) nblk = 1;
    hipLaunchKernelGGL(lm_head_stage1_kernel, dim3(nblk), dim3(kThreads), 0, s,
        w_q8, w_scale_f16, x_f16, vocab_size, hidden_dim, top_k);
    hipError_t e = hipGetLastError();
    if (e != hipSuccess) return static_cast<int>(e);
    hipLaunchKernelGGL(lm_head_stage2_kernel, dim3(1), dim3(kThreads), 0, s,
        out_ids, out_logits, nblk * top_k, top_k);
    return static_cast<int>(hipGetLastError());
}

extern "C" int rdna4_dflash2_verify_tree(
    const int32_t* draft_tokens, const int32_t* parent_idx, const int32_t* target_argmax,
    const float* target_probs, const float* draft_probs, const float* rand_u,
    int32_t* out_accepted_tokens, int32_t* out_accepted_len, int num_nodes, int greedy, void* stream)
{
    if (!draft_tokens || !parent_idx || !target_argmax || !out_accepted_tokens || !out_accepted_len ||
        (greedy == 0 && (!target_probs || !draft_probs || !rand_u)) || num_nodes < 1 || num_nodes > kMaxTreeNodes)
        return static_cast<int>(hipErrorInvalidValue);
    hipLaunchKernelGGL(dflash2_verify_tree_kernel, dim3(1), dim3(kWave), 0, static_cast<hipStream_t>(stream),
        draft_tokens, parent_idx, target_argmax, target_probs, draft_probs, rand_u,
        out_accepted_tokens, out_accepted_len, num_nodes, greedy);
    return static_cast<int>(hipGetLastError());
}

extern "C" int rdna4_rope_fp64(
    float* qk, const int32_t* positions, int num_tokens, int num_heads, int head_dim,
    double rope_theta, double freq_scale, void* stream)
{
    if (!qk || !positions || num_tokens < 0 || num_heads < 0 || head_dim < 0 || (head_dim & 1))
        return static_cast<int>(hipErrorInvalidValue);
    if (num_tokens == 0 || num_heads == 0 || head_dim == 0) return static_cast<int>(hipSuccess);
    int64_t total = static_cast<int64_t>(num_tokens) * num_heads * (head_dim >> 1);
    int64_t blks = (total + 255) / 256;
    if (blks > 65535) blks = 65535;
    hipLaunchKernelGGL(rope_fp64_kernel, dim3(static_cast<unsigned>(blks)), dim3(256), 0,
        static_cast<hipStream_t>(stream), qk, positions, num_tokens, num_heads, head_dim, rope_theta, freq_scale);
    return static_cast<int>(hipGetLastError());
}
