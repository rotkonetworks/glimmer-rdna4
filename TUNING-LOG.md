# Radiance v2.13.0 Wave 1–5 Tuning Log — `9070xt` (`gfx1201`)

- **Host:** `9070xt` (`192.168.77.36`), AMD Ryzen 9 9950X3D, 60.46 GiB RAM, AMD Radeon RX 9070 XT (`gfx1201`, 16,304 MiB VRAM, `ROCR_VISIBLE_DEVICES=0`).
- **Model:** `dannybastos/Muse-Glimmer-1.5-30B-IQ4R-S-V4-DFlash2-Radiance` (`muse15-iq4r-s-v4-i8head.rad`, `i6r` rotated KV, `max-model-len: 524288`, `max-num-seqs: 3`, 15-node DFlash-2 tree, AQL chaining, disk vision).
- **Binary:** `/home/alice/.local/bin/radiance-turbo` (`git.stilldeadco.de/radiance/radiance-ro` `v2.13.0` `fdf733d9` + Wave 1–5, AMD Clang 24.0.0).
- **Harness:** `~/rotko/glimmer-rdna4/scripts/bench.sh http://127.0.0.1:8096/v1 glimmer-1.5-30b 512` (6 consecutive warm runs, medians) + 1 cold `6640`-token prompt prefill (`cache=0`, unique nonce).

## Pre-cutover Baseline (reference)

| Engine | Context / KV | Spec Decode | Decode tok/s | Warm TTFT | Load Time |
|---|---|---|---:|---:|---:|
| `exl3-rdna4` (TabbyAPI, Python) | 131,072 / `Q4` | `disabled` | **39.1** | 0.314 / 1.151 s | 23.1 s |
| `radiance-turbo` v2.13.0 Wave 1–5 | 524,288 / `i6r` | DFlash-2 15-node tree | **358.5** | **0.129 s** | **3.5 s** |

## Controlled A/B Experiments

| Run | Single Change | CPU Gov / EPP | `prefix-cache-mib` | `MALL` | Decode Median (min–max) | Warm TTFT Median | Cold 6640 TTFT | Verdict |
|---|---|---|---:|---:|---:|---:|---:|---|
| Control 0 | Baseline live Wave 5 | `powersave` / `balance_power` | 1024 | 0 | **358.50** (357.90–360.40) | **0.129 s** | 2.211 s | baseline |
| Exp 1 | CPU governor -> `performance` | `performance` / `performance` | 1024 | 0 | 358.65 (358.30–360.30) | 0.130 s | 2.219 s | **neutral** (+0.15 tok/s, inside noise; restored `powersave`/`balance_power`) |
| Exp 2 | `prefix-cache-mib`: `1024` -> `4096` | `powersave` / `balance_power` | 4096 | 0 | 357.40 (357.20–358.70) | 0.130 s | — | **KEEP** (holds 842,800 tokens / 1.6× ctx in RAM; eliminates warning; 47 GiB RAM free, 0 swap growth) |
| Exp 3 | `RADIANCE_IQR_PREFILL_MALL`: `0` -> `1` | `powersave` / `balance_power` | 4096 | 1 | 356.75 (356.00–357.90) | 0.152 s (+17%) | 2.411 s (+9%) | **REJECT** (clear TTFT & cold prefill regression; reverted to `0`) |
| Control After | A/B/A verify (`MALL=0`) | `powersave` / `balance_power` | 4096 | 0 | **357.75** (357.30–359.00) | **0.130 s** | 2.228 s | confirmed rollback |

## Key Findings & Remaining Bottlenecks

- **Speculative decoding + AQL chaining dominate:** Cutting over from Python/EXL3 (`draft_mode: disabled`) to Radiance v2.13.0 Wave 1–5 yielded **9.2–9.7× decode** (`39.1` → `358.5` median / `379.1` client / `380.5` server on 842-token run), **4× context** (`524K`), **6.7× startup** (`3.5 s`).
- **Host RAM prefix tier:** Raising `prefix-cache-mib` from `1024` to `4096` keeps `842,800` tokens (`52,675` 16-tok blocks) cached in RAM with zero VRAM penalty (`vram_kv` stays `2.37 GiB`, `187–303 MB` free VRAM) and zero swap growth.
- **No MoE expert spill:** Radiance confirms Muse Glimmer 1.5 30B is dense (`experts 0 B`); the `1.65 GiB` noted on disk is the `#1749` vision tower (`vision-tower-placement: disk`). `token_embd.weight` (`2.50 GiB`) + DFlash selectors (`197 MiB`) live in pinned host RAM (`GTT`).
- **Unverified / parked levers:** `amd_iommu=pt` kernel cmdline (requires reboot), `kv-cache-dtype: i4r` (higher ctx / more `vram_kv`), `modgrad-device` `rdna4_hip` runtime integration.

## Active Final State

- Service: `glimmer-rdna4.service` (`active`), `quic-glimmer-server.service` (`active`), `glimmer-console.service` (`active`).
- Launcher: `/home/alice/flare-ops/bin/run-glimmer-foreground.sh` (backup: `.exl3.bak`).
- Config: `configs/glimmer-radiance-wave5.yaml` (`prefix-cache-mib: 4096`, `RADIANCE_IQR_PREFILL_MALL=0`).
- CPU profile: restored to host default (`powersave` / `balance_power`).

## Post-Reboot Hardware A/B Ladder + Penumbra Labs Recursive Delegate Patches

| Rung | Change | `power1_cap` / `vo` / `MCLK` | Decode Median (min–max) | 842-tok Peak | Warm TTFT | Cold 6640 TTFT | `GFXCLK` / Power | Verdict |
|---|---|---|---:|---:|---:|---:|---|---|
| Control 0 | Post-reboot baseline (`52d1afc`) | `346 W` / `0 mV` / `1259 MHz` | 358.45 (358.10–358.90) | 378.4 | 0.125 s | 2.225 s | 2791 MHz / 347 W | baseline |
| Rung 1 | Raise `power1_cap` to max | **`374 W`** / `0 mV` / `1259 MHz` | 361.25 (360.40–361.50) | 382.6 | 0.126 s | 2.246 s | 2861 MHz / 374 W | **KEEP** (+2.8 median) |
| Rung 2 | Undervolt `VDDGFX_OFFSET` | `374 W` / **`-50 mV`** / `1259 MHz` | 367.35 (365.60–368.40) | 386.7 | 0.124 s | 2.216 s | 3001 MHz / 374 W | **KEEP** (+8.9 median) |
| Rung 3 | Raise `MCLK` (`pp_od_clk_voltage`) | `374 W` / `-50 mV` / **`1385 MHz`** | 379.70 (379.40–379.80) | **403.0** | 0.121 s | 2.201 s | 2915 MHz / 373 W | **KEEP & PERSIST** (+21.25 median, 0 new dmesg errors) |
| Rung 4 | Penumbra `radiance.patch` (all 3 files) | `374 W` / `-50 mV` / `1385 MHz` | 376.95 (376.50–379.60) | 399.5 | 0.122 s | 2.188 s | 2908 MHz / 374 W | **REJECT `r4d_gemm_iqr.hip`** (-2.75 tok/s; occupancy stayed 4–5 after removing prefetch) |
| Rung 5 | Penumbra Isis-only (`WIN=0` + `museglimmer.cpp`) | `374 W` / `-50 mV` / `1385 MHz` | **379.85** (378.60–381.00) | 402.1 | **0.121 s** (min 0.118) | **2.189 s** | — | **KEEP** (best median, min TTFT, faster prefill, 0 new dmesg errors) |

### Persisted & Remaining State
- `/usr/local/bin/amdgpu-compute-profile.sh` updated with `power1_cap=374000000`, `vo -50`, `m 1 1385` (backup: `.pre-tune.bak`).
- `modgrad-device` `rdna4_glimmer.hip` + `rdna4_cpu.rs` + `rdna4_hip.rs` (`uint4` vectorized loads + prefetch + `rayon` CPU):
  - `atomman` (`gfx1102`, `--release bench_rdna4_bandwidth`): `q4k_gemv_m1` `225.4` → **`309.3 GB/s`** (**+37.2%**); `deltanet_step_52x128` `247.5` → **`409.1 GB/s`** (**+65.3%**); `lm_head_q8_topk` `66.0 GB/s` (`2.0345 ms`).
  - `9070xt` (`gfx1201`): `rdna4_cpu` **3/3 PASS**, `rdna4_hip` **6/6 PASS** (WMMA enabled). `bench_rdna4_bandwidth` not run on `9070xt` while live `radiance-turbo` leaves `190 MB` free VRAM.
- Optional reboot-only lever remaining: add `amd_iommu=pt` to `/proc/cmdline`.

## Rungs 6–8b Hardware Sweep (`8bf62b3`) + Wave 2 Radiance Kernel A/B (`bench-perf.sh`, zero Python)

| Rung | Change | `power1_cap` / `vo` / `MCLK` | Decode Med (min–max) | Warm TTFT | Cold Prefill (10,281 tok) | c3 Agg | Verdict |
|---|---|---|---:|---:|---:|---:|---|
| Rung 6 | Undervolt `vo -60 mV` | `374 W` / `-60 mV` / `1385 MHz` | 380.30 | — | — | — | **KEEP** (`bench.sh`, 403.3 peak) |
| Rung 7 | Undervolt `vo -70 mV` | `374 W` / `-70 mV` / `1385 MHz` | 381.20 | — | — | — | **KEEP** (`bench.sh`, 403.8 peak) |
| Rung 8a | Raise `MCLK` to `1420 MHz` | `374 W` / **`-70 mV`** / **`1420 MHz`** | **386.20** (392.0 clean restart) | **0.116–0.119 s** | **2.174 s** (6640) | — | **KEEP & PERSIST** (`bench.sh`, **413.5** @ 842-tok, **10.6×** vs 39.1) |
| Rung 8b | Raise `MCLK` to `1450 MHz` | `374 W` / `-70 mV` / `1450 MHz` | 41.0 (corrupted) | — | — | — | **REJECT & AUTO-REVERT** (VRAM corruption: `thisthisthis...`) |
| W2 Control | Clean `8bf62b3` (`bench-perf.sh`) | `374 W` / `-70 mV` / `1420 MHz` | **387.64** (386.94–391.12) | **0.1192 s** | **3,034.35 tok/s** | **350.49 tok/s** | baseline |
| W2A | `r4d_fused_quant.hip` vec8 + fused `s1s`/`ss` | `374 W` / `-70 mV` / `1420 MHz` | 356.38 (−8.1%) | 0.1188 s | 2,572.95 (−15.2%) | 162.26 (−53.7%) | **REJECT** (VGPR spill at `THR=1024`; reverted) |
| W2B-1 | `r4d_gemm_iqr.hip` `KW=4` (`mad_ab` + `sbw`) | `374 W` / `-70 mV` / `1420 MHz` | 386.90 (−0.2%) | 0.1205 s | 3,018.67 (−0.5%) | 302.67 (−13.6%) | **REJECT** (occupancy stayed 4–5; reverted) |
| W2B-2 | `r4d_gemm_iqr.hip` `RADIANCE_IQR_M16_KW8=1` | `374 W` / `-70 mV` / `1420 MHz` | 361.53 (−6.7%) | 0.1200 s | 2,994.15 (−1.3%) | 296.62 (−15.4%) | **REJECT** (`KW=8` halves wave count; reverted) |
| W2 Post-revert | Clean `8bf62b3` A/B/A confirm | `374 W` / `-70 mV` / `1420 MHz` | **386.43** (385.39–387.94) | **0.1198 s** | **2,999.47 tok/s** | **321.77 tok/s** | confirmed clean rollback |

> Note: Radiance compiles `libr4d/*.hip` into the separate shared module `radiance_home/kernels/libr4d.so` (`ninja libr4d`), not into `bin/radiance` directly.

## STATUS — Radiance `v2.13.0` Plateau on RX 9070 XT (`gfx1201`)

- **Best vs baseline:** **387.64 tok/s** median (`bench-perf.sh`, `392.0` / `413.5` peak @ 842-tok on `bench.sh`) vs **39.1 tok/s** Python/EXL3 (**9.9–10.6×** speedup), Warm TTFT **0.116–0.119 s** (vs 0.314 / 1.151 s), Startup **3.5 s** (vs 23.1 s), Context **524,288** (vs 131,072).
- **Plateau evidence:** Three consecutive Radiance kernel levers (`r4d_gemm_iqr` R1, `r4d_fused_quant` W2A, `r4d_gemm_iqr` W2B `KW=4`/`KW=8`) failed to beat `8bf62b3`. `RADIANCE_AQL_STAMP` confirmed 72.7% of GPU time sits in `iqr_m16_kernel<NT=1, GATED=false, KW=4/8>` (occupancy capped at 4–5 waves/EU) and 9.16% in `r4dchain_postnorm_add_rmsnorm_had_quant_i8g_kernel<true, 1024, 1>` (tight VGPR budget at `THR=1024`); attention is only 1.18%.
- **Remaining levers (ranked):**
  1. `amd_iommu=pt` in `/proc/cmdline` (reboot required; reduces GTT DMA translation overhead for `token_embd.weight` + DFlash selectors).
  2. Smaller-`THR` (`256`/`512`) rewrite of `postnorm_add_rmsnorm_had_quant_i8g_kernel` (avoids `THR=1024` VGPR spilling).
  3. Custom `modgrad-device` native Rust + HIP runtime (full control over Wave32 VGPRs, HIP Graphs, and fused norm/quant kernels below).

## Pure-Rust + AMD HIP `modgrad-device` Wave 2–3 Ledger (`e858d41c` → `e9aae29a`)

Pure device-resident kernel bandwidth (`--release --features rocm --lib bench_rdna4_bandwidth`, `hipEventElapsedTime`):

| Kernel | `gfx1102` (Wave 1) | `gfx1102` (Wave 2) | `gfx1102` (Wave 3) | `gfx1201` 9070 XT (Wave 3) | Parity |
|---|---:|---:|---:|---:|---|
| `q4k_gemv_m1 (1,6656,6656)` | 309.3 GB/s | 309.7 GB/s | 283.6 GB/s (0.0978 ms) | **859.1 GB/s** (0.0323 ms) | `1.431e-6` (`M=4` WMMA `2.320e-3`) |
| `deltanet_step_52x128` | 409.1 GB/s | 427.8 GB/s | **434.2 GB/s** (0.0159 ms) | **764.3 GB/s** (0.0091 ms) | `5.960e-8` / state `1.863e-8` |
| `lm_head_q8_topk (32768,4096,16)` | 66.0 GB/s (2.0345 ms) | **182.4 GB/s** (0.7361 ms, **2.76×**) | 168.3 GB/s (0.7978 ms) | **359.9 GB/s** (0.3731 ms) | exact top-5 match |
| `sandwich_rmsnorm_quant_i8 (16x6656)` | — | — | **61.3 GB/s** (0.0235 ms) | **74.7 GB/s** (0.0193 ms) | `q_diff=0`, `res_err=3.576e-7` |
| `swiglu_quant_i8 (16x17408)` | — | — | **176.5 GB/s** (0.0142 ms) | **358.9 GB/s** (0.0070 ms) | `q_diff=0`, `scale_err=0.000e0` |

- **Tests:** **8/8 CPU+ops** (`rdna4_cpu` + `rdna4_ops`), **16/16 `gfx1102` ROCm**, **16/16 `gfx1201` ROCm** (with real WMMA).
- **Rust 2024 hygiene:** Cleared all **54 `E0133` (`unsafe_op_in_unsafe_fn`) warnings**, unused `one`, and 1 nested `unsafe` warning in `crates/modgrad-device/src/kfd/llm.rs` (**0 warnings** in `modgrad-device` lib).
- **`glimmer-rdna4 bench-modgrad`** (host-to-device round-trip via `Rdna4Device::auto()` / `cpu()`, distinct from device-resident `hipEventElapsedTime`):
  - CPU (`--cpu-only --iters 5`): `q4k_gemv` `2.55 GB/s`, `deltanet_step` `0.85 GB/s`, `lm_head_q8_topk` `4.15 GB/s`, `rope_fp64` `0.36 GB/s`.
  - `gfx1102` HIP (`--features hip --iters 20`): `q4k_gemv` `9.62 GB/s`, `deltanet_step` `7.47 GB/s`, `lm_head_q8_topk` `12.17 GB/s`, `rope_fp64` `2.76 GB/s`.

## Final Qualification Gates (`scripts/qualify-context.sh`, zero Python)

Run against `http://127.0.0.1:8096/v1` (`glimmer-1.5-30b`, `8bf62b3`, `374 W / -70 mV / 1420 MHz`):

| Gate | Result | Detail |
|---|---|---|
| Gate 1 (Greedy determinism) | **PASS** | exact 32-byte match (`2,3,5,7,11,13,17,19,23,29,31,37`) |
| Gate 2 (Tool-call / JSON) | **PASS** | `get_gpu_telemetry {"gpu_id":0,"include_vram":true}` + valid `json_object` |
| Gate 3 (NIAH 16K & 64K, ~50% depth) | **PASS** | 16K (`ptok=21,756`, `7.56 s`), 64K (`ptok=86,767`, `cached=10,240`, `30.97 s`) |
| Gate 4 (c3 soak + `dmesg`) | **PASS** | `3/3` slots, `768 tok`, `3.21 s`, **0 new GPU/amdgpu errors** (baseline 3 benign boot lines) |

- **Services:** `glimmer-rdna4.service` (`active`), `quic-glimmer-server.service` (`active`), `glimmer-console.service` (`active`); **0 Python inference processes**.
- **Pinned SHAs:** `rotkonetworks/modgrad` `main` @ `e9aae29a`, `radiance` local src @ `8bf62b3` (`v2.13.0` + Wave 1–5 + Isis `WIN=0`).
