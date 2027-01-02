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
