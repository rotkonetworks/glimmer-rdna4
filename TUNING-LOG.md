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
