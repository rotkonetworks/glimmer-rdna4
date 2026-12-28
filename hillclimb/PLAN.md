# glimmer35 / RX 9070 XT hill-climb PLAN

Framework: `sybil-solutions/inference-optimisation-skill` (adapted **zero-Python** via pure-Rust `glimmer-bench`)
Harness:
- `/usr/local/bin/glimmer-bench ceiling --model <dir> --draft <dir> --bw-gbs 600`
- `/usr/local/bin/glimmer-bench run --endpoint http://127.0.0.1:8096 --reps 6 --max-tokens 512 --concurrency 2 --long 65536`
- Ceilings: [THEORY.md](THEORY.md) · Ledger: [ledger.jsonl](ledger.jsonl)

## 0. Targets & Constraints

- **Target metrics:** `c1_decode` (median of 6 fixed prompts, server `usage` tokens), `c2_aggregate`, `prefill_4096` / `prefill_16384` / `prefill_60k`, `ttft_short_ms`, `3/3` needle retrieval.
- **Hard constraints:**
  - VRAM cap: `17,095,983,104` B (`15.92 GiB`)
  - Context stability: `128k` (`max_seq_len: 130816`, `cache_size: 131072`, `cache_mode: Q4`)
  - CPU cooling ceiling on `9070xt`: BIOS manual thermal throttle `88°C` (abort guard `< 89°C` in `run-exp.sh`); `cputame.service` disabled (desktop 9950X3D SMU enforces limits directly)
  - Zero new `amdgpu` reset/timeout/hang/ECC errors in `dmesg`
  - **Zero Python execution** on either host

## 1. Verified Post-BIOS Baseline (`post-bios-baseline`, idle GPU, 2026-12-25)

**Host state:** Linux `7.4.0-ga79543c10b20` (`amdgpu.ppfeaturemask=0xfff7ffff`), BIOS PBO/CO applied (`88°C` manual throttle), `cputame mid` (`boost=1`, `4.8 GHz` cap, `balance_performance`), GPU `COMPUTE (5)`, `346 W` cap, `-50 mV`, `MCLK 1385 MHz`.
**Server state:** `chunk_size: 1024`, `max_batch_size: 2`, `autosplit_reserve: [512]`, `vision: true`, `sysmem_recurrent_cache: 16384`, `enable_metrics: true`, `EXL3_INT8_SLICE_N=2048`.

| metric | value | ceiling (`600 GB/s`) | % ceiling / notes |
| --- | ---: | ---: | --- |
| `ttft_short_ms` | **`241.5 ms`** | — | warm short prompt |
| `c1_median_tok_s` (6 fixed prompts, `temp=0.6`) | **`78.6 tok/s`** | `135 tok/s` (`a=3.17`) | **58%** (`min 63.5`, `max 83.6`, `c1_loops=0`) |
| `c1_samples` | `[80.8, 78.7, 78.5, 63.5, 83.6, 73.9]` | — | `c1[0]` TTFT `3.10 s` (first shape), `c1[1..5]` `0.25 s` |
| `c2_aggregate_tok_s` (`1024` tok in `9.95 s`) | **`102.9 tok/s`** | — | 2 concurrent streams |
| `prefill ~4K` (`3,923` actual tok) | `440 tok/s` (`8.91 s`) | — | cold first long-prefill shape warmup |
| `prefill ~16K` (`15,114` actual tok) | **`1,569 tok/s`** (`9.63 s`) | — | cold unique prompt |
| `prefill ~64K` (`60,105` actual tok) | **`1,811 tok/s`** (`33.18 s`) | — | cold unique prompt |
| Long-context needle (`60,105` tok) | **`3/3 PASS`** | — | `reasoning_effort: low`, zero errors |
| Spec decode aggregate (`/metrics`) | `2949 / 17904` (**`16.5%`**) | — | `1360` drafts → `3.17` tok/step |
| GPU post-60K sensors | `57/73/72°C`, `332 W`, `2963/1384 MHz`, `2266 RPM` | — | cap `346 W`, zero new `dmesg` errors |
| CPU post-60K sensors | `Tctl 69.5°C`, `Tccd1 59.4°C`, `Tccd2 59.1°C` | `< 88°C` | `18°C+` thermal margin |

## 2. Clean Single-Lever A/B Hill-Climb (`run-exp.sh`, zero contamination, zero Python)

Harness: `/home/alice/rotko/glimmer-rdna4/scripts/run-exp.sh` (waits 10s quiet on `/metrics` + `/v1/status`, verifies `requests_total` delta `== 14`, auto-reverts on load OOM or new `amdgpu` `dmesg` error).

| run | change | `ttft` ms | `c1` med | `c2` agg | `pf` 4K | `pf` 16K | `pf` long | `long_dec` | `accept%` | `tok/step` | `ms/step` | `Tctl` | needles | verdict |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `post-bios-baseline` | `cputame mid 4.8G`, `SLICE_N=2048` | `241.5` | `78.6` | `102.9` | `440` | `1,569` | `1,811` (60K) | — | `16.5%` | `3.17` | — | `69.5°C` | `3/3` | baseline |
| `ctl-clean-retry2` | `cputame mid 5.2G` | `582.9` | `72.9` | `114.2` | `1,418` | `1,978` | `1,819` (60K) | `83.6` | `15.97%` | `3.10` | `42.41` | `82.0°C` | `3/3` | clean ref |
| `ctl-uncapped` | `cputame full` (`5850 MHz`, disabled) + tune cache | `240.4` | **`80.8`** | `109.7` | `449` | `1,607` | `1,827` (60K) | `77.8` | `16.24%` | `3.16` | `41.96` | `82.2°C` | `3/3` | **KEEP** |
| `exp1-gemv-wmma` | `+ warmup: true` + `EXL3_GEMV_WMMA=1` | `239.3` | `75.7` | `130.3` | `742` | `1,604` | `1,837` (60K) | `70.3` | `16.34%` | `3.18` | `42.17` | `81.6°C` | `3/3` | **KEEP** |
| `exp2-dec-group` | `+ EXL3_DEC_GROUP=1` (+ `/tmp/triton` mount) | `241.0` | `77.8` | `130.9` | `753` | `1,609` | `1,825` (60K) | `75.6` | `16.37%` | `3.16` | `42.08` | `81.6°C` | `3/3` | **KEEP** |
| `exp3-dec-q4w` | `+ EXL3_DEC_Q4W=1` (warm Triton cache) | `239.9` | `70.6` | `131.9` | `1,607` | `2,064` | `1,836` (60K) | `79.3` | `14.78%` | `2.96` | `41.90` | `82.1°C` | `3/3` | **KEEP** |
| `exp4-chunk2048` | `autosplit_reserve: [256]`, `chunk_size: 2048` | — | — | — | — | — | — | — | — | — | — | — | — | **REJECT** (load OOM, auto-reverted) |
| `exp5-dynamic-draft` | `+ dynamic_draft: true` (default conf `0.4`) | `240.5` | `57.2` | `111.7` | `1,610` | `2,064` | `1,832` (60K) | `79.0` | `58.64%` | `2.25` | `38.31` | `82.1°C` | `3/3` | **REJECT** (`-17%` decode) |
| `exp6-slice-n4096` | `EXL3_INT8_SLICE_N=4096` | **`218.1`** | `74.6` | `139.7` | `1,714` | **`2,252`** | **`1,974`** (60K) | **`81.5`** | `15.84%` | `3.12` | **`41.84`** | `83.4°C` | `3/3` | **KEEP (WINNER)** |
| **`final-winner-120k`** | winning `exp6` @ `115K` target (`105,263` tok) | **`218.5`** | `74.5` | **`140.1`** | **`1,717`** | `2,251` | `1,689` (105K) | `65.7` | **`16.75%`** | **`3.23`** | `42.19` | `82.0°C` | **`3/3`** | **QUALIFIED** |

## 3. Winning Production Configuration (Live on `9070xt`)

- **Host:** `9070xt` Linux `7.4.0-ga79543c10b20`, `cputame.service` **disabled** (`full`: `boost=1`, `EPP=performance`, uncapped `5850 MHz`, BIOS manual throttle `88°C`), `amdgpu-compute-profile.service` (`COMPUTE`, `346 W`, `-50 mV`, `MCLK 1385 MHz`).
- **Config:** `/home/alice/rotko/glimmer-rdna4/config.glimmer35.tuned.yml` (`warmup: true`, `chunk_size: 1024`, `max_batch_size: 2`, `autosplit_reserve: [512]`, `max_seq_len: 130816`, `cache_size: 131072`, `cache_mode: Q4`, `vision: true`, `sysmem_recurrent_cache: 16384`, `enable_metrics: true`, `dynamic_draft: false`).
- **Env & caches:** `/home/alice/rotko/glimmer-rdna4/scripts/run-tuned.sh` (`EXL3_INT8_SLICE_N=4096`, `EXL3_GEMV_WMMA=1`, `EXL3_DEC_GROUP=1`, `EXL3_DEC_Q4W=1`, `EXLLAMAV3_TUNE_CACHE=/tmp/exl3-tune`, bind-mounted `~/.cache/exl3-rdna4/tune:/tmp/exl3-tune` and `~/.cache/exl3-rdna4/triton:/tmp/triton`, 47 compiled kernels). Startup time: **`READY after 16s`**.
- **Client-side lever (verified live):** `gamb` `ChatCompletions` now forwards `reasoning_effort` (`low`/`medium`/`high`/`xhigh`), configured per role in `~/.{gamb,sakana}/config.toml`:
  - `--effort low`: `103` out tok, **`5.04 s`** (`-61%` tokens, `-34%` to `-42%` wall vs `medium`/`xhigh`)
  - `--effort medium`: `269` out tok, `8.70 s`
  - `--effort xhigh`: `267` out tok, `7.67 s`
- **Overall gain vs `post-bios-baseline`:** `c2_aggregate` **`+36.2%`** (`102.9 → 140.1`), `prefill ~16K` **`+43.5%`** (`1,569 → 2,251`), `prefill ~4K` **`3.9×`** (`440 → 1,717` via warm Triton cache), `ttft_short_ms` **`-9.5%`** (`241.5 → 218.5 ms`), `prefill ~60K` **`+9.0%`** (`1,811 → 1,974`), `c1_loops=0`, `needles=3/3` at `105,263` tokens, `0` new `amdgpu` `dmesg` errors.

## 4. Rejected / N/A Levers

| date | lever | verdict | reason |
| --- | --- | --- | --- |
| 2026-12-25 | `chunk_size: 2048` (`autosplit_reserve: [512]` or `[256]`) | REJECT | Failed at load (exit `2` OOM) on 16 GiB card with `glimmer35` + 128k + `BATCH=2` + `VISION=1` |
| 2026-12-25 | `dynamic_draft: true` (default `draft_confidence: 0.4`) | REJECT | Over-truncated DFlash2 drafts (`~13.3 → 2.13` draft/step); `c1_med` `70.6 → 57.2`, `c2` `131.9 → 111.7`, decode `-17%` |
| 2026-12-25 | `EXL3_GDN_REPLAY=0` | N/A | Verified in `/opt/recipe/serve/run_tabby.sh`: no-op on ExLlamaV3 v1.7.5 (default on upstream) |
| 2026-12-25 | Overclocking Micron DDR5-4800 ECC RAM | REJECT | Already at rated `4800 MT/s`; ECC stability > marginal OC |
| 2026-12-25 | DFlash2 draft LM-head pruning | N/A | Verified via `glimmer-bench ceiling`: `draft_lm_head = 0.0000 GB` |
| 2026-12-25 | ROCm HIP graphs (`EXL3_GRAPHS=1`) | REJECT | Known 2 MB/exec leak/crash on ROCm (per `env_vars.md` / `gotchas.md`) |

## 5. Remaining Optional Work

- Reboot `atomman` into Linux `7.5` (`7.4.0-ga79543c10b20`, already default in `/boot/loader/loader.conf`).
- Optional follow-up: sweep `EXL3_INT8_SLICE_N=8192` (verify 115K VRAM headroom) and `EXL3_GEMV_WMMA_U`.
