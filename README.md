# glimmer-rdna4

Fast local **Muse-Glimmer-1.5-30B** setup and native Rust + HIP (`gfx1201`) engine skeleton tuned for a single **AMD RX 9070 XT (16 GB VRAM) + 64 GB RAM + PCIe 5 NVMe** running Arch Linux and ROCm.

Combines three references:
- **Day-1 speed (`exl3-rdna4-recipes`)**: Proven **151–154 tok/s solo / 202–210 tok/s 2-slot** on RX 9070 XT with December 24, 2026 Honkware EXL3 weights + `aktor-lab` 4.0 bpw **DFlash2** drafter.
- **`angeris/glimmer-bar` design**: Tiny single-model daemon with warm KV prefix caching paired to `gamb`'s frozen system prompt prefix.
- **`bitarray/large` design**: Minimal zero-framework Rust host (`memmap2` zero-copy GGUF parser) + custom HIP kernels compiled for RDNA 4 (`gfx1201`, wave32).

## Status (honest)
- `scripts/download-models.sh`, `scripts/run-fast.sh`, `scripts/bench.sh`, and `configs/gamb-roles.toml`: ready to use on your server (all scripts syntax-checked, zero-Python).
- Thin CLI (`src/main.rs`, `src/config.rs`): holds only Muse-Glimmer-1.5-30B constants/recipes and consumes **`modgrad`** directly for the reusable engine primitives (`modgrad_device::kfd::gguf::inspect_header`, `modgrad_transformer::kv_cache::{HybridKvBudget, PrefixCache}`, and `modgrad-device/kernels/rms_norm_f16.hip` with `gfx1201` wave32 support).

## Verified RX 9070 XT (16 GB) reference numbers
From `parth-thakre/exl3-rdna4-recipes` (`docs/glimmer.md`, December 24, 2026 weights, DFlash2 + vision in RAM + 2 slots, Q4 KV):

| Preset | Context | Solo / 2-slot (tok/s) | Prefill (tok/s) | Peak free VRAM | Wiki2 mean KL / ΔPPL |
| --- | ---: | ---: | ---: | ---: | ---: |
| `3.5 bpw` default | 128k | **151.7 / 202.4** | 1,514 | 593 MiB | **0.0187 / +1.30%** |
| `3.5 bpw` full | 256k | **151.0 / 202.1** | 1,156 | 225 MiB | 0.0187 / +1.30% |
| `3.0 bpw` headroom | 192k | **153.9 / 210.5** | 1,299 | 1,128 MiB | 0.0331 / +2.35% |
| `3.0 bpw` full | 320k | **153.9 / 210.3** | 1,082 | 346 MiB | 0.0331 / +2.35% |

> **Important quirk:** Set `EXL3_INT8_SLICE_N=2048` **only** for `3.5 bpw`. Setting it on `3.0 bpw` breaks `288k` and `320k` loads.

## Exact models
- **3.5 bpw (recommended default):** `Honkware/Muse-Glimmer-1.5-30B-exl3-3.5bpw` (18.2 GB incl. drafter)
- **3.0 bpw (longer context / more headroom):** `Honkware/Muse-Glimmer-1.5-30B-exl3-3.0bpw` (16.3 GB incl. drafter)
- **DFlash2 drafter:** `aktor-lab/Muse-Glimmer-1.5-30B-assistant-EXL3-4.0bpw-mixed`

## Quick start (on `192.168.77.36` after reboot)

1. Verify GPU + ROCm:
   ```bash
   lsmod | grep amdgpu
   rocminfo | grep -E 'Name:|gfx'
   ```
2. Download exact weights into `~/.cache/exl3-rdna4/models` (zero-Python):
   ```bash
   ./scripts/download-models.sh 3.5
   ```
   *(Or `./scripts/download-models.sh 3.0` for 192k headroom / 320k full.)*
3. Launch the fast Podman/Docker container server (keeps Python/TabbyAPI isolated off the host):
   ```bash
   MODEL=glimmer35 CTX=128k ./scripts/run-fast.sh
   ```
   Endpoint: `http://127.0.0.1:8096/v1` (or pass `BIND_HOST=0.0.0.0` only on your trusted direct-Ethernet link `192.168.77.0/24`).
4. Benchmark solo + 2-slot decode throughput (zero-Python, `curl` + `jq`):
   ```bash
   ./scripts/bench.sh http://127.0.0.1:8096/v1 Muse-Glimmer-1.5-30B-EXL3-3.5bpw
   ```
5. Point `gamb` at the server using `configs/gamb-roles.toml`.

## Thin CLI backed by `modgrad`
```bash
cargo run --release -- budget --vram-gb 16 --ctx 131072 --kv-bits 4
cargo run --release -- inspect /path/to/Muse-Glimmer-1.5-30B-IQ3_M.gguf
```
Reusable GGUF inspection, hybrid KV budget, prefix caching, and RDNA 4 (`gfx1201` wave32) HIP kernels live in `../modgrad/crates/{modgrad-device,modgrad-transformer}` (`ROCM_ARCH=gfx1201` selects RDNA 4 when building `modgrad-device --features rocm`).
