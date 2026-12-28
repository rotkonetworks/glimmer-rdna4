# Theoretical Ceilings — `Muse-Glimmer-1.5-30B-EXL3-3.5bpw` + DFlash2 on RX 9070 XT

Measured with pure-Rust `glimmer-bench ceiling` (safetensors headers only, zero Python).

## Checkpoint Breakdown

| component | bytes | GB (`1e9`) | notes |
| --- | ---: | ---: | --- |
| `dense` (attn/linattn/shared/norms) | `11,025,013,376` | `11.0250` | read every target verify step |
| `experts` (routed MoE) | `0` | `0.0000` | dense hybrid (not MoE) |
| `lm_head` | `1,345,675,012` | `1.3457` | read every target verify step (8-bit, 202k vocab) |
| `embed_tokens` | `2,689,662,976` | `2.6897` | lookup table (not scanned per token) |
| `vision` | `1,450,427,580` | `1.4504` | offloaded to host RAM (`vision_offload: true`) |
| **main total** | **`16,510,778,944`** | **`16.5108`** | |
| `draft_layers` | `1,707,451,024` | `1.7075` | DFlash2 4.0bpw-mixed parallel block drafter |
| `draft_lm_head` | `0` | `0.0000` | no separate draft head (pruning lever N/A) |
| **draft total** | **`1,707,451,024`** | **`1.7075`** | |

## Architecture (`config.json`)

- `layers=52` (`kv_layers=13` full-attention, 39 linear/recurrent)
- `hidden=6656`, `heads=32`, `kv_heads=2`, `head_dim=128`, `vocab=202048`
- Estimated Q4 KV cache: `3,660.8 B/tok` → **`0.48 GB` @ 128K** (why decode stays nearly flat from 4K to 128K)

## RX 9070 XT Bandwidth & `c1` Decode Ceilings

- Theoretical pin peak at `MCLK 1385 MHz` (256-bit GDDR6): `709 GB/s`
- Practical reference (85% of pin peak): `600 GB/s`
- Bytes per step @ 4K: **`12.39 GB`** (no spec) / **`14.09 GB`** (DFlash2 verify + 1 draft block pass)

| mode | B/step @4K | `600 GB/s` @4K | `709 GB/s` @4K | `600 GB/s` @32K | `600 GB/s` @128K |
| --- | ---: | ---: | ---: | ---: | ---: |
| No spec (`a=1.00`) | `12.39 GB` | `48` | `57` | `48` | `47` |
| Observed panel avg (`16.5%` accept, `a=3.17`) | `14.09 GB` | **`135`** | `159` | `134` | `131` |
| DFlash2 30% (`a=5.50`) | `14.09 GB` | `234` | `277` | `232` | `227` |
| DFlash2 50% (`a=8.50`) | `14.09 GB` | `362` | `428` | `359` | `350` |
| DFlash2 75% (`a=12.25`) | `14.09 GB` | `522` | `616` | `518` | `505` |
| DFlash2 95% (`a=15.25`) | `14.09 GB` | `649` | `767` | `644` | `629` |

## What the Roofline Tells Us

1. **Draft LM-head pruning does not apply:** `draft_lm_head` is `0.0000 GB`.
2. **Decode is dominated by DFlash2 acceptance, not KV or CPU:**
   - Clean mixed-prompt panel (`temp=0.6`, cold) averaged `16.5%` acceptance (`2949 / 17904`, `1360` drafts → `3.17` tok/step), giving **`78.6 tok/s` median (`58%` of `600 GB/s` ceiling)**.
   - Real coding/agent turns at 90k+ ctx with `40–97%` acceptance hit `140.6–313.0 tok/s`.
   - `DRAFT=none` (`43.6 tok/s` recipe baseline) is already **`91%` of the `48 tok/s` no-spec ceiling** — confirming the ExLlamaV3 quantized GEMV kernels are well tuned.
3. **128K context barely costs decode speed:** only `13/52` layers store KV (`0.48 GB` @ 128K).
