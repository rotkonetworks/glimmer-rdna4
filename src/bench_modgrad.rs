//! Pure-Rust `modgrad-device` RDNA4/CPU kernel benchmark CLI
//! (`glimmer-rdna4 bench-modgrad [--iters 20] [--cpu-only]`).

use crate::bench_kernels::f32_to_f16;
use modgrad_device::backend::rdna4_ops::Rdna4Device;
use std::time::Instant;

struct Xorshift64 {
    state: u64,
}

impl Xorshift64 {
    fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 {
                0x9E37_79B9_7F4A_7C15
            } else {
                seed
            },
        }
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }

    fn next_u8(&mut self) -> u8 {
        (self.next_u64() & 0xFF) as u8
    }

    fn next_i8(&mut self) -> i8 {
        ((self.next_u64() % 127) as i32 - 63) as i8
    }

    fn next_f32(&mut self, lo: f32, hi: f32) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
        lo + u * (hi - lo)
    }
}

struct BenchRow {
    name: &'static str,
    avg_ms: f64,
    gbps: f64,
}

fn time_kernel<F: FnMut()>(iters: usize, bytes: f64, mut f: F) -> (f64, f64) {
    // One untimed warmup iteration.
    f();
    let t0 = Instant::now();
    for _ in 0..iters {
        f();
    }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
    let avg_ms = elapsed_ms / (iters as f64);
    let gbps = if avg_ms > 0.0 {
        bytes / (avg_ms * 1e6)
    } else {
        0.0
    };
    (avg_ms, gbps)
}

fn bench_q4k_gemv(dev: &Rdna4Device, iters: usize, m: usize, n: usize, k: usize) -> BenchRow {
    let mut rng = Xorshift64::new(0x1001);
    let nblk = (k + 31) / 32;
    let w_qs: Vec<u8> = (0..n * (k / 2)).map(|_| rng.next_u8()).collect();
    let w_scales: Vec<u16> = (0..n * nblk)
        .map(|_| f32_to_f16(rng.next_f32(0.01, 0.1)))
        .collect();
    let w_mins: Vec<u16> = (0..n * nblk)
        .map(|_| f32_to_f16(rng.next_f32(0.0, 0.2)))
        .collect();
    let x: Vec<u16> = (0..m * k)
        .map(|_| f32_to_f16(rng.next_f32(-1.0, 1.0)))
        .collect();
    let mut y = vec![0.0_f32; m * n];
    let bytes =
        (w_qs.len() + (w_scales.len() + w_mins.len() + x.len()) * 2 + y.len() * 4) as f64;
    let (avg_ms, gbps) = time_kernel(iters, bytes, || {
        dev.q4k_gemv_f16(&w_qs, &w_scales, &w_mins, &x, &mut y, m, n, k)
            .expect("q4k_gemv_f16 failed");
    });
    assert!(y.iter().all(|v| v.is_finite()), "q4k_gemv_f16 non-finite output");
    BenchRow {
        name: "q4k_gemv_f16 (1,6656,6656)",
        avg_ms,
        gbps,
    }
}

fn bench_deltanet_step(dev: &Rdna4Device, iters: usize, num_heads: usize, head_dim: usize) -> BenchRow {
    let mut rng = Xorshift64::new(0x2002);
    let mut state: Vec<f32> = (0..num_heads * head_dim * head_dim)
        .map(|_| rng.next_f32(-0.05, 0.05))
        .collect();
    let q: Vec<f32> = (0..num_heads * head_dim)
        .map(|_| rng.next_f32(-0.25, 0.25))
        .collect();
    let k: Vec<f32> = (0..num_heads * head_dim)
        .map(|_| rng.next_f32(-0.25, 0.25))
        .collect();
    let v: Vec<f32> = (0..num_heads * head_dim)
        .map(|_| rng.next_f32(-0.25, 0.25))
        .collect();
    let gate: Vec<f32> = (0..num_heads).map(|_| rng.next_f32(0.8, 0.99)).collect();
    let beta: Vec<f32> = (0..num_heads).map(|_| rng.next_f32(0.05, 0.25)).collect();
    let mut out = vec![0.0_f32; num_heads * head_dim];
    let bytes = ((2 * state.len()
        + q.len()
        + k.len()
        + v.len()
        + out.len()
        + gate.len()
        + beta.len())
        * 4) as f64;
    let (avg_ms, gbps) = time_kernel(iters, bytes, || {
        dev.deltanet_step_f32(
            &mut state,
            &q,
            &k,
            &v,
            &gate,
            &beta,
            &mut out,
            num_heads,
            head_dim,
        )
        .expect("deltanet_step_f32 failed");
    });
    assert!(out.iter().all(|x| x.is_finite()), "deltanet_step_f32 non-finite output");
    BenchRow {
        name: "deltanet_step_f32 (52,128)",
        avg_ms,
        gbps,
    }
}

fn bench_lm_head_q8_topk(
    dev: &Rdna4Device,
    iters: usize,
    vocab: usize,
    hidden: usize,
    top_k: usize,
) -> BenchRow {
    let mut rng = Xorshift64::new(0x3003);
    let w_q8: Vec<i8> = (0..vocab * hidden).map(|_| rng.next_i8()).collect();
    let w_scale: Vec<u16> = (0..vocab)
        .map(|_| f32_to_f16(rng.next_f32(0.005, 0.05)))
        .collect();
    let x_f16: Vec<u16> = (0..hidden)
        .map(|_| f32_to_f16(rng.next_f32(-0.5, 0.5)))
        .collect();
    let mut out_ids = vec![0_i32; top_k];
    let mut out_logits = vec![0.0_f32; top_k];
    let bytes = (w_q8.len() + (w_scale.len() + x_f16.len()) * 2 + top_k * 8) as f64;
    let (avg_ms, gbps) = time_kernel(iters, bytes, || {
        dev.lm_head_q8_topk(
            &w_q8,
            &w_scale,
            &x_f16,
            &mut out_ids,
            &mut out_logits,
            vocab,
            hidden,
            top_k,
        )
        .expect("lm_head_q8_topk failed");
    });
    assert!(out_logits.iter().all(|v| v.is_finite()), "lm_head_q8_topk non-finite output");
    BenchRow {
        name: "lm_head_q8_topk (32768,4096,16)",
        avg_ms,
        gbps,
    }
}

fn bench_rope_fp64(
    dev: &Rdna4Device,
    iters: usize,
    num_tokens: usize,
    num_heads: usize,
    head_dim: usize,
    base_pos: i32,
) -> BenchRow {
    let mut rng = Xorshift64::new(0x4004);
    let mut qk: Vec<f32> = (0..num_tokens * num_heads * head_dim)
        .map(|_| rng.next_f32(-1.0, 1.0))
        .collect();
    let positions: Vec<i32> = (0..num_tokens).map(|t| base_pos + t as i32).collect();
    let bytes = ((2 * qk.len() + positions.len()) * 4) as f64;
    let (avg_ms, gbps) = time_kernel(iters, bytes, || {
        dev.rope_fp64(
            &mut qk,
            &positions,
            num_tokens,
            num_heads,
            head_dim,
            500_000.0,
            1.0,
        )
        .expect("rope_fp64 failed");
    });
    assert!(qk.iter().all(|v| v.is_finite()), "rope_fp64 non-finite output");
    BenchRow {
        name: "rope_fp64 (16,32,128,pos=500000)",
        avg_ms,
        gbps,
    }
}

pub fn run_bench_modgrad(args: &[String]) {
    let mut iters: usize = 20;
    let mut cpu_only = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--iters" if i + 1 < args.len() => {
                iters = args[i + 1].parse().expect("invalid --iters");
                assert!(iters >= 1, "--iters must be >= 1");
                i += 2;
            }
            "--cpu-only" => {
                cpu_only = true;
                i += 1;
            }
            other => panic!("unknown flag: {other}"),
        }
    }

    let dev = if cpu_only {
        Rdna4Device::cpu()
    } else {
        Rdna4Device::auto()
    };
    let backend = dev.backend_name();

    println!("modgrad-device RDNA4 benchmark (backend={backend}, iters={iters})");
    println!(
        "{:<34} {:<10} {:>6} {:>12} {:>12}",
        "kernel", "backend", "iters", "ms", "GB/s"
    );

    let rows = [
        bench_q4k_gemv(&dev, iters, 1, 6656, 6656),
        bench_deltanet_step(&dev, iters, 52, 128),
        bench_lm_head_q8_topk(&dev, iters, 32_768, 4096, 16),
        bench_rope_fp64(&dev, iters, 16, 32, 128, 500_000),
    ];

    for r in &rows {
        println!(
            "{:<34} {:<10} {:>6} {:>12.4} {:>12.2}",
            r.name, backend, iters, r.avg_ms, r.gbps
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bench_modgrad_cpu_smoke() {
        let dev = Rdna4Device::cpu();
        assert_eq!(dev.backend_name(), "cpu");
        let r1 = bench_q4k_gemv(&dev, 1, 1, 64, 64);
        let r2 = bench_deltanet_step(&dev, 1, 2, 32);
        let r3 = bench_lm_head_q8_topk(&dev, 1, 64, 32, 4);
        let r4 = bench_rope_fp64(&dev, 1, 2, 4, 32, 500_000);
        for r in [r1, r2, r3, r4] {
            assert!(r.avg_ms >= 0.0 && r.avg_ms.is_finite(), "{} bad ms={}", r.name, r.avg_ms);
            assert!(r.gbps >= 0.0 && r.gbps.is_finite(), "{} bad gbps={}", r.name, r.gbps);
        }
    }
}
