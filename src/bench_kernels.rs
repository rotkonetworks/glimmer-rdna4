//! CPU `f64` reference math, CPU==GPU parity checks, and RX 9070 XT kernel
//! microbenchmarks (`glimmer-rdna4 bench-kernels [--arch gfx1201] [--iters 200]`).
#![allow(dead_code)]

use crate::hip_runtime;

pub const RX9070XT_BW_CEILING_GBS: f64 = 600.0;
const TWO_PI_HI: f64 = 6.283_185_307_179_586;
const TWO_PI_LO: f64 = 2.449_293_598_294_706_4e-16;
const INV_TWO_PI: f64 = 1.0 / 6.283_185_307_179_586_476_92;

pub fn f16_to_f64(bits: u16) -> f64 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1F) as i32;
    let mant = (bits & 0x03FF) as u32;
    let mag = if exp == 0 {
        (mant as f64) * 2.0f64.powi(-24)
    } else if exp == 31 {
        if mant == 0 { f64::INFINITY } else { return f64::NAN; }
    } else {
        (1.0 + (mant as f64) / 1024.0) * 2.0f64.powi(exp - 15)
    };
    if sign == 1 { -mag } else { mag }
}

pub fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;
    if exp == 0xFF { return if frac == 0 { sign | 0x7C00 } else { sign | 0x7E00 | ((frac >> 13) as u16).max(1) }; }
    let unbiased = exp - 127;
    if unbiased > 15 { return sign | 0x7C00; }
    if unbiased < -24 { return sign; }
    if unbiased < -14 {
        let mant = frac | 0x0080_0000;
        let shift = (-14 - unbiased) as u32 + 13;
        return sign | (((mant + (1u32 << (shift - 1)) + ((mant >> shift) & 1) - 1) >> shift) as u16);
    }
    let mut rounded = frac + 0x0000_1000 - 1 + ((frac >> 13) & 1);
    let mut out_exp = (unbiased + 15) as u32;
    if (rounded & 0x0080_0000) != 0 {
        rounded = 0;
        out_exp += 1;
        if out_exp >= 31 { return sign | 0x7C00; }
    }
    sign | ((out_exp as u16) << 10) | ((rounded >> 13) as u16)
}

struct Rng64(u64);
impl Rng64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn next_f32(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)) * (hi - lo)
    }
}

pub fn ref_q4k_gemv_f64(w_qs: &[u8], w_scales: &[u16], w_mins: &[u16], x: &[u16], m: usize, n: usize, k: usize) -> Vec<f64> {
    let (kh, kb) = (k / 2, (k + 31) / 32);
    let mut y = vec![0.0f64; m * n];
    for mi in 0..m {
        for ni in 0..n {
            let mut acc = 0.0f64;
            for ki in 0..k {
                let b = w_qs[ni * kh + ki / 2];
                let q = if (ki & 1) == 0 { b & 0x0F } else { (b >> 4) & 0x0F };
                let blk = ki / 32;
                let w = f16_to_f64(w_scales[ni * kb + blk]) * (q as f64) - f16_to_f64(w_mins[ni * kb + blk]);
                acc += w * f16_to_f64(x[mi * k + ki]);
            }
            y[mi * n + ni] = acc;
        }
    }
    y
}

pub fn ref_iq4_gemv_f64(w_qs: &[u8], w_scales: &[u16], lut: &[f32; 16], x: &[u16], m: usize, n: usize, k: usize) -> Vec<f64> {
    let (kh, kb) = (k / 2, (k + 31) / 32);
    let mut y = vec![0.0f64; m * n];
    for mi in 0..m {
        for ni in 0..n {
            let mut acc = 0.0f64;
            for ki in 0..k {
                let b = w_qs[ni * kh + ki / 2];
                let q = if (ki & 1) == 0 { (b & 0x0F) as usize } else { ((b >> 4) & 0x0F) as usize };
                let w = f16_to_f64(w_scales[ni * kb + ki / 32]) * (lut[q] as f64);
                acc += w * f16_to_f64(x[mi * k + ki]);
            }
            y[mi * n + ni] = acc;
        }
    }
    y
}

#[allow(clippy::too_many_arguments)]
pub fn ref_q8_kv_flash_decode_f64(
    q: &[u16], k_q8: &[i8], k_sc: &[u16], v_q8: &[i8], v_sc: &[u16],
    q_len: usize, kv_len: usize, n_qh: usize, n_kvh: usize, hd: usize, win: usize, sm: f64,
) -> Vec<f64> {
    let gqa = n_qh / n_kvh;
    let mut out = vec![0.0f64; q_len * n_qh * hd];
    for qi in 0..q_len {
        let q_pos = kv_len - q_len + qi;
        let t0 = if win > 0 && q_pos + 1 > win { q_pos + 1 - win } else { 0 };
        let t1 = (q_pos + 1).min(kv_len);
        for qh in 0..n_qh {
            let kvh = qh / gqa;
            let qb = (qi * n_qh + qh) * hd;
            let mut scores = Vec::with_capacity(t1 - t0);
            let mut mx = f64::NEG_INFINITY;
            for t in t0..t1 {
                let kb = (t * n_kvh + kvh) * hd;
                let ks = f16_to_f64(k_sc[t * n_kvh + kvh]);
                let dot: f64 = (0..hd).map(|d| f16_to_f64(q[qb + d]) * (k_q8[kb + d] as f64) * ks).sum();
                let s = dot * sm;
                mx = mx.max(s);
                scores.push(s);
            }
            let probs: Vec<f64> = scores.into_iter().map(|s| (s - mx).exp()).collect();
            let denom: f64 = probs.iter().sum();
            for (idx, t) in (t0..t1).enumerate() {
                let w = probs[idx] / denom;
                let vb = (t * n_kvh + kvh) * hd;
                let vs = f16_to_f64(v_sc[t * n_kvh + kvh]);
                for d in 0..hd { out[qb + d] += w * (v_q8[vb + d] as f64) * vs; }
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub fn ref_q4_kv_flash_decode_f64(
    q: &[u16], k_q4: &[u8], k_sc: &[u16], k_mn: &[u16], v_q4: &[u8], v_sc: &[u16], v_mn: &[u16],
    q_len: usize, kv_len: usize, n_qh: usize, n_kvh: usize, hd: usize, win: usize, sm: f64,
) -> Vec<f64> {
    let (gqa, half_d) = (n_qh / n_kvh, hd / 2);
    let mut out = vec![0.0f64; q_len * n_qh * hd];
    for qi in 0..q_len {
        let q_pos = kv_len - q_len + qi;
        let t0 = if win > 0 && q_pos + 1 > win { q_pos + 1 - win } else { 0 };
        let t1 = (q_pos + 1).min(kv_len);
        for qh in 0..n_qh {
            let kvh = qh / gqa;
            let qb = (qi * n_qh + qh) * hd;
            let mut scores = Vec::with_capacity(t1 - t0);
            let mut mx = f64::NEG_INFINITY;
            for t in t0..t1 {
                let kb = (t * n_kvh + kvh) * half_d;
                let si = t * n_kvh + kvh;
                let (ks, km) = (f16_to_f64(k_sc[si]), f16_to_f64(k_mn[si]));
                let dot: f64 = (0..hd).map(|d| {
                    let b = k_q4[kb + d / 2];
                    let nib = if (d & 1) == 0 { b & 0x0F } else { (b >> 4) & 0x0F };
                    f16_to_f64(q[qb + d]) * (ks * (nib as f64) - km)
                }).sum();
                let s = dot * sm;
                mx = mx.max(s);
                scores.push(s);
            }
            let probs: Vec<f64> = scores.into_iter().map(|s| (s - mx).exp()).collect();
            let denom: f64 = probs.iter().sum();
            for (idx, t) in (t0..t1).enumerate() {
                let w = probs[idx] / denom;
                let vb = (t * n_kvh + kvh) * half_d;
                let si = t * n_kvh + kvh;
                let (vs, vm) = (f16_to_f64(v_sc[si]), f16_to_f64(v_mn[si]));
                for d in 0..hd {
                    let b = v_q4[vb + d / 2];
                    let nib = if (d & 1) == 0 { b & 0x0F } else { (b >> 4) & 0x0F };
                    out[qb + d] += w * (vs * (nib as f64) - vm);
                }
            }
        }
    }
    out
}

pub fn ref_deltanet_step_f64(
    state: &mut [f64], q: &[f32], k: &[f32], v: &[f32], gate: &[f32], beta: &[f32], heads: usize, dim: usize,
) -> Vec<f64> {
    let mut out = vec![0.0f64; heads * dim];
    for h in 0..heads {
        let (g, b, sb, vb) = (gate[h] as f64, beta[h] as f64, h * dim * dim, h * dim);
        for i in 0..dim {
            let row = sb + i * dim;
            let mut vp = 0.0f64;
            for j in 0..dim { state[row + j] *= g; vp += state[row + j] * (k[vb + j] as f64); }
            let delta = b * ((v[vb + i] as f64) - vp);
            let mut acc = 0.0f64;
            for j in 0..dim { state[row + j] += delta * (k[vb + j] as f64); acc += state[row + j] * (q[vb + j] as f64); }
            out[vb + i] = acc;
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub fn ref_deltanet_chunk_f64(
    state: &mut [f64], q: &[f32], k: &[f32], v: &[f32], gate: &[f32], beta: &[f32],
    chunk: usize, heads: usize, dim: usize,
) -> Vec<f64> {
    let stride = heads * dim;
    let mut out = vec![0.0f64; chunk * stride];
    for t in 0..chunk {
        let o = ref_deltanet_step_f64(
            state, &q[t * stride..(t + 1) * stride], &k[t * stride..(t + 1) * stride],
            &v[t * stride..(t + 1) * stride], &gate[t * heads..(t + 1) * heads],
            &beta[t * heads..(t + 1) * heads], heads, dim,
        );
        out[t * stride..(t + 1) * stride].copy_from_slice(&o);
    }
    out
}

pub fn ref_lm_head_q8_topk_f64(w_q8: &[i8], w_sc: &[u16], x: &[u16], vocab: usize, hidden: usize, top_k: usize) -> (Vec<i32>, Vec<f64>) {
    let xf: Vec<f64> = x.iter().map(|&b| f16_to_f64(b)).collect();
    let mut scored: Vec<(i32, f64)> = (0..vocab).map(|v| {
        let dot: f64 = w_q8[v * hidden..(v + 1) * hidden].iter().zip(&xf).map(|(&w, &xv)| (w as f64) * xv).sum();
        (v as i32, f16_to_f64(w_sc[v]) * dot)
    }).collect();
    scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal).then_with(|| a.0.cmp(&b.0)));
    scored.truncate(top_k);
    (scored.iter().map(|x| x.0).collect(), scored.iter().map(|x| x.1).collect())
}

pub fn ref_dflash2_verify_tree(
    draft: &[i32], parent: &[i32], target_arg: &[i32], t_prob: &[f32], d_prob: &[f32], rand_u: &[f32], greedy: bool,
) -> Vec<i32> {
    let n = draft.len();
    let mut ok = vec![false; n];
    ok[0] = true;
    for i in 1..n {
        let p = parent[i];
        if p < 0 || (p as usize) >= n || (p as usize) == i { continue; }
        ok[i] = if greedy {
            draft[i] == target_arg[p as usize]
        } else {
            rand_u[i] <= (t_prob[i] / d_prob[i].max(1e-12)).min(1.0)
        };
    }
    let (mut best, mut bdep) = (0usize, 0usize);
    for i in 1..n {
        let (mut cur, mut dep, mut reach) = (i, 0usize, true);
        for _ in 0..n {
            if cur == 0 { break; }
            if !ok[cur] { reach = false; break; }
            let p = parent[cur];
            if p < 0 || (p as usize) >= n || (p as usize) == cur { reach = false; break; }
            cur = p as usize; dep += 1;
        }
        if reach && cur == 0 && dep > bdep { best = i; bdep = dep; }
    }
    let mut acc = vec![0i32; bdep + 1];
    let mut cur = best;
    for k in (0..bdep).rev() { acc[k] = draft[cur]; cur = parent[cur] as usize; }
    acc[bdep] = target_arg[best];
    acc
}

pub fn ref_rope_fp64(qk: &mut [f64], pos: &[i32], toks: usize, heads: usize, hd: usize, theta: f64, scale: f64) {
    let half = hd / 2;
    for t in 0..toks {
        for h in 0..heads {
            let base = (t * heads + h) * hd;
            for d in 0..half {
                let inv_f = 1.0 / theta.powf((2.0 * d as f64) / hd as f64);
                let ang = (pos[t] as f64 * scale) * inv_f;
                let k = (ang * INV_TWO_PI).round_ties_even();
                let r = (ang - k * TWO_PI_HI) - k * TWO_PI_LO;
                let (c, s) = (r.cos(), r.sin());
                let (x0, x1) = (qk[base + d], qk[base + d + half]);
                qk[base + d] = x0 * c - x1 * s;
                qk[base + d + half] = x0 * s + x1 * c;
            }
        }
    }
}

pub fn run_bench_kernels(args: &[String]) {
    let (mut arch, mut iters, mut i) = (String::from("gfx1201"), 200usize, 0usize);
    while i < args.len() {
        match args[i].as_str() {
            "--arch" if i + 1 < args.len() => { arch = args[i + 1].clone(); i += 2; }
            "--iters" if i + 1 < args.len() => { iters = args[i + 1].parse().expect("invalid --iters"); i += 2; }
            other => { eprintln!("unknown flag: {other}"); std::process::exit(2); }
        }
    }
    println!("glimmer-rdna4 bench-kernels (arch={arch}, iters={iters}, ceiling={RX9070XT_BW_CEILING_GBS:.0} GB/s)");
    if !hip_runtime::HIP_AVAILABLE {
        let mut qk = vec![1.0f64; 128];
        ref_rope_fp64(&mut qk, &[500_000], 1, 1, 128, 1_000_000.0, 1.0);
        let norm = qk.iter().map(|v| v * v).sum::<f64>().sqrt();
        assert!((norm - 128.0f64.sqrt()).abs() < 1e-10);
        println!("CPU f64 reference self-check: PASS (rebuild with --features hip on ROCm host for GPU parity & GB/s)");
        return;
    }
    #[cfg(all(feature = "hip", has_hip_kernels))]
    if let Err(e) = run_gpu_bench(iters) {
        eprintln!("HIP benchmark failed: {e}");
        std::process::exit(1);
    }
}

#[cfg(all(feature = "hip", has_hip_kernels))]
fn run_gpu_bench(iters: usize) -> hip_runtime::HipResult<()> {
    use hip_runtime::{ffi, DeviceBuffer, HipError, HipStream};
    use std::time::Instant;

    let stream = HipStream::create()?;
    let mut rng = Rng64(0x9070_1201);
    println!("{:<24} {:>10} {:>10} {:>10} {:>11} {:>7}", "Kernel", "MaxErr", "us/call", "GB/s", "%600GB/s", "Parity");
    println!("{}", "-".repeat(78));

    // 1. Q4_K GEMV (M=1, N=4096, K=6656) with HIP Graph capture
    {
        let (m, n, k) = (1usize, 4096usize, 6656usize);
        let w_qs: Vec<u8> = (0..n * (k / 2)).map(|_| (rng.next_u64() & 0xFF) as u8).collect();
        let w_sc: Vec<u16> = (0..n * (k / 32)).map(|_| f32_to_f16(rng.next_f32(0.01, 0.1))).collect();
        let w_mn: Vec<u16> = (0..n * (k / 32)).map(|_| f32_to_f16(rng.next_f32(-0.2, 0.2))).collect();
        let x: Vec<u16> = (0..m * k).map(|_| f32_to_f16(rng.next_f32(-1.0, 1.0))).collect();
        let (d_wq, d_ws, d_wm, d_x) = (DeviceBuffer::from_host(&w_qs)?, DeviceBuffer::from_host(&w_sc)?, DeviceBuffer::from_host(&w_mn)?, DeviceBuffer::from_host(&x)?);
        let mut d_y = DeviceBuffer::<f32>::alloc(m * n)?;
        HipError::check(unsafe { ffi::rdna4_q4k_gemv_f16(d_wq.as_ptr(), d_ws.as_ptr(), d_wm.as_ptr(), d_x.as_ptr(), d_y.as_mut_ptr(), m as i32, n as i32, k as i32, stream.as_raw()) })?;
        stream.synchronize()?;
        let mut gy = vec![0.0f32; m * n];
        d_y.copy_to_host(&mut gy)?;
        let cy = ref_q4k_gemv_f64(&w_qs[..64 * (k / 2)], &w_sc[..64 * (k / 32)], &w_mn[..64 * (k / 32)], &x, m, 64, k);
        let err = gy[..64].iter().zip(&cy).map(|(&g, &c)| ((g as f64) - c).abs()).fold(0.0, f64::max);
        assert!(err <= 1e-2, "q4k_gemv parity failed: {err}");
        let gexec = stream.capture_step(|s| HipError::check(unsafe {
            ffi::rdna4_q4k_gemv_f16(d_wq.as_ptr(), d_ws.as_ptr(), d_wm.as_ptr(), d_x.as_ptr(), d_y.as_mut_ptr(), m as i32, n as i32, k as i32, s.as_raw())
        }))?;
        let t0 = Instant::now();
        for _ in 0..iters { gexec.launch(&stream)?; }
        stream.synchronize()?;
        let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        let gbs = ((w_qs.len() + w_sc.len() * 2 + w_mn.len() * 2 + x.len() * 2 + m * n * 4) as f64 / 1e9) / (us * 1e-6);
        println!("{:<24} {:>10.2e} {:>10.2} {:>10.1} {:>10.1}% {:>7}", "q4k_gemv_m1(graph)", err, us, gbs, 100.0 * gbs / RX9070XT_BW_CEILING_GBS, "PASS");
    }

    // 2. DeltaNet step (52 heads x 128x128)
    {
        let (h, d) = (52usize, 128usize);
        let st: Vec<f32> = (0..h * d * d).map(|_| rng.next_f32(-0.1, 0.1)).collect();
        let q: Vec<f32> = (0..h * d).map(|_| rng.next_f32(-0.5, 0.5)).collect();
        let k: Vec<f32> = (0..h * d).map(|_| rng.next_f32(-0.2, 0.2)).collect();
        let v: Vec<f32> = (0..h * d).map(|_| rng.next_f32(-0.5, 0.5)).collect();
        let g: Vec<f32> = (0..h).map(|_| rng.next_f32(0.85, 0.99)).collect();
        let b: Vec<f32> = (0..h).map(|_| rng.next_f32(0.05, 0.25)).collect();
        let (mut dst, dq, dk, dv, dg, db) = (DeviceBuffer::from_host(&st)?, DeviceBuffer::from_host(&q)?, DeviceBuffer::from_host(&k)?, DeviceBuffer::from_host(&v)?, DeviceBuffer::from_host(&g)?, DeviceBuffer::from_host(&b)?);
        let mut dout = DeviceBuffer::<f32>::alloc(h * d)?;
        HipError::check(unsafe { ffi::rdna4_deltanet_step_f32(dst.as_mut_ptr(), dq.as_ptr(), dk.as_ptr(), dv.as_ptr(), dg.as_ptr(), db.as_ptr(), dout.as_mut_ptr(), h as i32, d as i32, stream.as_raw()) })?;
        stream.synchronize()?;
        let mut go = vec![0.0f32; h * d];
        dout.copy_to_host(&mut go)?;
        let mut cst: Vec<f64> = st.iter().map(|&x| x as f64).collect();
        let co = ref_deltanet_step_f64(&mut cst, &q, &k, &v, &g, &b, h, d);
        let err = go.iter().zip(&co).map(|(&g, &c)| ((g as f64) - c).abs()).fold(0.0, f64::max);
        assert!(err <= 1e-4, "deltanet parity failed: {err}");
        let t0 = Instant::now();
        for _ in 0..iters {
            HipError::check(unsafe { ffi::rdna4_deltanet_step_f32(dst.as_mut_ptr(), dq.as_ptr(), dk.as_ptr(), dv.as_ptr(), dg.as_ptr(), db.as_ptr(), dout.as_mut_ptr(), h as i32, d as i32, stream.as_raw()) })?;
        }
        stream.synchronize()?;
        let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        let gbs = ((2 * st.len() * 4 + 4 * h * d * 4) as f64 / 1e9) / (us * 1e-6);
        println!("{:<24} {:>10.2e} {:>10.2} {:>10.1} {:>10.1}% {:>7}", "deltanet_step_52x128", err, us, gbs, 100.0 * gbs / RX9070XT_BW_CEILING_GBS, "PASS");
    }

    // 3. Cody-Waite FP64 RoPE at 500K
    {
        let (toks, h, d) = (16usize, 32usize, 128usize);
        let qk: Vec<f32> = (0..toks * h * d).map(|_| rng.next_f32(-1.0, 1.0)).collect();
        let pos: Vec<i32> = (0..toks).map(|t| 500_000 + t as i32).collect();
        let (mut dqk, dpos) = (DeviceBuffer::from_host(&qk)?, DeviceBuffer::from_host(&pos)?);
        HipError::check(unsafe { ffi::rdna4_rope_fp64(dqk.as_mut_ptr(), dpos.as_ptr(), toks as i32, h as i32, d as i32, 1_000_000.0, 1.0, stream.as_raw()) })?;
        stream.synchronize()?;
        let mut gqk = vec![0.0f32; qk.len()];
        dqk.copy_to_host(&mut gqk)?;
        let mut cqk: Vec<f64> = qk.iter().map(|&x| x as f64).collect();
        ref_rope_fp64(&mut cqk, &pos, toks, h, d, 1_000_000.0, 1.0);
        let err = gqk.iter().zip(&cqk).map(|(&g, &c)| ((g as f64) - c).abs()).fold(0.0, f64::max);
        assert!(err <= 1e-5, "rope_fp64 parity failed: {err}");
        let t0 = Instant::now();
        for _ in 0..iters {
            HipError::check(unsafe { ffi::rdna4_rope_fp64(dqk.as_mut_ptr(), dpos.as_ptr(), toks as i32, h as i32, d as i32, 1_000_000.0, 1.0, stream.as_raw()) })?;
        }
        stream.synchronize()?;
        let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        let gbs = ((2 * qk.len() * 4) as f64 / 1e9) / (us * 1e-6);
        println!("{:<24} {:>10.2e} {:>10.2} {:>10.1} {:>10.1}% {:>7}", "rope_fp64_500k", err, us, gbs, 100.0 * gbs / RX9070XT_BW_CEILING_GBS, "PASS");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_reference_q4k_iq4_and_f16() {
        for &v in &[0.0f32, 1.0, -1.5, 0.0625, 12.25, -255.0] {
            assert!((f16_to_f64(f32_to_f16(v)) - v as f64).abs() <= 1e-3);
        }
        let (w_qs, sc, mn, x) = (vec![0x33u8; 16], vec![f32_to_f16(0.5)], vec![f32_to_f16(0.25)], vec![f32_to_f16(2.0); 32]);
        assert!((ref_q4k_gemv_f64(&w_qs, &sc, &mn, &x, 1, 1, 32)[0] - 80.0).abs() < 1e-9);
        let mut lut = [0.0f32; 16]; lut[3] = -1.5;
        assert!((ref_iq4_gemv_f64(&w_qs, &sc, &lut, &x, 1, 1, 32)[0] - (-48.0)).abs() < 1e-9);
    }

    #[test]
    fn cpu_reference_qattn_deltanet_lmhead_verify_rope() {
        // Q8 & Q4 KV attention with sliding window
        let q = vec![f32_to_f16(1.0); 2 * 4 * 4];
        let k8 = vec![1i8; 6 * 2 * 4];
        let mut v8 = vec![2i8; 6 * 2 * 4];
        for i in (5 * 2 * 4)..(6 * 2 * 4) { v8[i] = 10; }
        let sc = vec![f32_to_f16(1.0); 6 * 2];
        let o8 = ref_q8_kv_flash_decode_f64(&q, &k8, &sc, &v8, &sc, 2, 6, 4, 2, 4, 1, 0.5);
        assert!((o8[16] - 10.0).abs() < 1e-9);
        let (k4, v4, s4, m4) = (vec![0x44u8; 6 * 2 * 2], vec![0x44u8; 6 * 2 * 2], vec![f32_to_f16(0.5); 12], vec![f32_to_f16(0.0); 12]);
        let o4 = ref_q4_kv_flash_decode_f64(&q, &k4, &s4, &m4, &v4, &s4, &m4, 2, 6, 4, 2, 4, 0, 0.5);
        assert!((o4[0] - 2.0).abs() < 1e-9);

        // DeltaNet chunk == repeated steps
        let mut rng = Rng64(42);
        let (ch, h, d) = (4usize, 2usize, 32usize);
        let s0: Vec<f64> = (0..h * d * d).map(|_| rng.next_f32(-0.1, 0.1) as f64).collect();
        let qd: Vec<f32> = (0..ch * h * d).map(|_| rng.next_f32(-0.5, 0.5)).collect();
        let kd: Vec<f32> = (0..ch * h * d).map(|_| rng.next_f32(-0.2, 0.2)).collect();
        let vd: Vec<f32> = (0..ch * h * d).map(|_| rng.next_f32(-0.5, 0.5)).collect();
        let gd: Vec<f32> = (0..ch * h).map(|_| rng.next_f32(0.8, 0.99)).collect();
        let bd: Vec<f32> = (0..ch * h).map(|_| rng.next_f32(0.05, 0.3)).collect();
        let (mut sc1, mut sc2) = (s0.clone(), s0);
        let oc = ref_deltanet_chunk_f64(&mut sc1, &qd, &kd, &vd, &gd, &bd, ch, h, d);
        let mut os = Vec::new();
        for t in 0..ch {
            os.extend(ref_deltanet_step_f64(&mut sc2, &qd[t * h * d..(t + 1) * h * d], &kd[t * h * d..(t + 1) * h * d], &vd[t * h * d..(t + 1) * h * d], &gd[t * h..(t + 1) * h], &bd[t * h..(t + 1) * h], h, d));
        }
        for (a, b) in oc.iter().zip(&os) { assert!((a - b).abs() < 1e-12); }

        // lm_head Top-K
        let mut w8 = vec![1i8; 8 * 32];
        for c in 0..32 { w8[5 * 32 + c] = 10; w8[2 * 32 + c] = 5; }
        let (ids, _) = ref_lm_head_q8_topk_f64(&w8, &vec![f32_to_f16(1.0); 8], &vec![f32_to_f16(1.0); 32], 8, 32, 2);
        assert_eq!(ids, vec![5, 2]);

        // DFlash-2 15-node tree verify
        let par = vec![-1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4];
        let mut dr = vec![0; 15]; dr[2] = 100; dr[12] = 200;
        let mut ta = vec![999; 15]; ta[0] = 100; ta[2] = 200; ta[12] = 300;
        assert_eq!(ref_dflash2_verify_tree(&dr, &par, &ta, &[], &[], &[], true), vec![100, 200, 300]);

        // Cody-Waite RoPE norm preservation at 500K
        let mut rq: Vec<f64> = (0..128).map(|i| ((i as f64) * 0.13).sin()).collect();
        let n0: f64 = rq.iter().map(|v| v * v).sum::<f64>().sqrt();
        ref_rope_fp64(&mut rq, &[500_000], 1, 1, 128, 1_000_000.0, 1.0);
        let n1: f64 = rq.iter().map(|v| v * v).sum::<f64>().sqrt();
        assert!((n0 - n1).abs() < 1e-12);
    }
}
