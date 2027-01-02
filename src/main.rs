mod bench_kernels;
mod bench_modgrad;
mod config;
mod hip_runtime;
mod models;

use config::GlimmerConfig;
use modgrad_device::kfd::gguf::inspect_header;
use std::env;
use std::path::Path;

fn print_budget(args: &[String]) {
    let mut vram_gb: f64 = 16.0;
    let mut ctx: usize = 131_072;
    let mut kv_bits: usize = 4;
    let mut slots: usize = 2;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--vram-gb" if i + 1 < args.len() => {
                vram_gb = args[i + 1].parse().expect("invalid --vram-gb");
                i += 2;
            }
            "--ctx" if i + 1 < args.len() => {
                ctx = args[i + 1].parse().expect("invalid --ctx");
                i += 2;
            }
            "--kv-bits" if i + 1 < args.len() => {
                kv_bits = args[i + 1].parse().expect("invalid --kv-bits");
                i += 2;
            }
            "--slots" if i + 1 < args.len() => {
                slots = args[i + 1].parse().expect("invalid --slots");
                i += 2;
            }
            other => panic!("unknown flag: {other}"),
        }
    }

    let cfg = GlimmerConfig::v1_5_30b();
    let kv_gib = cfg.total_kv_bytes(ctx, kv_bits, slots) / (1024.0 * 1024.0 * 1024.0);
    let drafter_gib = 1.9;
    let runtime_gib = 0.6;
    let max_weights_gib = vram_gb - kv_gib - drafter_gib - runtime_gib;

    println!("Muse-Glimmer-1.5-30B KV budget ({vram_gb:.1} GiB VRAM, ctx={ctx}, kv={kv_bits}-bit, slots={slots})");
    println!("  Global layers:   {} (sliding: {} x {} tok)", cfg.global_layers, cfg.sliding_layers, cfg.sliding_window);
    println!("  KV cache total:  {kv_gib:.2} GiB");
    println!("  DFlash2 drafter: {drafter_gib:.2} GiB");
    println!("  Runtime margin:  {runtime_gib:.2} GiB");
    println!("  Weight headroom: {max_weights_gib:.2} GiB (vision kept in host RAM)");
}

fn main() {
    let args: Vec<String> = env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("budget") => print_budget(&args[2..]),
        Some("inspect") if args.len() >= 3 => {
            let path = Path::new(&args[2]);
            match inspect_header(path) {
                Ok(h) => {
                    println!(
                        "GGUF v{}: {} tensors, {} metadata KVs, {:.2} GiB",
                        h.version,
                        h.tensor_count,
                        h.metadata_kv_count,
                        h.file_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
                    );
                }
                Err(e) => {
                    eprintln!("error inspecting {}: {e}", path.display());
                    std::process::exit(1);
                }
            }
        }
        Some("bench-kernels") => bench_kernels::run_bench_kernels(&args[2..]),
        Some("bench-modgrad") => bench_modgrad::run_bench_modgrad(&args[2..]),
        Some("models") => {
            if let Some(id) = args.get(2) {
                if let Err(e) = models::print_profile_detail(id) {
                    eprintln!("error: {e}");
                    std::process::exit(1);
                }
            } else {
                models::print_models_table();
            }
        }
        Some("serve") => {
            if let Err(e) = models::run_serve_command(&args[2..]) {
                eprintln!("error: {e}");
                std::process::exit(1);
            }
        }
        Some("version") => {
            println!("glimmer-rdna4 {}", env!("CARGO_PKG_VERSION"));
        }
        _ => {
            println!("Usage:");
            println!("  glimmer-rdna4 budget [--vram-gb 16] [--ctx 131072] [--kv-bits 4] [--slots 2]");
            println!("  glimmer-rdna4 inspect <model.gguf>");
            println!("  glimmer-rdna4 bench-kernels [--arch gfx1201] [--iters 200]");
            println!("  glimmer-rdna4 bench-modgrad [--iters 20] [--cpu-only]");
            println!("  glimmer-rdna4 models [normal|abliterated|radiance]");
            println!("  glimmer-rdna4 serve [normal|abliterated|radiance] [coexist|dedicated] [--dry-run]");
            println!("  glimmer-rdna4 version");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use modgrad_transformer::kv_cache::PrefixCache;

    #[test]
    fn modgrad_prefix_cache_and_glimmer_budget_work() {
        let cfg = GlimmerConfig::v1_5_30b();
        let kv_gib = cfg.total_kv_bytes(131_072, 4, 2) / (1024.0 * 1024.0 * 1024.0);
        assert!(kv_gib > 0.4 && kv_gib < 0.5, "unexpected kv_gib={kv_gib}");

        let mut cache = PrefixCache::with_slots(2);
        cache.update_slot(0, vec![10, 20, 30]);
        cache.update_slot(1, vec![10, 20, 30, 40, 50]);
        assert_eq!(cache.best_match(&[10, 20, 30, 40, 99]), (1, 4));
    }
}
