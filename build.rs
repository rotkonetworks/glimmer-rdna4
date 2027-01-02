use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

const KERNEL_SOURCES: &[&str] = &[
    "kernels/rdna4_quant_gemv.hip",
    "kernels/rdna4_wmma_qattn.hip",
    "kernels/rdna4_deltanet.hip",
    "kernels/rdna4_lm_head.hip",
];

fn find_hipcc(rocm_path: &str) -> Option<PathBuf> {
    let candidates = [
        PathBuf::from(rocm_path).join("bin").join("hipcc"),
        PathBuf::from("/opt/rocm/bin/hipcc"),
    ];
    candidates.into_iter().find(|p| p.is_file())
}

fn main() {
    // Declare custom cfg to avoid Rust 1.80+ unexpected_cfgs warnings.
    println!("cargo:rustc-check-cfg=cfg(has_hip_kernels)");

    println!("cargo:rerun-if-changed=build.rs");
    for src in KERNEL_SOURCES {
        println!("cargo:rerun-if-changed={src}");
    }
    println!("cargo:rerun-if-env-changed=ROCM_ARCH");
    println!("cargo:rerun-if-env-changed=ROCM_PATH");

    // Always succeed cleanly when compiled without `--features hip`.
    if env::var_os("CARGO_FEATURE_HIP").is_none() {
        return;
    }

    let rocm_path = env::var("ROCM_PATH").unwrap_or_else(|_| "/opt/rocm".to_string());
    let Some(hipcc) = find_hipcc(&rocm_path) else {
        println!("cargo:warning=hipcc not found; skipping HIP kernel compilation");
        return;
    };

    let arch = env::var("ROCM_ARCH").unwrap_or_else(|_| "gfx1201".to_string());
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR must be set by Cargo"));

    let mut obj_files = Vec::with_capacity(KERNEL_SOURCES.len());
    for src in KERNEL_SOURCES {
        let src_path = Path::new(src);
        if !src_path.is_file() {
            panic!("HIP kernel source missing while building with --features hip: {src}");
        }
        let stem = src_path
            .file_stem()
            .and_then(|s| s.to_str())
            .expect("invalid kernel filename");
        let obj_path = out_dir.join(format!("{stem}.o"));

        let status = Command::new(&hipcc)
            .arg(format!("--offload-arch={arch}"))
            .arg("-O3")
            .arg("-fPIC")
            .arg("-c")
            .arg(src_path)
            .arg("-o")
            .arg(&obj_path)
            .status()
            .unwrap_or_else(|e| panic!("failed to spawn {}: {e}", hipcc.display()));

        if !status.success() {
            panic!("hipcc failed compiling {src} for {arch} (exit status: {status})");
        }
        obj_files.push(obj_path);
    }

    let archive_path = out_dir.join("libglimmer_rdna4_kernels.a");
    let mut ar_cmd = Command::new("ar");
    ar_cmd.arg("rcs").arg(&archive_path);
    for obj in &obj_files {
        ar_cmd.arg(obj);
    }
    let ar_status = ar_cmd
        .status()
        .unwrap_or_else(|e| panic!("failed to spawn ar: {e}"));
    if !ar_status.success() {
        panic!(
            "ar failed creating {} (exit status: {ar_status})",
            archive_path.display()
        );
    }

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=glimmer_rdna4_kernels");

    let rocm_lib = PathBuf::from(&rocm_path).join("lib");
    if rocm_lib.is_dir() {
        println!("cargo:rustc-link-search=native={}", rocm_lib.display());
    }
    let default_rocm_lib = Path::new("/opt/rocm/lib");
    if default_rocm_lib != rocm_lib.as_path() && default_rocm_lib.is_dir() {
        println!("cargo:rustc-link-search=native={}", default_rocm_lib.display());
    }
    println!("cargo:rustc-link-lib=dylib=amdhip64");
    println!("cargo:rustc-cfg=has_hip_kernels");
}
