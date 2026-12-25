use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=kernels/glimmer_rdna4.hip");
    let arch = env::var("ROCM_ARCH").unwrap_or_else(|_| "gfx1201".to_string());

    let has_hipcc = Command::new("hipcc").arg("--version").output().is_ok();
    if !has_hipcc {
        println!("cargo:warning=hipcc not found; building CPU-only metadata/cache CLI");
        return;
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR unset"));
    let obj_path = out_dir.join("glimmer_rdna4.o");
    let status = Command::new("hipcc")
        .args([
            "-c",
            "-O3",
            "--offload-arch",
            &arch,
            "-fPIC",
            "kernels/glimmer_rdna4.hip",
            "-o",
        ])
        .arg(&obj_path)
        .status()
        .expect("failed to invoke hipcc");

    if !status.success() {
        panic!("hipcc failed for arch {arch}");
    }

    println!("cargo:rustc-cfg=feature=\"rocm\"");
    println!("cargo:rustc-link-arg={}", obj_path.display());
    println!("cargo:rustc-link-lib=dylib=amdhip64");
}
