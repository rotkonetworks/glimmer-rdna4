use serde::Serialize;
use std::process::Command;

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ModelProfile {
    pub id: &'static str,
    pub display_name: &'static str,
    pub repo: &'static str,
    pub optional_repo: Option<&'static str>,
    pub drafter_repo: Option<&'static str>,
    pub runtime: &'static str,
    pub file_or_quant: &'static str,
    pub static_vram_mib: u32,
    pub context_window: &'static str,
    pub tok_s_range: &'static str,
    pub vision: bool,
    pub modes: &'static [&'static str],
    pub env_flags: &'static [(&'static str, &'static str)],
    pub notes: &'static str,
}

const NORMAL_ENV_FLAGS: &[(&str, &str)] = &[
    ("EXL3_INT8_SLICE_N", "4096"),
    ("EXL3_GEMV_WMMA", "1"),
    ("EXL3_DEC_GROUP", "1"),
    ("EXL3_DEC_Q4W", "1"),
    ("EXL3_DFLASH2_TREE", "16"),
    ("EXL3_ROPE_FP64", "1"),
];

const ABLITERATED_ENV_FLAGS: &[(&str, &str)] = &[
    ("EXL3_INT8_SLICE_N", "4096"),
    ("EXL3_GEMV_WMMA", "1"),
    ("EXL3_DEC_GROUP", "1"),
    ("EXL3_DEC_Q4W", "1"),
    ("EXL3_DFLASH2_TREE", "16"),
    ("EXL3_ROPE_FP64", "1"),
];

const RADIANCE_ENV_FLAGS: &[(&str, &str)] = &[
    ("ROCR_VISIBLE_DEVICES", "0"),
    ("RADIANCE_GLIMMER_SELECTOR_GTT", "1"),
    ("GLIMMER_RAD_TREE", "1"),
    ("GLIMMER_RAD_CHAIN", "1"),
    ("RADIANCE_GLIMMER_FUSE_GHQ", "1"),
    ("RADIANCE_I4R_PREFILL_FP8", "1"),
    ("RADIANCE_IQR_PREFILL_MALL", "0"),
    ("RADIANCE_GLIMMER_QUEST_TOPK", "0"),
];

const DEFAULT_MODES: &[&str] = &["coexist", "dedicated"];

pub fn all_profiles() -> Vec<ModelProfile> {
    vec![
        ModelProfile {
            id: "normal",
            display_name: "Muse Glimmer 1.5 30B (EXL3 3.5bpw)",
            repo: "Honkware/Muse-Glimmer-1.5-30B-EXL3-3.5bpw",
            optional_repo: Some("spiritbuun/Muse-Glimmer-1.5-30B-EXL3-KFC-3.35bpw"),
            drafter_repo: Some("aktor-lab/Muse-Glimmer-1.5-30B-assistant-EXL3-4.0bpw-mixed"),
            runtime: "exl3",
            file_or_quant: "EXL3 3.5bpw (cached); optional KFC 3.35bpw for 256K",
            static_vram_mib: 14_336,
            context_window: "128K (256K with optional KFC 3.35bpw)",
            tok_s_range: "151-202 tok/s + DFlash2",
            vision: true,
            modes: DEFAULT_MODES,
            env_flags: NORMAL_ENV_FLAGS,
            notes: "Primary cached RX 9070 XT (gfx1201) profile. Optional 256K KFC repo: spiritbuun/Muse-Glimmer-1.5-30B-EXL3-KFC-3.35bpw.",
        },
        ModelProfile {
            id: "abliterated",
            display_name: "Muse Glimmer 1.5 30B Abliterated (EXL3 SC 3.50bpw KV8)",
            repo: "mrv777/Muse-Glimmer-1.5-30B-Abliterated-EXL3-SC-3.50bpw-KV8",
            optional_repo: None,
            drafter_repo: Some("aktor-lab/Muse-Glimmer-1.5-30B-assistant-EXL3-4.0bpw-mixed"),
            runtime: "exl3",
            file_or_quant: "EXL3 SC 3.50bpw KV8",
            static_vram_mib: 16_079,
            context_window: "256K (16,079 MiB)",
            tok_s_range: "134.5-152.8 tok/s + DFlash2",
            vision: false,
            modes: DEFAULT_MODES,
            env_flags: ABLITERATED_ENV_FLAGS,
            notes: "Text-only (vision: false), 256K context in 16,079 MiB, 0/6 refusals, 134.5-152.8 tok/s + DFlash2.",
        },
        ModelProfile {
            id: "radiance",
            display_name: "Muse Glimmer 1.5 30B Radiance (IQ4R-S V4 + DFlash2)",
            repo: "dannybastos/Muse-Glimmer-1.5-30B-IQ4R-S-V4-DFlash2-Radiance",
            optional_repo: None,
            drafter_repo: None,
            runtime: "radiance",
            file_or_quant: "muse15-iq4r-s-v4-i8head.rad (16.61 GiB file)",
            static_vram_mib: 12_360,
            context_window: "524K-624K INT8/i6r KV",
            tok_s_range: "216-341 tok/s",
            vision: false,
            modes: DEFAULT_MODES,
            env_flags: RADIANCE_ENV_FLAGS,
            notes: "Built from public git.stilldeadco.de/radiance/radiance-ro v2.13.0 (fdf733d9) + Wave 1-5 patches (12.07 GiB static VRAM, 15-node DFlash-2 tree, AQL chaining).",
        },
    ]
}

pub fn find_profile(id: &str) -> Option<ModelProfile> {
    let needle = id.trim().to_ascii_lowercase();
    all_profiles().into_iter().find(|p| p.id == needle)
}

pub fn print_models_table() {
    println!(
        "{:<13} {:<9} {:<7} {:<10} {:<26} {}",
        "ID", "RUNTIME", "VISION", "VRAM(MiB)", "SPEED", "CONTEXT"
    );
    println!("{}", "-".repeat(96));
    for p in all_profiles() {
        println!(
            "{:<13} {:<9} {:<7} {:<10} {:<26} {}",
            p.id,
            p.runtime,
            if p.vision { "yes" } else { "no" },
            p.static_vram_mib,
            p.tok_s_range,
            p.context_window
        );
    }
}

pub fn print_profile_detail(id: &str) -> Result<(), String> {
    let p = find_profile(id).ok_or_else(|| {
        format!("unknown model profile '{id}'. Valid profiles: normal, abliterated, radiance")
    })?;

    println!("id: {}", p.id);
    println!("display_name: {}", p.display_name);
    println!("runtime: {}", p.runtime);
    println!("repo: {}", p.repo);
    if let Some(opt) = p.optional_repo {
        println!("optional_repo: {opt}");
    }
    if let Some(drafter) = p.drafter_repo {
        println!("drafter_repo: {drafter}");
    }
    println!("file_or_quant: {}", p.file_or_quant);
    println!("static_vram_mib: {}", p.static_vram_mib);
    println!("context_window: {}", p.context_window);
    println!("tok_s_range: {}", p.tok_s_range);
    println!("vision: {}", p.vision);
    println!("modes: {}", p.modes.join(", "));
    println!("env_flags:");
    for (k, v) in p.env_flags {
        println!("  {k}={v}");
    }
    println!("notes: {}", p.notes);
    Ok(())
}

pub fn run_serve_command(args: &[String]) -> Result<(), String> {
    let mut positional: Vec<&str> = Vec::new();
    let mut dry_run = false;

    for arg in args {
        match arg.as_str() {
            "--dry-run" | "-n" => dry_run = true,
            other if other.starts_with('-') => {
                return Err(format!(
                    "unknown flag '{other}'. Usage: serve [normal|abliterated|radiance] [coexist|dedicated] [--dry-run]"
                ));
            }
            other => positional.push(other),
        }
    }

    let model_id = positional.first().copied().unwrap_or("normal");
    let mode = positional.get(1).copied().unwrap_or("coexist");

    if positional.len() > 2 {
        return Err(
            "too many arguments. Usage: serve [normal|abliterated|radiance] [coexist|dedicated] [--dry-run]"
                .to_string(),
        );
    }

    let profile = find_profile(model_id).ok_or_else(|| {
        format!("unknown model profile '{model_id}'. Valid profiles: normal, abliterated, radiance")
    })?;

    if !profile.modes.contains(&mode) {
        return Err(format!(
            "invalid mode '{mode}' for model '{}'. Valid modes: {}",
            profile.id,
            profile.modes.join(", ")
        ));
    }

    if dry_run {
        println!("DRY RUN: ./scripts/serve-model.sh {} {}", profile.id, mode);
        for (k, v) in profile.env_flags {
            println!("  env {k}={v}");
        }
        return Ok(());
    }

    let status = Command::new("./scripts/serve-model.sh")
        .arg(profile.id)
        .arg(mode)
        .status()
        .map_err(|e| format!("failed to execute ./scripts/serve-model.sh: {e}"))?;

    if !status.success() {
        return Err(format!(
            "./scripts/serve-model.sh {} {} exited with status {status}",
            profile.id, mode
        ));
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_three_profiles_exist() {
        let profiles = all_profiles();
        assert_eq!(profiles.len(), 3);
        let ids: Vec<&str> = profiles.iter().map(|p| p.id).collect();
        assert_eq!(ids, vec!["normal", "abliterated", "radiance"]);
    }

    #[test]
    fn find_profile_case_insensitive_and_trimmed() {
        assert_eq!(find_profile("normal").unwrap().id, "normal");
        assert_eq!(find_profile("  ABLITERATED ").unwrap().id, "abliterated");
        assert_eq!(find_profile("Radiance").unwrap().id, "radiance");
        assert!(find_profile("unknown").is_none());
    }

    #[test]
    fn normal_profile_repos_and_flags() {
        let p = find_profile("normal").unwrap();
        assert_eq!(p.repo, "Honkware/Muse-Glimmer-1.5-30B-EXL3-3.5bpw");
        assert_eq!(
            p.optional_repo,
            Some("spiritbuun/Muse-Glimmer-1.5-30B-EXL3-KFC-3.35bpw")
        );
        assert_eq!(
            p.drafter_repo,
            Some("aktor-lab/Muse-Glimmer-1.5-30B-assistant-EXL3-4.0bpw-mixed")
        );
        assert!(p.env_flags.contains(&("EXL3_INT8_SLICE_N", "4096")));
        assert!(p.env_flags.contains(&("EXL3_GEMV_WMMA", "1")));
        assert!(p.env_flags.contains(&("EXL3_DEC_GROUP", "1")));
        assert!(p.env_flags.contains(&("EXL3_DEC_Q4W", "1")));
        assert!(p.env_flags.contains(&("EXL3_DFLASH2_TREE", "16")));
        assert!(p.env_flags.contains(&("EXL3_ROPE_FP64", "1")));
        assert_eq!(p.modes, &["coexist", "dedicated"]);
    }

    #[test]
    fn abliterated_profile_specs() {
        let p = find_profile("abliterated").unwrap();
        assert_eq!(
            p.repo,
            "mrv777/Muse-Glimmer-1.5-30B-Abliterated-EXL3-SC-3.50bpw-KV8"
        );
        assert_eq!(
            p.drafter_repo,
            Some("aktor-lab/Muse-Glimmer-1.5-30B-assistant-EXL3-4.0bpw-mixed")
        );
        assert!(!p.vision);
        assert_eq!(p.static_vram_mib, 16_079);
        assert_eq!(p.modes, &["coexist", "dedicated"]);
    }

    #[test]
    fn radiance_profile_specs_and_flags() {
        let p = find_profile("radiance").unwrap();
        assert_eq!(
            p.repo,
            "dannybastos/Muse-Glimmer-1.5-30B-IQ4R-S-V4-DFlash2-Radiance"
        );
        assert!(p.env_flags.contains(&("RADIANCE_GLIMMER_SELECTOR_GTT", "1")));
        assert!(p.env_flags.contains(&("GLIMMER_RAD_TREE", "1")));
        assert!(p.env_flags.contains(&("GLIMMER_RAD_CHAIN", "1")));
        assert!(p.env_flags.contains(&("RADIANCE_GLIMMER_FUSE_GHQ", "1")));
        assert!(p.env_flags.contains(&("RADIANCE_I4R_PREFILL_FP8", "1")));
        assert!(p.env_flags.contains(&("RADIANCE_IQR_PREFILL_MALL", "0")));
        assert!(p.env_flags.contains(&("RADIANCE_GLIMMER_QUEST_TOPK", "0")));
        assert_eq!(p.modes, &["coexist", "dedicated"]);
    }

    #[test]
    fn run_serve_command_dry_run_and_validation() {
        let ok = run_serve_command(&[
            "radiance".to_string(),
            "dedicated".to_string(),
            "--dry-run".to_string(),
        ]);
        assert!(ok.is_ok());

        let bad_model = run_serve_command(&["bogus".to_string(), "--dry-run".to_string()]);
        assert!(bad_model.is_err());

        let bad_mode = run_serve_command(&[
            "normal".to_string(),
            "turbo".to_string(),
            "--dry-run".to_string(),
        ]);
        assert!(bad_mode.is_err());
    }
}
