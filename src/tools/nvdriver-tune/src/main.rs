//! CLI entry point for `nvdriver-tune`.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use nvdriver_tune::calibrate::trial;
use nvdriver_tune::calibrate::{
    calibrate_gpus, matches_gpu_filter, reconcile_and_apply_filtered, reset_profiles,
    verify_current, watch_in_mode, LinuxBackend, TuneBackend,
};
use nvdriver_tune::gpu::normalize_bdf;
use nvdriver_tune::profile::{
    ClockDomain, ProfileStore, StateLock, DEFAULT_STATE_PATH, SXM2_STATE_PATH,
};
use nvdriver_tune::sysfs::{ClockMode, SYSFS_PARAMS_DIR};

const DEFAULT_POLICY_PATH: &str = "/etc/default/nvdriver-tune";

fn print_usage() {
    eprintln!(
        "Usage: nvdriver-tune <command> [options]\n\
         \n\
         Commands:\n\
           apply      Reconcile crash breadcrumbs and apply saved per-GPU ceilings to sysfs\n\
           calibrate  Apply saved profiles and calibrate unprofiled idle GPUs\n\
           ack-hbm-recovery  Verify a fresh factory session for one --gpu and retire its HBM marker\n\
           verify     Check current SXM2 clocks under load; requires --gpu, no clock writes\n\
           watch      Apply saved profiles, calibrate idle GPUs, and live-ratchet on /dev/kmsg faults\n\
           status     Show discovered GPUs, live telemetry, and saved profiles\n\
           reset      Remove saved profile(s) so calibration re-runs on next idle window\n\
         \n\
         Options:\n\
           --state-file <path>  Override profile store (default: {DEFAULT_STATE_PATH}; Rail: {SXM2_STATE_PATH})\n\
           --gpu <bdf|id>       Filter to a single GPU (e.g. 0000:81:00.0 or dsn:...)\n\
           --force              Re-calibrate even if a GPU already has a saved profile\n\
           --hbm-only           SXM2 memory trials; --gpu all runs the explicit driver list in order\n\
           --dry-run            Log sysfs writes without modifying kernel parameters\n\
           -h, --help           Show this help\n\
         \n\
         Environment:\n\
           NVDRIVER_AUTO_TUNE=0 Disable automatic tuning cleanly (no-op exit 0)\n\
           NVDRIVER_TUNE_STATE  Default profile store path override"
    );
}

fn is_disabled_value(val: &str) -> bool {
    matches!(
        val.trim().trim_matches(['"', '\'']),
        "0" | "false" | "FALSE" | "no" | "NO"
    )
}

fn auto_tune_disabled_with(env_val: Option<&str>, policy_path: &Path) -> bool {
    // Treat empty or whitespace-only `NVDRIVER_AUTO_TUNE` as unset so direct CLI invocations
    // delegate to `/etc/default/nvdriver-tune` identically to `install.sh`.
    if let Some(val) = env_val {
        if !val.trim().is_empty() {
            return is_disabled_value(val);
        }
    }
    if let Ok(text) = fs::read_to_string(policy_path) {
        // Match systemd `EnvironmentFile` grammar: whole-line `#`/`;` comments only (no inline
        // comment stripping) so installer, systemd service, and direct CLI agree identically.
        let mut disabled = false;
        for raw in text.lines() {
            let line = raw.trim();
            if line.is_empty() || line.starts_with('#') || line.starts_with(';') {
                continue;
            }
            if let Some((k, v)) = line.split_once('=') {
                if k.trim() == "NVDRIVER_AUTO_TUNE" {
                    disabled = is_disabled_value(v);
                }
            }
        }
        return disabled;
    }
    false
}

fn auto_tune_disabled() -> bool {
    let env_val = env::var("NVDRIVER_AUTO_TUNE").ok();
    auto_tune_disabled_with(env_val.as_deref(), Path::new(DEFAULT_POLICY_PATH))
}

fn cmd_status(state_path: &Path, mode: ClockMode, filter: Option<&str>) -> ExitCode {
    let backend = LinuxBackend::new(true);
    let gpus = backend.discover_gpus();
    let store = match ProfileStore::load(state_path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!(
                "nvdriver-tune: failed to read {}: {e}",
                state_path.display()
            );
            return ExitCode::FAILURE;
        }
    };
    let pmu_volt = mode.pmu_volt(backend.v100_pmu_volt_enabled());
    let locks = backend.manual_overrides();
    println!(
        "state_file={} v100_pmu_volt={} discovered_gpus={} stored_profiles={}",
        state_path.display(),
        pmu_volt,
        gpus.len(),
        store.profiles.len()
    );
    for gpu in gpus.iter().filter(|g| matches_gpu_filter(g, filter)) {
        let hw = backend.read_hwmon(&gpu.bdf);
        let busy = backend.is_gpu_busy(gpu);
        let prof = store.profiles.get(&gpu.id);
        let status = prof.map_or("unprofiled", |p| p.status.as_str());
        let hbm_ndiv = prof.map_or(0, |p| p.hbm_ndiv);
        let gpc_ndiv = prof.map_or(0, |p| p.gpc_ndiv);
        let demotions = prof.map_or(0, |p| p.demotions);
        let mut extra = String::new();
        if mode.is_rail(gpu.family) {
            let observed = hw.mem_clock_mhz.and_then(|m| gpu.sxm2_hbm_ndiv(m));
            let locked = locks.is_locked(
                Some("v100_p0_gpc_ndiv"),
                gpu.family.gpc_map_param(),
                &gpu.bdf,
            );
            let policy = trial::policy_name(&backend, gpu);
            let interrupted = prof
                .filter(|p| p.testing_domain == ClockDomain::Hbm)
                .map_or(0, |p| p.testing_ndiv);
            extra = format!(
                " mode=sxm2-rail hbm_policy={policy} live_hbm_ndiv={} gpc_max_ndiv={} gpc_policy={} interrupted_hbm_ndiv={interrupted}",
                observed.map_or("-".into(), |n| n.to_string()),
                gpu.family.safe_gpc_ndiv(),
                if locked { "manual" } else { "auto" },
            );
        }
        println!(
            "{} id={} family={} dev=0x{:04x} status={} busy={} hbm_ndiv={} gpc_ndiv={} demotions={} gpc_mhz={} mem_mhz={} temp_c={}{extra}",
            gpu.bdf,
            gpu.id,
            gpu.family.as_str(),
            gpu.pci_device,
            status,
            busy,
            hbm_ndiv,
            gpc_ndiv,
            demotions,
            hw.gpc_clock_mhz.map_or("-".into(), |v| v.to_string()),
            hw.mem_clock_mhz.map_or("-".into(), |v| v.to_string()),
            hw.temp_c.map_or("-".into(), |v| v.to_string()),
        );
    }
    ExitCode::SUCCESS
}

fn default_state_path_from(env_val: Option<&str>, mode: ClockMode) -> PathBuf {
    match env_val.filter(|s| !s.trim().is_empty()) {
        Some(path) => PathBuf::from(path),
        None if mode == ClockMode::Sxm2Rail => PathBuf::from(SXM2_STATE_PATH),
        None => PathBuf::from(DEFAULT_STATE_PATH),
    }
}

// main holds the mode-specific takeover locks for the entire command.
fn load_store(state_path: &Path) -> Option<ProfileStore> {
    ProfileStore::load(state_path)
        .inspect_err(|e| eprintln!("nvdriver-tune: load failed: {e}"))
        .ok()
}

fn cmd_reset(state_path: &Path, filter: Option<&str>, dry_run: bool) -> ExitCode {
    let Some(mut store) = load_store(state_path) else {
        return ExitCode::FAILURE;
    };
    let mut backend = LinuxBackend::new(dry_run);
    let persist_path = (!dry_run).then_some(state_path);
    let cleared = match reset_profiles(&mut backend, &mut store, persist_path, filter) {
        Ok(n) => n,
        Err(e) => {
            eprintln!("nvdriver-tune: reset failed: {e}");
            return ExitCode::FAILURE;
        }
    };
    if dry_run {
        println!(
            "nvdriver-tune [dry-run]: would clear {} profile(s) from {}",
            cleared,
            state_path.display()
        );
        return ExitCode::SUCCESS;
    }
    println!(
        "nvdriver-tune: cleared {} profile(s) from {}",
        cleared,
        state_path.display()
    );
    ExitCode::SUCCESS
}

fn main() -> ExitCode {
    let mut args = env::args().skip(1);
    let Some(cmd) = args.next() else {
        print_usage();
        return ExitCode::from(2);
    };
    if cmd == "-h" || cmd == "--help" {
        print_usage();
        return ExitCode::SUCCESS;
    }

    let mut state_path = None;
    let mut filter_gpu: Option<String> = None;
    let mut force = false;
    let mut dry_run = false;
    let mut hbm_only = false;

    if matches!(cmd.as_str(), "__sxm2_probe" | "__sxm2_ecc") {
        if auto_tune_disabled() {
            return ExitCode::FAILURE;
        }
        if cmd == "__sxm2_ecc" {
            return match trial::ecc_worker(args.collect()) {
                Ok(()) => ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("nvdriver-tune: HBM ECC: {e}");
                    ExitCode::FAILURE
                }
            };
        }
        return match trial::probe_worker(args.collect()) {
            Ok(metric) => {
                println!("{metric}");
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("nvdriver-tune: HBM probe: {e}");
                ExitCode::FAILURE
            }
        };
    }

    let acknowledge = cmd == "ack-hbm-recovery";
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--state-file" if !acknowledge || state_path.is_none() => {
                let Some(p) = args.next().filter(|s| !s.trim().is_empty()) else {
                    eprintln!("nvdriver-tune: --state-file requires a path");
                    return ExitCode::from(2);
                };
                state_path = Some(PathBuf::from(p));
            }
            "--gpu" if !acknowledge || filter_gpu.is_none() => {
                let Some(g) = args.next() else {
                    eprintln!("nvdriver-tune: --gpu requires a BDF or GPU ID");
                    return ExitCode::from(2);
                };
                filter_gpu = Some(normalize_bdf(&g).unwrap_or(g));
            }
            "--force" => force = true,
            "--hbm-only" => hbm_only = true,
            "--dry-run" => dry_run = true,
            "-h" | "--help" => {
                print_usage();
                return ExitCode::SUCCESS;
            }
            other => {
                eprintln!("nvdriver-tune: unknown argument: {other}");
                print_usage();
                return ExitCode::from(2);
            }
        }
    }

    if acknowledge && (force || hbm_only || matches!(filter_gpu.as_deref(), None | Some("all"))) {
        eprintln!("nvdriver-tune: use ack-hbm-recovery --gpu BDF|ID without --force or --hbm-only");
        return ExitCode::from(2);
    }
    if (hbm_only && (cmd != "calibrate" || filter_gpu.is_none()))
        || (!hbm_only && filter_gpu.as_deref() == Some("all"))
    {
        eprintln!("nvdriver-tune: use calibrate --hbm-only --gpu BDF|ID|all");
        return ExitCode::from(2);
    }
    if auto_tune_disabled()
        && (acknowledge || matches!(cmd.as_str(), "apply" | "calibrate" | "watch" | "verify"))
    {
        eprintln!("nvdriver-tune: disabled via NVDRIVER_AUTO_TUNE=0");
        if cmd == "verify" || acknowledge {
            return ExitCode::FAILURE;
        }
        return ExitCode::SUCCESS;
    }

    let mode = match ClockMode::detect(Path::new(SYSFS_PARAMS_DIR)) {
        Ok(mode) => mode,
        Err(e) => {
            eprintln!("nvdriver-tune: cannot identify clock owner: {e}");
            return ExitCode::FAILURE;
        }
    };
    let state_path = state_path.unwrap_or_else(|| match env::var_os("NVDRIVER_TUNE_STATE") {
        Some(path) if path.to_str().is_none() => PathBuf::from(path),
        value => default_state_path_from(value.as_deref().and_then(|v| v.to_str()), mode),
    });
    if (hbm_only || acknowledge) && mode != ClockMode::Sxm2Rail {
        eprintln!("nvdriver-tune: HBM trials and recovery require Native PMGR");
        return ExitCode::FAILURE;
    }
    if acknowledge {
        let target = filter_gpu.as_deref().expect("validated recovery target");
        return match trial::acknowledge_hbm(&mut LinuxBackend::new(dry_run), &state_path, target) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("nvdriver-tune: HBM recovery not acknowledged: {e}");
                ExitCode::FAILURE
            }
        };
    }
    if cmd == "verify" && (filter_gpu.is_none() || force) {
        eprintln!("nvdriver-tune: verify requires --gpu BDF|ID and rejects --force");
        return ExitCode::from(2);
    }
    let _session = if !dry_run
        && mode == ClockMode::Sxm2Rail
        && matches!(cmd.as_str(), "apply" | "calibrate")
    {
        match StateLock::rail_session() {
            Ok(session) => Some(session),
            Err(e) => {
                eprintln!("nvdriver-tune: cannot acquire exclusive Rail session (stop watch before applying clocks): {e}");
                return ExitCode::FAILURE;
            }
        }
    } else {
        None
    };
    if hbm_only {
        let target = filter_gpu.as_deref().expect("validated HBM target");
        return match trial::calibrate(&mut LinuxBackend::new(dry_run), &state_path, target, force) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("nvdriver-tune: HBM calibration stopped: {e}");
                ExitCode::FAILURE
            }
        };
    }
    let _locks = if !dry_run && matches!(cmd.as_str(), "verify" | "reset" | "apply" | "calibrate") {
        let locks = if cmd == "verify" {
            nvdriver_tune::calibrate::lock_verification(&state_path, mode)
        } else {
            let reset_gpu = if cmd == "reset" {
                filter_gpu.as_deref()
            } else {
                None
            };
            nvdriver_tune::calibrate::lock_takeover(&state_path, mode, reset_gpu)
        };
        match locks {
            Ok(locks) => Some(locks),
            Err(e) => {
                eprintln!("nvdriver-tune: lock failed: {e}");
                return ExitCode::FAILURE;
            }
        }
    } else {
        None
    };
    match cmd.as_str() {
        "status" => cmd_status(&state_path, mode, filter_gpu.as_deref()),
        "verify" => {
            let target = filter_gpu.as_deref().expect("validated verify target");
            let result = verify_current(&mut LinuxBackend::new(dry_run), target, dry_run);
            match result {
                Ok(()) => ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("nvdriver-tune: verify failed: {e}");
                    ExitCode::FAILURE
                }
            }
        }
        "reset" => cmd_reset(&state_path, filter_gpu.as_deref(), dry_run),
        "apply" => {
            let Some(mut store) = load_store(&state_path) else {
                return ExitCode::FAILURE;
            };
            let mut backend = LinuxBackend::new(dry_run);
            let persist_path = (!dry_run).then_some(state_path.as_path());
            match reconcile_and_apply_filtered(
                &mut backend,
                &mut store,
                persist_path,
                filter_gpu.as_deref(),
            ) {
                Ok(rep) => {
                    eprintln!(
                        "nvdriver-tune: applied profiles for {} GPU(s) (reconciled {} crash breadcrumb(s))",
                        rep.applied_gpus, rep.reconciled_crashes
                    );
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("nvdriver-tune: apply failed: {e}");
                    ExitCode::FAILURE
                }
            }
        }
        "calibrate" => {
            let Some(mut store) = load_store(&state_path) else {
                return ExitCode::FAILURE;
            };
            let mut backend = LinuxBackend::new(dry_run);
            let persist_path = (!dry_run).then_some(state_path.as_path());
            match calibrate_gpus(
                &mut backend,
                &mut store,
                persist_path,
                filter_gpu.as_deref(),
                force,
            ) {
                Ok(rep) => {
                    if rep.skipped_locked > 0 {
                        eprintln!("nvdriver-tune: {} SXM2 GPU(s) skipped: boot HBM and locked GPC or pending HBM recovery", rep.skipped_locked);
                    }
                    eprintln!(
                        "nvdriver-tune: calibrated {} GPU(s), skipped {} busy, reconciled {} crash(es)",
                        rep.calibrated_gpus, rep.skipped_busy, rep.reconciled_crashes
                    );
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("nvdriver-tune: calibrate failed: {e}");
                    ExitCode::FAILURE
                }
            }
        }
        "watch" => match watch_in_mode(&state_path, dry_run, filter_gpu.as_deref(), mode) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("nvdriver-tune: watch failed: {e}");
                ExitCode::FAILURE
            }
        },
        other => {
            eprintln!("nvdriver-tune: unknown command: {other}");
            print_usage();
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_or_whitespace_env_delegates_to_saved_policy_file() {
        let policy = std::env::temp_dir().join(format!(
            "nvdriver_tune_policy_test_{}.conf",
            std::process::id()
        ));
        fs::write(&policy, "NVDRIVER_AUTO_TUNE=0\n").unwrap();

        assert!(auto_tune_disabled_with(None, &policy));
        assert!(auto_tune_disabled_with(Some(""), &policy));
        assert!(auto_tune_disabled_with(Some("   "), &policy));
        assert!(!auto_tune_disabled_with(Some("1"), &policy));
        assert!(auto_tune_disabled_with(Some("0"), &policy));

        fs::write(&policy, "NVDRIVER_AUTO_TUNE=1\n").unwrap();
        assert!(!auto_tune_disabled_with(Some(""), &policy));
        assert!(auto_tune_disabled_with(Some("false"), &policy));

        let _ = fs::remove_file(&policy);
    }

    #[test]
    fn empty_or_whitespace_state_env_falls_back_to_default() {
        for (mode, default) in [
            (ClockMode::Standard, DEFAULT_STATE_PATH),
            (ClockMode::Sxm2Rail, SXM2_STATE_PATH),
        ] {
            for value in [None, Some(""), Some("   \t ")] {
                assert_eq!(default_state_path_from(value, mode), Path::new(default));
            }
            assert_eq!(
                default_state_path_from(Some("/tmp/custom-tune.state"), mode),
                PathBuf::from("/tmp/custom-tune.state")
            );
        }
    }
}
