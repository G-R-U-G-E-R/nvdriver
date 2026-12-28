use std::process::Command;

#[test]
fn opted_out_verify_never_reports_a_successful_probe() {
    for (command, expected) in [
        ("verify", false),
        ("ack-hbm-recovery", false),
        ("calibrate", true),
        ("watch", true),
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_nvdriver-tune"))
            .env("NVDRIVER_AUTO_TUNE", "0")
            .args([command, "--gpu", "0000:03:00.0"])
            .output()
            .unwrap();
        assert_eq!(output.status.success(), expected);
        assert!(String::from_utf8_lossy(&output.stderr).contains("disabled"));
        assert!(output.stdout.is_empty());
    }
}

#[test]
fn recovery_requires_one_explicit_target_and_never_takes_force() {
    for args in [
        &[][..],
        &["--gpu", "all"],
        &["--gpu", "01:00.0", "--force"],
        &["--gpu", "01:00.0", "--hbm-only"],
        &["--gpu", "01:00.0", "--gpu", "02:00.0"],
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_nvdriver-tune"))
            .env("NVDRIVER_AUTO_TUNE", "0")
            .arg("ack-hbm-recovery")
            .args(args)
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(2));
    }
}
