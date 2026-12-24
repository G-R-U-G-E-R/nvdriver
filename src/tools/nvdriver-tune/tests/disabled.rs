use std::process::Command;

#[test]
fn opted_out_verify_never_reports_a_successful_probe() {
    for (command, expected) in [("verify", false), ("calibrate", true), ("watch", true)] {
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
