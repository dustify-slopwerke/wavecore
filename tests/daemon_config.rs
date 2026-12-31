//! CLI smoke tests for `live daemon --example` and configuration errors.
//!
//! These run before any audio device is opened, so they need no hardware.

use std::process::Command;

#[test]
fn daemon_prints_a_parseable_example_config() {
    let output = Command::new(env!("CARGO_BIN_EXE_live"))
        .args(["daemon", "--example"])
        .output()
        .expect("running live daemon --example");
    assert!(
        output.status.success(),
        "daemon --example failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let text = String::from_utf8_lossy(&output.stdout);
    assert!(text.contains("[kiss]"));
    assert!(text.contains("[agw]"));
    assert!(text.contains("[multimode]"));
    // The printed example must round-trip through the real config loader.
    wavecore::daemon::DaemonConfig::from_toml(&text).expect("printed example is valid");
}

#[test]
fn daemon_check_validates_without_opening_audio() {
    let path = std::env::temp_dir().join(format!("ax25d_check_{}.toml", std::process::id()));
    std::fs::write(
        &path,
        r#"
        [kiss]
        enabled = false
        [agw]
        enabled = false
        [netrom]
        enabled = true
        node_call = "N0CALL-7"
        neighbours = ["W1AW:192"]
        "#,
    )
    .expect("writing config");
    let output = Command::new(env!("CARGO_BIN_EXE_live"))
        .args(["daemon", "--config", path.to_str().unwrap(), "--check"])
        .output()
        .expect("running live daemon --check");
    let _ = std::fs::remove_file(&path);

    assert!(
        output.status.success(),
        "daemon --check failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let text = String::from_utf8_lossy(&output.stdout);
    assert!(text.contains("configuration OK"), "{text}");
    assert!(text.contains("NET/ROM N0CALL-7"), "{text}");
    assert!(text.contains("1 neighbour(s)"), "{text}");
}

#[test]
fn daemon_check_rejects_netrom_without_a_callsign() {
    let path = std::env::temp_dir().join(format!("ax25d_nr_{}.toml", std::process::id()));
    std::fs::write(
        &path,
        "[kiss]\nenabled = false\n[agw]\nenabled = false\n[netrom]\nenabled = true\n",
    )
    .expect("writing config");
    let output = Command::new(env!("CARGO_BIN_EXE_live"))
        .args(["daemon", "--config", path.to_str().unwrap(), "--check"])
        .output()
        .expect("running live daemon --check with a bad NET/ROM config");
    let _ = std::fs::remove_file(&path);

    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("node_call"));
}

#[test]
fn daemon_reports_an_invalid_config_before_opening_audio() {
    let path = std::env::temp_dir().join(format!("ax25d_bad_{}.toml", std::process::id()));
    std::fs::write(&path, "[kiss]\nenabled = false\n[agw]\nenabled = false\n")
        .expect("writing bad config");
    let output = Command::new(env!("CARGO_BIN_EXE_live"))
        .args(["daemon", "--config", path.to_str().unwrap()])
        .output()
        .expect("running live daemon with a bad config");
    let _ = std::fs::remove_file(&path);

    assert!(!output.status.success(), "bad config must fail");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("at least one"),
        "unexpected stderr: {stderr}"
    );
}

#[test]
fn daemon_check_accepts_a_multimode_only_config() {
    let path = std::env::temp_dir().join(format!("ax25d_mm_{}.toml", std::process::id()));
    std::fs::write(
        &path,
        r#"
        [kiss]
        enabled = false
        [agw]
        enabled = false
        [multimode]
        enabled = true
        mode = "dv"
        dv_modes = ["dmr", "p25"]
        phases = 4
        window_s = 2.0
        hop_s = 0.5
        squelch_auto = true
        stats = true
        voice_out = "decoded.wav"
        "#,
    )
    .expect("writing config");
    let output = Command::new(env!("CARGO_BIN_EXE_live"))
        .args(["daemon", "--config", path.to_str().unwrap(), "--check"])
        .output()
        .expect("running live daemon --check");
    let _ = std::fs::remove_file(&path);

    assert!(
        output.status.success(),
        "daemon --check failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let text = String::from_utf8_lossy(&output.stdout);
    assert!(text.contains("MULTIMODE DV"), "{text}");
}

#[test]
fn daemon_rejects_invalid_multimode_values() {
    for (section, expected) in [
        ("enabled = true\nphases = 0", "phases"),
        ("enabled = true\npocsag_bauds = [9600]", "unsupported rate"),
        (
            "enabled = true\nsquelch_auto = true\nsquelch_dbfs = -40.0",
            "mutually exclusive",
        ),
        ("voice_out = \"voice.wav\"", "requires enabled"),
        ("output = \"events.log\"", "requires enabled"),
    ] {
        let path = std::env::temp_dir().join(format!("ax25d_mmbad_{}.toml", std::process::id()));
        std::fs::write(
            &path,
            format!(
                "[kiss]\nenabled = false\n[agw]\nenabled = false\n\
                 [netrom]\nenabled = true\nnode_call = \"N0CALL-7\"\n\
                 [multimode]\n{section}\n"
            ),
        )
        .expect("writing config");
        let output = Command::new(env!("CARGO_BIN_EXE_live"))
            .args(["daemon", "--config", path.to_str().unwrap(), "--check"])
            .output()
            .expect("running live daemon --check");
        let _ = std::fs::remove_file(&path);
        assert!(!output.status.success(), "config should be rejected");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains("[multimode]") && stderr.contains(expected),
            "unexpected stderr: {stderr}"
        );
    }
}

#[test]
fn digipeat_check_validates_without_opening_audio() {
    let output = Command::new(env!("CARGO_BIN_EXE_live"))
        .args([
            "digipeat",
            "--callsign",
            "N0CALL-1",
            "--alias",
            "WIDE1-1,RELAY",
            "--wide",
            "WIDE",
            "--dedupe",
            "15",
            "--preempt",
            "--check",
        ])
        .output()
        .expect("running live digipeat --check");
    assert!(
        output.status.success(),
        "digipeat --check failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("digipeater OK: N0CALL-1"), "{stdout}");
    assert!(stdout.contains("2 alias(es)"), "{stdout}");
    assert!(stdout.contains("1 wide prefix(es)"), "{stdout}");
    assert!(stdout.contains("dedupe 15s"), "{stdout}");
    assert!(stdout.contains("preempt true"), "{stdout}");

    let bad = Command::new(env!("CARGO_BIN_EXE_live"))
        .args(["digipeat", "--callsign", "bad call", "--check"])
        .output()
        .expect("running live digipeat with bad callsign");
    assert!(!bad.status.success());
    let stderr = String::from_utf8_lossy(&bad.stderr);
    assert!(stderr.contains("callsign"), "{stderr}");
}

#[test]
fn daemon_check_accepts_aprs_is_only_config() {
    let path = std::env::temp_dir().join(format!("ax25d_aprsis_{}.toml", std::process::id()));
    std::fs::write(
        &path,
        r#"
        [kiss]
        enabled = false
        [agw]
        enabled = false
        [aprs_is]
        enabled = true
        server = "127.0.0.1:14580"
        callsign = "N0CALL-9"
        passcode = 12345
        filter = "t/m"
        "#,
    )
    .expect("writing config");
    let output = Command::new(env!("CARGO_BIN_EXE_live"))
        .args(["daemon", "--config", path.to_str().unwrap(), "--check"])
        .output()
        .expect("running live daemon --check");
    let _ = std::fs::remove_file(&path);
    assert!(
        output.status.success(),
        "daemon --check failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let text = String::from_utf8_lossy(&output.stdout);
    assert!(text.contains("configuration OK"), "{text}");
    assert!(
        text.contains("APRS-IS N0CALL-9 via 127.0.0.1:14580"),
        "{text}"
    );
}

#[test]
fn aprs_passcode_cli_computes_the_standard_hash() {
    let output = Command::new(env!("CARGO_BIN_EXE_live"))
        .args(["aprs-passcode", "N0CALL-9"])
        .output()
        .expect("running live aprs-passcode");
    assert!(
        output.status.success(),
        "aprs-passcode failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&output.stdout).trim(), "13023");

    let bad = Command::new(env!("CARGO_BIN_EXE_live"))
        .args(["aprs-passcode", "bad call"])
        .output()
        .expect("running live aprs-passcode with bad callsign");
    assert!(!bad.status.success());
}

#[test]
fn beacon_check_validates_without_opening_audio() {
    let output = Command::new(env!("CARGO_BIN_EXE_live"))
        .args([
            "beacon",
            "--source",
            "N0CALL-9",
            "--latitude",
            "43.0771",
            "--longitude",
            "-79.0757",
            "--path",
            "WIDE1-1,WIDE2-1",
            "--symbol",
            "/>",
            "--comment",
            "test beacon",
            "--every",
            "300",
            "--check",
        ])
        .output()
        .expect("running live beacon --check");
    assert!(
        output.status.success(),
        "beacon --check failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("beacon OK: N0CALL-9 -> APRS"), "{stdout}");
    assert!(
        stdout.contains("!4304.63N/07904.54W>test beacon"),
        "{stdout}"
    );
    assert!(stdout.contains("every 300s"), "{stdout}");

    let bad = Command::new(env!("CARGO_BIN_EXE_live"))
        .args([
            "beacon",
            "--source",
            "N0CALL-9",
            "--latitude",
            "91.0",
            "--longitude",
            "0.0",
            "--check",
        ])
        .output()
        .expect("running live beacon with bad latitude");
    assert!(!bad.status.success());
    let stderr = String::from_utf8_lossy(&bad.stderr);
    assert!(stderr.contains("latitude"), "{stderr}");
}

#[test]
fn beacon_check_supports_status_reports() {
    let output = Command::new(env!("CARGO_BIN_EXE_live"))
        .args([
            "beacon",
            "--kind",
            "status",
            "--source",
            "N0CALL-9",
            "--comment",
            "Monitoring 144.390 FM",
            "--check",
        ])
        .output()
        .expect("running live beacon status --check");
    assert!(
        output.status.success(),
        "beacon status --check failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("beacon OK: N0CALL-9 -> APRS"), "{stdout}");
    assert!(stdout.contains(">Monitoring 144.390 FM"), "{stdout}");

    let empty = Command::new(env!("CARGO_BIN_EXE_live"))
        .args([
            "beacon", "--kind", "status", "--source", "N0CALL-9", "--check",
        ])
        .output()
        .expect("running live beacon status without comment");
    assert!(!empty.status.success());
    assert!(String::from_utf8_lossy(&empty.stderr).contains("comment"));
}

#[test]
fn aprs_is_check_command_validates_without_opening_audio() {
    let output = Command::new(env!("CARGO_BIN_EXE_live"))
        .args([
            "aprs-is",
            "--callsign",
            "N0CALL-9",
            "--server",
            "127.0.0.1:14580",
            "--passcode",
            "12345",
            "--filter",
            "t/m",
            "--dedupe",
            "45",
            "--gate-messages",
            "--gate-heard",
            "900",
            "--check",
        ])
        .output()
        .expect("running live aprs-is --check");
    assert!(
        output.status.success(),
        "aprs-is --check failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        stdout.contains("aprs-is OK: N0CALL-9 via 127.0.0.1:14580"),
        "{stdout}"
    );
    assert!(stdout.contains("passcode 12345"), "{stdout}");
    assert!(stdout.contains("dedupe 45s"), "{stdout}");
    assert!(stdout.contains("filter \"t/m\""), "{stdout}");
    assert!(stdout.contains("gate messages true"), "{stdout}");
    assert!(stdout.contains("gate heard 900s"), "{stdout}");

    let bad = Command::new(env!("CARGO_BIN_EXE_live"))
        .args(["aprs-is", "--callsign", "bad call", "--check"])
        .output()
        .expect("running live aprs-is with bad callsign");
    assert!(!bad.status.success());
    assert!(String::from_utf8_lossy(&bad.stderr).contains("callsign"));
}

#[test]
fn beacon_check_supports_object_reports() {
    let output = Command::new(env!("CARGO_BIN_EXE_live"))
        .args([
            "beacon",
            "--kind",
            "object",
            "--source",
            "N0CALL-9",
            "--object-name",
            "TEST OBJ",
            "--latitude",
            "43.0771",
            "--longitude",
            "-79.0757",
            "--comment",
            "Test object",
            "--check",
        ])
        .output()
        .expect("running live beacon object --check");
    assert!(
        output.status.success(),
        "beacon object --check failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("beacon OK: N0CALL-9 -> APRS"), "{stdout}");
    assert!(stdout.contains(";TEST OBJ *"), "{stdout}");
    assert!(
        stdout.contains("4304.63N/07904.54W>Test object"),
        "{stdout}"
    );

    let killed = Command::new(env!("CARGO_BIN_EXE_live"))
        .args([
            "beacon",
            "--kind",
            "object",
            "--source",
            "N0CALL-9",
            "--object-name",
            "TEST OBJ",
            "--object-killed",
            "--comment",
            "Test object",
            "--check",
        ])
        .output()
        .expect("running live beacon killed object --check");
    assert!(killed.status.success());
    assert!(String::from_utf8_lossy(&killed.stdout).contains(";TEST OBJ _"));
}

#[test]
fn live_capture_rejects_invalid_callsign_filter_before_opening_audio() {
    let output = Command::new(env!("CARGO_BIN_EXE_live"))
        .args(["capture", "--from", "bad call"])
        .output()
        .expect("running live capture with bad filter");
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("not a valid callsign"), "{stderr}");
    let empty = Command::new(env!("CARGO_BIN_EXE_live"))
        .args(["capture", "--via", " "])
        .output()
        .expect("running live capture with empty via filter");
    assert!(!empty.status.success());
    assert!(String::from_utf8_lossy(&empty.stderr).contains("requires a callsign"));
}
