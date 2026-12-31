//! CLI smoke tests for the `aprs` text decoder.

use std::io::Write;
use std::process::{Command, Stdio};

#[test]
fn aprs_cli_decodes_tnc2_raw_info_and_stdin() {
    let output = Command::new(env!("CARGO_BIN_EXE_aprs"))
        .args([
            "N0CALL-9>APRS,WIDE1-1*:!4903.50N/07201.75W>cli test",
            "--format",
            "json",
        ])
        .output()
        .expect("running aprs");
    assert!(
        output.status.success(),
        "aprs failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let value: serde_json::Value = serde_json::from_slice(&output.stdout).expect("JSON detail");
    assert_eq!(value["kind"], "Position");
    assert_eq!(value["position"]["symbol_code"], ">");
    assert_eq!(value["comment"], "cli test");
    assert!((value["position"]["lat"].as_f64().unwrap() - 49.058_333).abs() < 0.001);

    let output = Command::new(env!("CARGO_BIN_EXE_aprs"))
        .args([
            "!4903.50N/07201.75W>raw info",
            "--source",
            "N0CALL-9",
            "--dest",
            "APRS",
        ])
        .output()
        .expect("running aprs on raw info");
    assert!(output.status.success());
    let text = String::from_utf8_lossy(&output.stdout);
    assert!(text.starts_with("Position\t"), "{text}");
    assert!(text.contains("N0CALL-9"), "{text}");
    assert!(text.contains("raw info"), "{text}");

    let output = Command::new(env!("CARGO_BIN_EXE_aprs"))
        .args(["!4903.50N/07201.75W>pretty", "--format", "json", "--pretty"])
        .output()
        .expect("running aprs pretty JSON");
    assert!(output.status.success());
    let pretty = String::from_utf8_lossy(&output.stdout);
    assert!(pretty.contains("\n  \"kind\": \"Position\""), "{pretty}");

    let mut child = Command::new(env!("CARGO_BIN_EXE_aprs"))
        .args(["--stdin", "--format", "json"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawning aprs --stdin");
    child
        .stdin
        .take()
        .unwrap()
        .write_all(b"W1ABC>APRS::N0CALL-9 :hello{1\n!4903.50N/07201.75W>second\n")
        .unwrap();
    let output = child.wait_with_output().expect("waiting for aprs");
    assert!(output.status.success());
    let json = String::from_utf8_lossy(&output.stdout);
    let lines: Vec<serde_json::Value> = json
        .lines()
        .map(|line| serde_json::from_str(line).expect("JSON line"))
        .collect();
    assert_eq!(lines.len(), 2, "{json}");
    assert_eq!(lines[0]["kind"], "Message");
    assert_eq!(lines[0]["message"]["text"], "hello");
    assert_eq!(lines[1]["kind"], "Position");
    assert_eq!(lines[1]["comment"], "second");
}
