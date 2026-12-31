//! Smoke test for `live doctor`: it must report every section without
//! requiring hardware or opening an audio stream.

use std::process::Command;

#[test]
fn doctor_reports_the_environment_as_json() {
    let output = Command::new(env!("CARGO_BIN_EXE_live"))
        .args(["doctor", "--json"])
        .output()
        .expect("running live doctor");
    assert!(
        output.status.success(),
        "doctor failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("doctor emits JSON");
    assert!(report["audio"].is_object(), "{report}");
    assert!(
        report["audio"]["default_input"].is_null() || report["audio"]["default_input"].is_string()
    );
    assert!(report["ptt"]["serial"].is_array(), "{report}");
    assert!(report["ptt"]["hidraw"].is_array(), "{report}");
    assert!(report["codecs"]["mbelib"].is_string(), "{report}");
    assert!(report["codecs"]["libcodec2"].is_string(), "{report}");
    assert!(report["assets"]["test_cd"].is_boolean(), "{report}");
    assert!(report["assets"]["offair_wavs"].is_u64(), "{report}");
}
