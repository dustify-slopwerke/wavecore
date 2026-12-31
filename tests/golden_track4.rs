//! Golden regression test on real off-air audio: Track 4 (drive test),
//! 4.0-13.0 s.

mod common;

#[test]
#[ignore = "optional real-audio slice; see tests/data/README.md"]
fn golden_track4_slice() {
    common::assert_golden(
        "track4_4-13s.wav",
        &[
            r#"WA8LMF>STPYQS,WIDE2-2:'.]g!*u>/]"6X}<0x0d>"#,
            r#"WA8LMF>STPYQP,WIDE2-2:'.]O!+<0x1f>>/]"6N}<0x0d>"#,
        ],
    );
}
