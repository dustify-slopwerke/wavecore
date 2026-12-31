//! Golden regression test on real off-air audio: Track 1 (flat twin of
//! Track 2), 8.0-14.5 s.

mod common;

#[test]
#[ignore = "optional real-audio slice; see tests/data/README.md"]
fn golden_track1_slice() {
    common::assert_golden(
        "track1_8-14.5s.wav",
        &[
            r#"KD6FVP-2>APS224,N6EX-1,WIDE1:>152343z[224]*We know most of your faults!!!<0x0d>"#,
            r#"KD6FVP-2>APS224,N6EX-1*,WIDE1:>152343z[224]*We know most of your faults!!!<0x0d>"#,
            r#"N6XQY-12>GPSLJ,RELAY,WIDE2-2:$GPRMC,013641.06,A,3348.1607,N,11807.4631,W,34.0,090.5,231105,13.,E*73<0x0d>"#,
            r#"WA6YLB>APRX46,WA6YLB-7,W6SCE-10*:>081839z wa6ylb@theworks.com<0x0d>"#,
            r#"KC6HUR-1>S4QVYV,W6SCE-10*:'.4&l-/k/]"7q}<0x0d>"#,
            r#"N6XQY-12>GPSLJ,N6EX-4*:$GPRMC,013641.06,A,3348.1607,N,11807.4631,W,34.0,090.5,231105,13.,E*73<0x0d>"#,
        ],
    );
}
