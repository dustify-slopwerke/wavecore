//! Opt-in checks against real off-air recordings.
//!
//! Run `python3 scripts/offair_check.py` first: it downloads seven pinned
//! dsd-neo IQ fixtures into `target/offair/` and converts them to
//! discriminator WAV.  Then:
//!
//! ```text
//! cargo test --test offair -- --ignored
//! ```
//!
//! These fixtures are not vendored; see the script for provenance.

use std::path::Path;

use wavecore::audio::read_audio;
use wavecore::dv::{DvConfig, DvMode, DvState, decode_dv, decode_dv_with_state};

fn decode(path: &Path, mode: DvMode) -> Vec<wavecore::dv::DvFrame> {
    let audio = read_audio(path).expect("read off-air WAV");
    let samples = audio.to_mono(None).expect("mono");
    let cfg = DvConfig {
        phases: 8,
        include_invalid: false,
        modes: vec![mode],
        p25p2_seed: None,
    };
    decode_dv(&samples, f64::from(audio.sample_rate), &cfg)
}

#[test]
#[ignore = "run scripts/offair_check.py first; uses downloaded fixtures"]
fn offair_dmr_m17_nxdn_p25_decode() {
    let dmr_path = Path::new("target/offair/dmr_voice.wav");
    let m17_path = Path::new("target/offair/m17_lsf_offair.wav");
    let ysf_path = Path::new("target/offair/ysf.wav");
    if !dmr_path.exists() || !m17_path.exists() || !ysf_path.exists() {
        eprintln!("skipping: run `python3 scripts/offair_check.py` first");
        return;
    }

    let dmr = decode(dmr_path, DvMode::Dmr);
    assert!(dmr.len() >= 20, "DMR: {} frames", dmr.len());
    assert!(
        dmr.iter().any(|frame| frame.frame_type.contains("voice")),
        "DMR: no voice bursts"
    );
    let slots: Vec<u8> = dmr.iter().filter_map(|frame| frame.metadata.slot).collect();
    assert!(
        slots.contains(&1) && slots.contains(&2),
        "DMR slots {slots:?}"
    );

    let m17 = decode(m17_path, DvMode::M17);
    let lsf = m17
        .iter()
        .find(|frame| frame.frame_type.starts_with("LSF"))
        .expect("M17 LSF");
    assert_eq!(lsf.metadata.source.as_deref(), Some("LLAC0N"));
    assert_eq!(lsf.metadata.destination.as_deref(), Some("@ALL"));
    let stream = m17
        .iter()
        .find(|frame| frame.frame_type.starts_with("stream voice"))
        .expect("M17 voice stream");
    assert_eq!(stream.payload.len(), 16);

    let ysf = decode(ysf_path, DvMode::Fusion);
    assert!(ysf.len() >= 5, "Fusion: {} frames", ysf.len());
    assert!(
        ysf.iter()
            .any(|frame| frame.frame_type.starts_with("communications")),
        "Fusion: no communications frames"
    );

    let p25_path = Path::new("target/offair/p25p1_c4fm_vc.wav");
    if !p25_path.exists() {
        eprintln!("skipping P25: run `python3 scripts/offair_check.py` first");
        return;
    }
    let p25 = decode(p25_path, DvMode::P25Phase1);
    assert!(
        p25.iter()
            .any(|frame| frame.frame_type.starts_with("header")),
        "P25: no HDU"
    );
    let ldu1 = p25
        .iter()
        .find(|frame| frame.frame_type.starts_with("LDU1"))
        .expect("P25 LDU1");
    assert_eq!(ldu1.metadata.nac, Some(0x293));
    assert_eq!(ldu1.metadata.source_id, Some(1));
    assert_eq!(ldu1.metadata.talkgroup, Some(1));
    assert!(
        p25.iter().any(|frame| frame.frame_type.starts_with("LDU2")),
        "P25: no LDU2"
    );

    let nxdn_path = Path::new("target/offair/nxdn96.wav");
    if !nxdn_path.exists() {
        eprintln!("skipping NXDN: run `python3 scripts/offair_check.py` first");
        return;
    }
    let nxdn = decode(nxdn_path, DvMode::Nxdn);
    let vcall = nxdn
        .iter()
        .find(|frame| frame.frame_type.starts_with("VCALL"))
        .expect("NXDN VCALL");
    assert_eq!(vcall.metadata.source_id, Some(2));
    let sacch = nxdn
        .iter()
        .find(|frame| frame.frame_type.contains("RAN="))
        .expect("NXDN SACCH");
    assert_eq!(sacch.metadata.ran, Some(0));

    let nxdn48_path = Path::new("target/offair/nxdn48.wav");
    if !nxdn48_path.exists() {
        eprintln!("skipping NXDN 4800: run `python3 scripts/offair_check.py` first");
        return;
    }
    let mut nxdn48 = decode(nxdn48_path, DvMode::Nxdn);
    assert!(nxdn48.len() >= 10, "NXDN 4800: {} frames", nxdn48.len());
    assert!(
        nxdn48.iter().any(|frame| frame.metadata.ran == Some(1)),
        "NXDN 4800: no RAN 1"
    );
    nxdn48.sort_by(|a, b| a.time_s.total_cmp(&b.time_s));
    assert!(
        (0.5..=1.5).contains(&nxdn48[0].time_s),
        "NXDN 4800 first frame at {} s",
        nxdn48[0].time_s
    );

    let dpmr_path = Path::new("target/offair/dpmr.wav");
    if dpmr_path.exists() {
        let dpmr = decode(dpmr_path, DvMode::Dpmr);
        let headers: Vec<_> = dpmr
            .iter()
            .filter(|frame| frame.frame_type.starts_with("header"))
            .collect();
        // The fixture's key-up is nine Communications_Start headers from and
        // to air interface ID 0x57FFFF, eight of them powersave wake-ups.
        assert!(headers.len() >= 9, "dPMR: {} headers", headers.len());
        assert!(
            headers
                .iter()
                .any(|frame| frame.metadata.destination_id == Some(0x57FFFF)),
            "dPMR: called ID 0x57FFFF not decoded"
        );
        let voices: Vec<_> = dpmr
            .iter()
            .filter(|frame| frame.frame_type.starts_with("voice"))
            .collect();
        assert!(!voices.is_empty(), "dPMR: no voice frames");
        assert!(
            voices
                .iter()
                .all(|frame| frame.frame_type.contains("CCH OK/OK")),
            "dPMR: a voice frame has a failed CCH"
        );
        let codewords = wavecore::dv::dpmr::voice_codewords(&voices[0].payload)
            .expect("eight dPMR AMBE codewords");
        assert_eq!(codewords.len(), 8);
        // The same audio read as 4800-symbol/s DMR must produce nothing: a
        // 2400-symbol/s stream has repeated adjacent symbols, and a weak
        // DMR near-sync is not evidence on its own.
        let dmr_on_dpmr = decode(dpmr_path, DvMode::Dmr);
        assert!(
            dmr_on_dpmr.is_empty(),
            "dPMR audio produced {} DMR frames",
            dmr_on_dpmr.len()
        );
    } else {
        eprintln!("skipping dPMR: run `python3 scripts/offair_check.py` first");
    }

    let p25p2_path = Path::new("target/offair/p25p2_cc.wav");
    if p25p2_path.exists() {
        let p25p2 = decode(p25p2_path, DvMode::P25Phase2);
        let windows: Vec<_> = p25p2
            .iter()
            .filter(|frame| frame.frame_type.starts_with("window"))
            .collect();
        assert!(
            windows.len() >= 10,
            "P25 Phase 2: {} windows",
            windows.len()
        );
        let text: String = windows
            .iter()
            .map(|frame| frame.frame_type.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        for location in 0..3 {
            assert!(
                text.contains(&format!("ch0 loc{location}")),
                "P25 Phase 2: ISCH location {location} not decoded"
            );
        }
        assert!(
            text.contains("ch1 loc0"),
            "P25 Phase 2: channel 1 ISCH not decoded"
        );
        assert!(
            text.contains("SACCH") || text.contains("DATCH"),
            "P25 Phase 2: no control-channel DUIDs"
        );
        let superframe: Vec<u32> = text
            .match_indices("sf=")
            .filter_map(|(at, _)| text[at + 3..].split_whitespace().next()?.parse().ok())
            .collect();
        assert!(
            superframe.len() >= 10,
            "P25 Phase 2: {} windows report a superframe offset",
            superframe.len()
        );
        let distinct: std::collections::BTreeSet<u32> = superframe.iter().copied().collect();
        assert!(
            distinct.len() >= 3,
            "P25 Phase 2: superframe offsets do not rotate: {distinct:?}"
        );
        // The ACCH bursts are scrambled; at least one has to have enough
        // intact parity to solve for the WACN/SYSID/NAC seed without being
        // supplied, and that seed has to make the burst's own RS/CRC pass.
        assert!(
            text.contains("seed=") && text.contains("descrambled"),
            "P25 Phase 2: scrambler seed not recovered from off-air audio"
        );
        // The recovered seed descrambles real MOTOROLA/MAC control payloads
        // on the fixture: a regroup command, a group grant and an SNDCP grant.
        assert!(
            text.contains("Motorola Group Regroup Add Command sg=401 wg=[401, 401, 401]"),
            "P25 Phase 2: off-air Motorola regroup command not decoded"
        );
        assert!(
            text.contains(
                "Group Voice Channel Grant Update ch=0x80FE tg=20002 ch_b=0x3018 tg_b=20009"
            ),
            "P25 Phase 2: off-air group grant update not decoded"
        );
        assert!(
            text.contains(
                "SNDCP Data Channel Grant Explicit dso=0x00 ch=0x4048 ch_r=0xFFFF target=203825"
            ),
            "P25 Phase 2: off-air SNDCP grant not decoded"
        );
        assert!(
            windows
                .iter()
                .any(|frame| frame.metadata.talkgroup == Some(20002)),
            "P25 Phase 2: grant talkgroup not attached to the window metadata"
        );
        assert!(
            windows
                .iter()
                .any(|frame| frame.metadata.channel == Some(0x4048)),
            "P25 Phase 2: grant channel not attached to the window metadata"
        );
        // The noisy capture needs soft sync: some windows must survive.
        let noisy_path = Path::new("target/offair/p25p2_cc_noisy.wav");
        if noisy_path.exists() {
            let noisy = decode(noisy_path, DvMode::P25Phase2);
            assert!(
                noisy
                    .iter()
                    .filter(|f| f.frame_type.starts_with("window"))
                    .count()
                    >= 2,
                "P25 Phase 2 noisy: {} windows",
                noisy.len()
            );
            // Its own ACCH bursts are too damaged to solve for the seed, but
            // once the clean capture has revealed it, the streaming state
            // must descramble the noisy windows too.
            let cfg = DvConfig {
                phases: 8,
                modes: vec![DvMode::P25Phase2],
                ..DvConfig::default()
            };
            let clean_audio = read_audio(p25p2_path).expect("read P25 Phase 2 WAV");
            let mut state = DvState::default();
            decode_dv_with_state(
                &clean_audio.to_mono(None).expect("mono"),
                f64::from(clean_audio.sample_rate),
                &cfg,
                &mut state,
            );
            assert!(
                state.p25p2_seed.is_some(),
                "P25 Phase 2: clean capture did not cache its seed"
            );
            let noisy_audio = read_audio(noisy_path).expect("read noisy P25 Phase 2 WAV");
            let primed = decode_dv_with_state(
                &noisy_audio.to_mono(None).expect("mono"),
                f64::from(noisy_audio.sample_rate),
                &cfg,
                &mut state,
            );
            assert!(
                primed.iter().any(|f| f.frame_type.contains("descrambled")),
                "P25 Phase 2: cached seed did not descramble the noisy capture"
            );
        }
        // Phase 1 audio is a different physical layer: no Phase 2 windows.
        if p25_path.exists() {
            let p25p2_on_p1 = decode(p25_path, DvMode::P25Phase2);
            assert!(
                p25p2_on_p1.is_empty(),
                "P25 Phase 1 audio produced {} Phase 2 windows",
                p25p2_on_p1.len()
            );
        }
    } else {
        eprintln!("skipping P25 Phase 2: run `python3 scripts/offair_check.py` first");
    }

    let nxdn48_path = Path::new("target/offair/nxdn48.wav");
    if nxdn48_path.exists() {
        // A 2400-symbol/s stream read at 4800 repeats symbols; DMR must not
        // manufacture near-sync voice bursts from it.
        assert!(decode(nxdn48_path, DvMode::Dmr).is_empty());
    }

    if wavecore::codec2::Codec2Vocoder::load().is_ok() {
        let codewords =
            wavecore::dv::m17::voice_codewords(&stream.payload).expect("two Codec 2 frames");
        let mut vocoder = wavecore::codec2::Codec2Vocoder::load().expect("libcodec2");
        let frame = vocoder.decode(&codewords[0]).expect("Codec 2 decode");
        assert_eq!(frame.len(), wavecore::codec2::SAMPLES_PER_FRAME);
    }
}
