//! End-to-end tests for the multimode (pager, ACARS and digital voice)
//! decoders.  Signals are synthesized at the library's public encoder
//! boundaries, resampled to audio, and fed through the same public entry
//! points an application would use.

use wavecore::acars::{AcarsConfig, decode_acars, encode_message as acars_encode};
use wavecore::dv::{DvConfig, DvMode, decode_dv};
use wavecore::pocsag::{
    PocsagBaud, PocsagConfig, batch_bits, decode_pocsag, encode_address_codeword,
    encode_message_codeword,
};

const SAMPLE_RATE: f64 = 48_000.0;

fn hold(symbols: &[f32], sample_rate: f64, symbol_rate: f64) -> Vec<f32> {
    let sps = (sample_rate / symbol_rate).round() as usize;
    let mut out = Vec::with_capacity(symbols.len() * sps);
    for &s in symbols {
        out.extend(std::iter::repeat_n(s, sps));
    }
    out
}

fn decode_mode_rate(mode: DvMode, symbols: &[f32], symbol_rate: f64) -> Vec<wavecore::dv::DvFrame> {
    let samples = hold(symbols, SAMPLE_RATE, symbol_rate);
    let cfg = DvConfig {
        phases: 8,
        include_invalid: false,
        modes: vec![mode],
        p25p2_seed: None,
    };
    decode_dv(&samples, SAMPLE_RATE, &cfg)
}

fn decode_mode(mode: DvMode, symbols: &[f32]) -> Vec<wavecore::dv::DvFrame> {
    decode_mode_rate(mode, symbols, 4800.0)
}

#[test]
fn m17_lsf_end_to_end() {
    let symbols = wavecore::dv::m17::encode_lsf_frame("N0CALL", "W1AW", [0x00, 0x01]);
    let frames = decode_mode(DvMode::M17, &symbols);
    let frame = frames
        .iter()
        .find(|f| f.metadata.source.as_deref() == Some("W1AW"))
        .expect("M17 LSF not decoded");
    assert_eq!(frame.metadata.destination.as_deref(), Some("N0CALL"));
}

#[test]
fn system_fusion_header_end_to_end() {
    let symbols = wavecore::dv::fusion::encode_header_frame("W1AW", "N0CALL", 12);
    let frames = decode_mode(DvMode::Fusion, &symbols);
    let frame = frames
        .iter()
        .find(|f| f.metadata.source.as_deref() == Some("N0CALL"))
        .expect("Fusion header not decoded");
    assert_eq!(frame.metadata.destination.as_deref(), Some("W1AW"));
    assert_eq!(frame.metadata.dg_id, Some(12));
}

#[test]
fn dstar_header_end_to_end() {
    let symbols = wavecore::dv::dstar::encode_header_frame("W1AW", "K6RPT", "N6RPT", "N0CALL");
    let frames = decode_mode(DvMode::DStar, &symbols);
    let frame = frames
        .iter()
        .find(|f| f.metadata.source.as_deref() == Some("N0CALL"))
        .expect("D-STAR header not decoded");
    assert_eq!(frame.metadata.destination.as_deref(), Some("W1AW"));
}

#[test]
fn dmr_voice_lc_end_to_end() {
    let symbols = wavecore::dv::dmr::encode_voice_lc_burst(0x654321, 0x123456, true);
    let frames = decode_mode(DvMode::Dmr, &symbols);
    let frame = frames
        .iter()
        .find(|f| f.metadata.source_id == Some(0x654321))
        .expect("DMR LC not decoded");
    assert_eq!(frame.metadata.talkgroup, Some(0x123456));
}

fn run_voice_out(symbols: &[f32], dv_mode: &str, tag: &str) -> Option<(u32, u32)> {
    let samples = hold(symbols, SAMPLE_RATE, 4800.0);
    let dir = std::env::temp_dir().join(format!("wavecore-{tag}-voice-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let input = dir.join("in.wav");
    let output = dir.join("out.wav");

    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: SAMPLE_RATE as u32,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(&input, spec).unwrap();
    for sample in &samples {
        writer
            .write_sample((sample.clamp(-3.0, 3.0) / 3.0 * 32767.0) as i16)
            .unwrap();
    }
    writer.finalize().unwrap();

    let status = std::process::Command::new(env!("CARGO_BIN_EXE_multimode"))
        .args([
            "--mode",
            "dv",
            "--dv-mode",
            dv_mode,
            "--quiet",
            "--voice-out",
        ])
        .arg(&output)
        .arg(&input)
        .status()
        .expect("run multimode");
    assert!(status.success(), "multimode exited with {status}");

    let reader = hound::WavReader::open(&output).expect("voice-out WAV");
    let result = (reader.spec().sample_rate, reader.len());
    let _ = std::fs::remove_dir_all(&dir);
    Some(result)
}

#[test]
fn dstar_voice_out_writes_wav() {
    if wavecore::vocoder::MbelibVocoder::load().is_err() {
        eprintln!("skipping: system mbelib not available");
        return;
    }
    let mut symbols = wavecore::dv::dstar::encode_header_frame("W1AW", "K6RPT", "N6RPT", "N0CALL");
    let mut payload = [0u8; 12];
    for (i, byte) in payload.iter_mut().enumerate() {
        *byte = (i as u8) * 11 + 3;
    }
    symbols.extend(wavecore::dv::dstar::encode_dv_frame(&payload));
    let Some((rate, samples)) = run_voice_out(&symbols, "dstar", "dstar") else {
        return;
    };
    assert_eq!(rate, 8000);
    assert!(samples > 0, "no voice frames synthesized");
}

#[test]
fn p25_voice_out_writes_wav() {
    if wavecore::vocoder::MbelibVocoder::load().is_err() {
        eprintln!("skipping: system mbelib not available");
        return;
    }
    let mut voice = [[false; 144]; 9];
    for (frame, codeword) in voice.iter_mut().enumerate() {
        for (bit, slot) in codeword.iter_mut().enumerate() {
            *slot = (frame * 5 + bit) % 4 == 0;
        }
    }
    let lcw = [0u8; 9]; // LCO 0, zero addresses
    let symbols = wavecore::dv::p25::encode_ldu1_voice(0x123, &lcw, &voice);
    let Some((rate, samples)) = run_voice_out(&symbols, "p25", "p25") else {
        return;
    };
    assert_eq!(rate, 8000);
    assert!(samples > 0, "no voice frames synthesized");
}

#[test]
fn fusion_vd2_voice_out_writes_wav() {
    if wavecore::vocoder::MbelibVocoder::load().is_err() {
        eprintln!("skipping: system mbelib not available");
        return;
    }
    let mut codewords = [[false; 49]; 5];
    for (section, codeword) in codewords.iter_mut().enumerate() {
        for (bit, slot) in codeword.iter_mut().enumerate() {
            *slot = (section * 7 + bit) % 3 == 0;
        }
    }
    let symbols = wavecore::dv::fusion::encode_voice_frame_vd2(0x12, &codewords);
    let Some((rate, samples)) = run_voice_out(&symbols, "fusion", "fusion-vd2") else {
        return;
    };
    assert_eq!(rate, 8000);
    assert!(samples > 0, "no voice frames synthesized");
}

#[test]
fn m17_voice_data_out_writes_wav() {
    if wavecore::codec2::Codec2Vocoder::load_1600().is_err() {
        eprintln!("skipping: libcodec2 1600 mode not available");
        return;
    }
    let payload: [u8; 16] = std::array::from_fn(|i| (i as u8) * 5 + 1);
    let mut symbols = wavecore::dv::m17::encode_lsf_frame("N0CALL", "W1AW", [0x00, 0x07]);
    symbols.extend(wavecore::dv::m17::encode_stream_frame(1, &payload));
    let Some((rate, samples)) = run_voice_out(&symbols, "m17", "m17-vd") else {
        return;
    };
    assert_eq!(rate, 8000);
    assert!(samples > 0, "no Codec 2 1600 voice synthesized");
}

#[test]
fn m17_voice_out_writes_wav() {
    if wavecore::codec2::Codec2Vocoder::load().is_err() {
        eprintln!("skipping: system libcodec2 not available");
        return;
    }
    let payload: [u8; 16] = std::array::from_fn(|i| (i as u8) * 5 + 1);
    let mut symbols = wavecore::dv::m17::encode_lsf_frame("N0CALL", "W1AW", [0x00, 0x05]);
    symbols.extend(wavecore::dv::m17::encode_stream_frame(1, &payload));
    let Some((rate, samples)) = run_voice_out(&symbols, "m17", "m17") else {
        return;
    };
    assert_eq!(rate, 8000);
    assert!(samples > 0, "no voice frames synthesized");
}

#[test]
fn dmr_voice_out_writes_wav() {
    if wavecore::vocoder::MbelibVocoder::load().is_err() {
        eprintln!("skipping: system mbelib not available");
        return;
    }
    let symbols = wavecore::dv::dmr::encode_voice_lc_burst(0x654321, 0x123456, true);
    let Some((rate, samples)) = run_voice_out(&symbols, "dmr", "dmr") else {
        return;
    };
    assert_eq!(rate, 8000);
    assert!(samples > 0, "no voice frames synthesized");
}

#[test]
fn fusion_voice_out_writes_wav() {
    if wavecore::vocoder::MbelibVocoder::load().is_err() {
        eprintln!("skipping: system mbelib not available");
        return;
    }
    let mut codewords = [[false; 72]; 5];
    for (pair, codeword) in codewords.iter_mut().enumerate() {
        for (bit, slot) in codeword.iter_mut().enumerate() {
            *slot = (pair * 11 + bit) % 4 == 0;
        }
    }
    let symbols = wavecore::dv::fusion::encode_voice_frame(0, &codewords);
    let Some((rate, samples)) = run_voice_out(&symbols, "fusion", "fusion") else {
        return;
    };
    assert_eq!(rate, 8000);
    assert!(samples > 0, "no voice frames synthesized");
}

#[test]
fn nxdn_voice_out_writes_wav() {
    if wavecore::vocoder::MbelibVocoder::load().is_err() {
        eprintln!("skipping: system mbelib not available");
        return;
    }
    let symbols = wavecore::dv::nxdn::encode_vcall_frame(1234, 5678, 23, true);
    let Some((rate, samples)) = run_voice_out(&symbols, "nxdn", "nxdn") else {
        return;
    };
    assert_eq!(rate, 8000);
    assert!(samples > 0, "no voice frames synthesized");
}

#[test]
fn nxdn_vcall_end_to_end() {
    let symbols = wavecore::dv::nxdn::encode_vcall_frame(1234, 5678, 23, true);
    let frames = decode_mode(DvMode::Nxdn, &symbols);
    let frame = frames
        .iter()
        .find(|f| f.metadata.source_id == Some(1234))
        .expect("NXDN VCALL not decoded");
    assert_eq!(frame.metadata.talkgroup, Some(5678));
    assert_eq!(frame.metadata.ran, Some(23));
}

fn run_text(symbols: &[f32], dv_mode: &str, tag: &str) -> String {
    run_text_with(symbols, dv_mode, tag, &[])
}

fn run_text_with(symbols: &[f32], dv_mode: &str, tag: &str, extra: &[&str]) -> String {
    let samples = hold(symbols, SAMPLE_RATE, 4800.0);
    let dir = std::env::temp_dir().join(format!("wavecore-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let input = dir.join("in.wav");
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: SAMPLE_RATE as u32,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(&input, spec).unwrap();
    for sample in &samples {
        writer
            .write_sample((sample.clamp(-3.0, 3.0) / 3.0 * 32767.0) as i16)
            .unwrap();
    }
    writer.finalize().unwrap();

    let output = std::process::Command::new(env!("CARGO_BIN_EXE_multimode"))
        .args(["--mode", "dv", "--dv-mode", dv_mode, "--format", "text"])
        .args(extra)
        .arg(&input)
        .output()
        .expect("run multimode");
    assert!(output.status.success());
    let _ = std::fs::remove_dir_all(&dir);
    String::from_utf8_lossy(&output.stdout).into_owned()
}

#[test]
fn multimode_phases_option_is_accepted() {
    let symbols = wavecore::dv::p25::encode_tsdu_control(0x2A5);
    let text = run_text_with(&symbols, "p25", "phases", &["--phases", "4"]);
    assert!(text.contains("GRP_V_CH_GRANT"), "{text}");
    // Out-of-range values are clamped rather than rejected.
    let text = run_text_with(&symbols, "p25", "phases-zero", &["--phases", "0"]);
    assert!(text.contains("GRP_V_CH_GRANT"), "{text}");
}

#[test]
fn p25_group_grant_text_output_includes_channel() {
    let symbols =
        wavecore::dv::p25::encode_pdu_group_grant(0x2A5, 0x123456, 0x5678, 0x0A01, 0x0A02, 0x00);
    let text = run_text(&symbols, "p25", "p25-grant");
    assert!(text.contains("GRP_V_CH_GRANT"), "{text}");
    assert!(text.contains("ch=0x0A01"), "{text}");
    assert!(text.contains("tg=22136"), "{text}");
}

#[test]
fn p25_status_broadcast_text_output_includes_network() {
    let symbols =
        wavecore::dv::p25::encode_pdu_net_status(0x2A5, 0xABCDE, 0x123, 0x45, 0x0A01, 0x0A02);
    let text = run_text(&symbols, "p25", "p25-netsts");
    assert!(text.contains("NET_STS_BCAST"), "{text}");
    assert!(text.contains("wacn=0xABCDE"), "{text}");
    assert!(text.contains("sysid=0x123"), "{text}");
    assert!(text.contains("lra=0x45"), "{text}");
    assert!(text.contains("ch=0x0A01"), "{text}");
}

#[test]
fn p25_tsdu_tsbk_text_output_includes_frequency() {
    let symbols = wavecore::dv::p25::encode_tsdu_control(0x2A5);
    let text = run_text(&symbols, "p25", "p25-tsdu");
    assert!(text.contains("IDEN_UP"), "{text}");
    assert!(text.contains("GRP_V_CH_GRANT"), "{text}");
    assert!(text.contains("freq=851.062500MHz"), "{text}");
    assert!(text.contains("uplink=852.062500MHz"), "{text}");
    assert!(text.contains("NET_STS_BCAST"), "{text}");
}

#[test]
fn nxdn_4800_bps_end_to_end() {
    // NXDN's 4800 bit/s variant is 2400 symbols/s with the same 384-bit
    // frame; decode_dv must try both symbol rates.
    let symbols = wavecore::dv::nxdn::encode_vcall_frame(1234, 5678, 23, true);
    let frames = decode_mode_rate(DvMode::Nxdn, &symbols, 2400.0);
    let frame = frames
        .iter()
        .find(|f| f.metadata.source_id == Some(1234))
        .expect("NXDN 4800 bit/s VCALL not decoded");
    assert_eq!(frame.metadata.talkgroup, Some(5678));
    assert_eq!(frame.metadata.ran, Some(23));
}

#[test]
fn p25_nid_end_to_end() {
    let symbols = wavecore::dv::p25::encode_frame(0x123, 0x5);
    let frames = decode_mode(DvMode::P25Phase1, &symbols);
    let frame = frames
        .iter()
        .find(|f| f.metadata.nac == Some(0x123))
        .expect("P25 NID not decoded");
    assert!(frame.frame_type.contains("LDU1"));
}

#[test]
fn pocsag_end_to_end() {
    // Address 1234 = frame 2, function 3, message "TEST".
    let mut payload_bits = Vec::new();
    for ch in [b'T', b'E', b'S', b'T', 0x03u8] {
        for i in 0..7 {
            payload_bits.push((ch >> i) & 1);
        }
    }
    while payload_bits.len() % 20 != 0 {
        payload_bits.push(0);
    }

    let mut words = [0x7A89_C197u32; 16];
    let slot = (1234 & 7) as usize * 2;
    words[slot] = encode_address_codeword((1234 >> 3) & 0x3_FFFF, 3);
    for (i, chunk) in payload_bits.chunks(20).enumerate() {
        let value = chunk.iter().fold(0u32, |acc, &b| (acc << 1) | u32::from(b));
        words[slot + 1 + i] = encode_message_codeword(value);
    }
    let mut bits = Vec::new();
    for i in 0..64 {
        bits.push((i % 2) as u8);
    }
    bits.extend(batch_bits(&words));

    let baud = PocsagBaud::B1200.baud();
    let sps = (SAMPLE_RATE / baud).round() as usize;
    let mut samples = Vec::new();
    for bit in bits {
        samples.extend(std::iter::repeat_n(if bit != 0 { 1.0 } else { -1.0 }, sps));
    }

    let cfg = PocsagConfig {
        bauds: vec![PocsagBaud::B1200],
        phases: 8,
        max_sync_errors: 2,
    };
    let messages = decode_pocsag(&samples, SAMPLE_RATE, &cfg);
    let message = messages
        .iter()
        .find(|m| m.alphanumeric.as_deref() == Some("TEST"))
        .expect("POCSAG message not decoded");
    assert_eq!(message.address, 1234);
    assert_eq!(message.function, 3);
}

#[test]
fn acars_end_to_end() {
    let wire = acars_encode(b'2', b"N12345.", b'\x15', b"H1", b'1', b"END TO END");
    let sps = SAMPLE_RATE / 2400.0;
    let mut phase = 0.0f64;
    let mut samples = Vec::new();
    let mut previous = false;
    for &byte in &wire {
        for i in 0..8 {
            let bit = (byte >> i) & 1 != 0;
            // ACARS differentially encodes the bit on the MSK phase state.
            let freq = if bit == previous { 2400.0 } else { 1200.0 };
            previous = bit;
            for _ in 0..sps.round() as usize {
                samples.push(phase.cos() as f32);
                phase += 2.0 * std::f64::consts::PI * freq / SAMPLE_RATE;
                if phase >= 2.0 * std::f64::consts::PI {
                    phase -= 2.0 * std::f64::consts::PI;
                }
            }
        }
    }

    let cfg = AcarsConfig {
        phases: 12,
        include_invalid: false,
        max_parity_errors: 2,
    };
    let messages = decode_acars(&samples, SAMPLE_RATE, &cfg);
    let message = messages
        .iter()
        .find(|m| m.text.contains("END TO END"))
        .expect("ACARS message not decoded");
    assert_eq!(message.address, "N12345");
    assert_eq!(message.label, "H1");
    assert!(message.crc_ok);
}

#[test]
fn dstar_voice_payload_reaches_vocoder() {
    // A D-STAR header followed by one DV data frame with zero voice bits.
    let mut symbols = wavecore::dv::dstar::encode_header_frame("W1AW", "K6RPT", "N6RPT", "N0CALL");
    let mut bits = Vec::new();
    for i in (0..24).rev() {
        bits.push((0x00AA_B468u32 >> i) & 1 != 0);
    }
    bits.extend(std::iter::repeat_n(false, 96));
    for bit in bits {
        symbols.push(if bit { 1.0 } else { -1.0 });
    }

    let frames = decode_mode(DvMode::DStar, &symbols);
    let dv = frames
        .iter()
        .find(|f| f.frame_type == "DV data")
        .expect("DV data frame not decoded");
    assert_eq!(dv.payload.len(), 12);

    let mut vocoder = match wavecore::vocoder::MbelibVocoder::load() {
        Ok(vocoder) => vocoder,
        Err(error) => {
            eprintln!("skipping mbelib: {error}");
            return;
        }
    };
    let audio = vocoder
        .decode_dstar_payload(&dv.payload)
        .expect("synthesize D-STAR voice");
    assert_eq!(audio.samples.len(), wavecore::vocoder::SAMPLES_PER_FRAME);
}

#[test]
fn live_mode_rejects_incompatible_options() {
    let bin = env!("CARGO_BIN_EXE_multimode");

    let out = std::process::Command::new(bin)
        .args(["--live", "--start", "1"])
        .output()
        .expect("run multimode");
    assert!(!out.status.success(), "--live --start should fail");
    assert!(
        String::from_utf8_lossy(&out.stderr).contains("--start is not supported"),
        "unexpected stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let out = std::process::Command::new(bin)
        .args(["--live", "recording.wav"])
        .output()
        .expect("run multimode");
    assert!(!out.status.success(), "--live with a file should fail");
    assert!(
        String::from_utf8_lossy(&out.stderr).contains("cannot be used with"),
        "unexpected stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let out = std::process::Command::new(bin)
        .args(["--stream", "--live"])
        .output()
        .expect("run multimode");
    assert!(!out.status.success(), "--stream --live should fail");
    assert!(
        String::from_utf8_lossy(&out.stderr).contains("cannot be used with"),
        "unexpected stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let out = std::process::Command::new(bin)
        .args(["--record", "capture.wav", "recording.wav"])
        .output()
        .expect("run multimode");
    assert!(
        !out.status.success(),
        "--record without --live/--stream should fail"
    );
}

fn synth_acars_msk(bytes: &[u8], sample_rate: f64) -> Vec<f32> {
    let sps = sample_rate / 2400.0;
    let mut phase = 0.0f64;
    let mut out = Vec::new();
    let mut previous = false;
    for &byte in bytes {
        for i in 0..8 {
            let bit = (byte >> i) & 1 != 0;
            // ACARS differentially encodes the bit on the MSK phase state.
            let freq = if bit == previous { 2400.0 } else { 1200.0 };
            previous = bit;
            for _ in 0..sps.round() as usize {
                out.push(phase.cos() as f32);
                phase += 2.0 * std::f64::consts::PI * freq / sample_rate;
                if phase >= 2.0 * std::f64::consts::PI {
                    phase -= 2.0 * std::f64::consts::PI;
                }
            }
        }
    }
    out
}

#[test]
fn live_acars_reassembles_across_windows() {
    use wavecore::acars::encode_message_with_terminator;
    use wavecore::multimode::{MultimodeConfig, MultimodeEvent, StreamConfig, StreamDecoder};

    let first = encode_message_with_terminator(
        b'2',
        b"N12345.",
        b'\x15',
        b"H1",
        b'1',
        b"\x02M01AUA1234HELLO ",
        0x17,
    );
    let second = encode_message_with_terminator(
        b'2',
        b"N12345.",
        b'\x15',
        b"H1",
        b'2',
        b"\x02M01BUA1234WORLD",
        0x03,
    );

    let rate = 48_000.0;
    let mut audio = vec![0.0f32; (0.1 * rate) as usize];
    audio.extend(synth_acars_msk(&first, rate));
    audio.resize((1.6 * rate) as usize, 0.0);
    audio.extend(synth_acars_msk(&second, rate));
    audio.resize((3.5 * rate) as usize, 0.0);

    let cfg = StreamConfig {
        decode: MultimodeConfig {
            phases: 12,
            pocsag_bauds: Vec::new(),
            pocsag: false,
            flex: false,
            acars: true,
            dv: false,
            dv_modes: Vec::new(),
            include_invalid: false,
            p25p2_seed: None,
        },
        // A 1 s window cannot hold both blocks, so assembly must happen in
        // the streaming stage rather than inside one decode call.
        window_s: 1.0,
        hop_s: 0.5,
        dedupe_s: 6.0,
        acars_hold_s: 8.0,
        squelch: wavecore::multimode::Squelch::Off,
    };
    let mut stream = StreamDecoder::new(rate, cfg);
    let mut events = Vec::new();
    for chunk in audio.chunks((0.25 * rate) as usize) {
        events.extend(stream.push(chunk));
    }
    events.extend(stream.flush());

    assert_eq!(
        events.len(),
        1,
        "expected one reassembled event, got: {events:?}"
    );
    match &events[0].event {
        MultimodeEvent::ACARS(message) => {
            assert!(message.reassembled, "fragments were not joined");
            assert_eq!(message.text, "HELLO WORLD");
            assert_eq!(message.fragments, 2);
            assert!(!message.more_fragments);
        }
        other => panic!("unexpected event: {other:?}"),
    }
    assert!(
        (1.5..1.8).contains(&events[0].time_s),
        "event time {} not near the second block",
        events[0].time_s
    );
}

fn pocsag_test_samples() -> Vec<f32> {
    let mut payload_bits = Vec::new();
    for ch in [b'T', b'E', b'S', b'T', 0x03u8] {
        for i in 0..7 {
            payload_bits.push((ch >> i) & 1);
        }
    }
    while payload_bits.len() % 20 != 0 {
        payload_bits.push(0);
    }
    let mut words = [0x7A89_C197u32; 16];
    let slot = (1234 & 7) as usize * 2;
    words[slot] = encode_address_codeword((1234 >> 3) & 0x3_FFFF, 3);
    for (i, chunk) in payload_bits.chunks(20).enumerate() {
        let value = chunk.iter().fold(0u32, |acc, &b| (acc << 1) | u32::from(b));
        words[slot + 1 + i] = encode_message_codeword(value);
    }
    let mut bits = Vec::new();
    for i in 0..64 {
        bits.push((i % 2) as u8);
    }
    bits.extend(batch_bits(&words));

    let sps = (SAMPLE_RATE / PocsagBaud::B1200.baud()).round() as usize;
    let mut samples = Vec::new();
    for bit in bits {
        samples.extend(std::iter::repeat_n(if bit != 0 { 1.0 } else { -1.0 }, sps));
    }
    samples
}

#[test]
fn stream_stdin_decodes_pocsag() {
    use std::io::Write;
    use std::process::{Command, Stdio};

    let samples = pocsag_test_samples();
    let mut pcm = Vec::with_capacity(samples.len() * 2);
    for sample in &samples {
        pcm.extend_from_slice(&((sample * 32767.0) as i16).to_le_bytes());
    }

    let mut child = Command::new(env!("CARGO_BIN_EXE_multimode"))
        .args([
            "--stream",
            "--stdin",
            "--sample-rate",
            "48000",
            "--mode",
            "pocsag",
            "--phases",
            "8",
            "--quiet",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn multimode");
    let mut stdin = child.stdin.take().expect("stdin pipe");
    let writer = std::thread::spawn(move || {
        stdin.write_all(&pcm).expect("write PCM");
    });
    let output = child.wait_with_output().expect("wait for multimode");
    writer.join().expect("writer thread");
    assert!(
        output.status.success(),
        "stream decode failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        stdout.contains("POCSAG") && stdout.contains("TEST"),
        "unexpected output: {stdout}"
    );
}

#[test]
fn stream_file_decodes_pocsag() {
    use std::process::Command;

    let samples = pocsag_test_samples();
    let dir = std::env::temp_dir().join(format!("wavecore-stream-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let input = dir.join("pocsag.wav");
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: SAMPLE_RATE as u32,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(&input, spec).unwrap();
    for sample in &samples {
        writer.write_sample((sample * 32767.0) as i16).unwrap();
    }
    writer.finalize().unwrap();

    let output = Command::new(env!("CARGO_BIN_EXE_multimode"))
        .args(["--stream", "--mode", "pocsag", "--phases", "8", "--quiet"])
        .arg(&input)
        .output()
        .expect("run multimode");
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        output.status.success(),
        "stream file decode failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        stdout.contains("POCSAG") && stdout.contains("TEST"),
        "unexpected output: {stdout}"
    );
}

#[test]
fn live_acars_fragment_times_out_without_new_events() {
    use wavecore::acars::encode_message_with_terminator;
    use wavecore::multimode::{MultimodeConfig, MultimodeEvent, StreamConfig, StreamDecoder};

    let wire = encode_message_with_terminator(
        b'2',
        b"N12345.",
        b'\x15',
        b"H1",
        b'1',
        b"\x02M01AUA1234HELLO ",
        0x17,
    );
    let rate = 48_000.0;
    let mut audio = vec![0.0f32; (0.1 * rate) as usize];
    audio.extend(synth_acars_msk(&wire, rate));
    audio.resize((10.0 * rate) as usize, 0.0);

    let cfg = StreamConfig {
        decode: MultimodeConfig {
            phases: 12,
            pocsag_bauds: Vec::new(),
            pocsag: false,
            flex: false,
            acars: true,
            dv: false,
            dv_modes: Vec::new(),
            include_invalid: false,
            p25p2_seed: None,
        },
        window_s: 1.0,
        hop_s: 1.0,
        dedupe_s: 6.0,
        acars_hold_s: 2.0,
        squelch: wavecore::multimode::Squelch::Off,
    };
    let mut stream = StreamDecoder::new(rate, cfg);
    let mut pushed = Vec::new();
    for chunk in audio.chunks((0.25 * rate) as usize) {
        pushed.extend(stream.push(chunk));
    }
    assert_eq!(
        pushed.len(),
        1,
        "held fragment should expire during later silent windows: {pushed:?}"
    );
    match &pushed[0].event {
        MultimodeEvent::ACARS(message) => {
            assert!(message.more_fragments);
            assert!(!message.reassembled);
        }
        other => panic!("unexpected event: {other:?}"),
    }
    assert!(stream.flush().is_empty());
}

#[test]
fn live_dstar_header_carries_across_windows() {
    use wavecore::multimode::{MultimodeConfig, MultimodeEvent, StreamConfig, StreamDecoder};

    let header = hold(
        &wavecore::dv::dstar::encode_header_frame("W1AW", "K6RPT", "N6RPT", "N0CALL"),
        SAMPLE_RATE,
        4800.0,
    );
    let data = hold(
        &wavecore::dv::dstar::encode_dv_frame(&[1u8; 12]),
        SAMPLE_RATE,
        4800.0,
    );

    let mut audio = vec![0.0f32; (0.1 * SAMPLE_RATE) as usize];
    audio.extend_from_slice(&header);
    audio.resize((1.6 * SAMPLE_RATE) as usize, 0.0);
    audio.extend_from_slice(&data);
    audio.resize((3.0 * SAMPLE_RATE) as usize, 0.0);

    let cfg = StreamConfig {
        decode: MultimodeConfig {
            phases: 8,
            pocsag_bauds: Vec::new(),
            pocsag: false,
            flex: false,
            acars: false,
            dv: true,
            dv_modes: vec![DvMode::DStar],
            include_invalid: false,
            p25p2_seed: None,
        },
        window_s: 1.0,
        hop_s: 0.5,
        dedupe_s: 6.0,
        acars_hold_s: 0.0,
        squelch: wavecore::multimode::Squelch::Off,
    };
    let mut stream = StreamDecoder::new(SAMPLE_RATE, cfg);
    let mut events = Vec::new();
    for chunk in audio.chunks((0.25 * SAMPLE_RATE) as usize) {
        events.extend(stream.push(chunk));
    }
    events.extend(stream.flush());

    let dv_data: Vec<_> = events
        .iter()
        .filter_map(|timed| match &timed.event {
            MultimodeEvent::DV(frame) if frame.frame_type == "DV data" => Some(frame),
            _ => None,
        })
        .collect();
    assert_eq!(
        dv_data.len(),
        1,
        "expected one deduped DV data frame: {events:?}"
    );
    assert_eq!(dv_data[0].metadata.source.as_deref(), Some("N0CALL"));
    assert_eq!(dv_data[0].metadata.destination.as_deref(), Some("W1AW"));
}

#[test]
fn stream_record_writes_input_audio() {
    use std::process::Command;

    let samples = pocsag_test_samples();
    let dir = std::env::temp_dir().join(format!("wavecore-record-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let input = dir.join("in.wav");
    let recorded = dir.join("recorded.wav");

    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: SAMPLE_RATE as u32,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(&input, spec).unwrap();
    for sample in &samples {
        writer.write_sample((sample * 32767.0) as i16).unwrap();
    }
    writer.finalize().unwrap();

    let output = Command::new(env!("CARGO_BIN_EXE_multimode"))
        .args([
            "--stream", "--mode", "pocsag", "--phases", "8", "--quiet", "--record",
        ])
        .arg(&recorded)
        .arg(&input)
        .output()
        .expect("run multimode");
    assert!(
        output.status.success(),
        "stream record failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let reader = hound::WavReader::open(&recorded).expect("recorded WAV");
    let spec = reader.spec();
    let frames = reader.len();
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(spec.channels, 1);
    assert_eq!(spec.sample_rate, SAMPLE_RATE as u32);
    assert_eq!(spec.bits_per_sample, 16);
    assert_eq!(frames, samples.len() as u32, "recorded length mismatch");
}

#[test]
fn stream_utc_timestamps_text_and_json() {
    use std::process::Command;

    let samples = pocsag_test_samples();
    let dir = std::env::temp_dir().join(format!("wavecore-utc-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let input = dir.join("pocsag.wav");
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: SAMPLE_RATE as u32,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(&input, spec).unwrap();
    for sample in &samples {
        writer.write_sample((sample * 32767.0) as i16).unwrap();
    }
    writer.finalize().unwrap();

    let json = Command::new(env!("CARGO_BIN_EXE_multimode"))
        .args([
            "--stream", "--mode", "pocsag", "--phases", "8", "--quiet", "--utc", "--format", "json",
        ])
        .arg(&input)
        .output()
        .expect("run multimode");
    assert!(
        json.status.success(),
        "utc json run failed: {}",
        String::from_utf8_lossy(&json.stderr)
    );
    let stdout = String::from_utf8_lossy(&json.stdout);
    let line = stdout.lines().next().expect("no JSON event");
    let value: serde_json::Value = serde_json::from_str(line).expect("bad JSON");
    let utc = value["utc"].as_str().expect("missing utc field");
    assert!(utc.contains('T') && utc.ends_with('Z'), "utc={utc}");

    let text = Command::new(env!("CARGO_BIN_EXE_multimode"))
        .args([
            "--stream", "--mode", "pocsag", "--phases", "8", "--quiet", "--utc",
        ])
        .arg(&input)
        .output()
        .expect("run multimode");
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        text.status.success(),
        "utc text run failed: {}",
        String::from_utf8_lossy(&text.stderr)
    );
    let stdout = String::from_utf8_lossy(&text.stdout);
    let first = stdout.lines().next().expect("no text event");
    assert!(
        first.starts_with("20") && first.contains('T') && first.contains("Z\t"),
        "text timestamp missing: {first}"
    );
}

#[test]
fn stream_stats_prints_breakdown() {
    use std::process::Command;

    let samples = pocsag_test_samples();
    let dir = std::env::temp_dir().join(format!("wavecore-stats-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let input = dir.join("pocsag.wav");
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: SAMPLE_RATE as u32,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(&input, spec).unwrap();
    for sample in &samples {
        writer.write_sample((sample * 32767.0) as i16).unwrap();
    }
    writer.finalize().unwrap();

    let output = Command::new(env!("CARGO_BIN_EXE_multimode"))
        .args([
            "--stream", "--mode", "pocsag", "--phases", "8", "--quiet", "--stats",
        ])
        .arg(&input)
        .output()
        .expect("run multimode");
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        output.status.success(),
        "stats run failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("POCSAG 1") && stderr.contains("DV 0"),
        "stats breakdown missing: {stderr}"
    );
}

#[test]
fn pocsag_baud_selection_filters_decodes() {
    use std::process::Command;

    let samples = pocsag_test_samples();
    let dir = std::env::temp_dir().join(format!("wavecore-baud-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let input = dir.join("pocsag.wav");
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: SAMPLE_RATE as u32,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(&input, spec).unwrap();
    for sample in &samples {
        writer.write_sample((sample * 32767.0) as i16).unwrap();
    }
    writer.finalize().unwrap();

    let matched = Command::new(env!("CARGO_BIN_EXE_multimode"))
        .args([
            "--stream",
            "--mode",
            "pocsag",
            "--phases",
            "8",
            "--quiet",
            "--pocsag-baud",
            "1200",
        ])
        .arg(&input)
        .output()
        .expect("run multimode");
    assert!(matched.status.success());
    let stdout = String::from_utf8_lossy(&matched.stdout);
    assert!(stdout.contains("TEST"), "1200 baud page missing: {stdout}");

    let wrong = Command::new(env!("CARGO_BIN_EXE_multimode"))
        .args([
            "--stream",
            "--mode",
            "pocsag",
            "--phases",
            "8",
            "--quiet",
            "--pocsag-baud",
            "512",
        ])
        .arg(&input)
        .output()
        .expect("run multimode");
    let _ = std::fs::remove_dir_all(&dir);
    assert!(wrong.status.success());
    assert!(
        String::from_utf8_lossy(&wrong.stdout).trim().is_empty(),
        "512-only decode should not report the 1200 baud page"
    );
}

#[test]
fn stream_squelch_auto_parses_and_rejects_garbage() {
    use std::process::Command;

    let samples = pocsag_test_samples();
    let dir = std::env::temp_dir().join(format!("wavecore-sq-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let input = dir.join("pocsag.wav");
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: SAMPLE_RATE as u32,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(&input, spec).unwrap();
    for sample in &samples {
        writer.write_sample((sample * 32767.0) as i16).unwrap();
    }
    writer.finalize().unwrap();

    let auto = Command::new(env!("CARGO_BIN_EXE_multimode"))
        .args([
            "--stream",
            "--mode",
            "pocsag",
            "--phases",
            "8",
            "--quiet",
            "--squelch",
            "auto",
        ])
        .arg(&input)
        .output()
        .expect("run multimode");
    assert!(
        auto.status.success(),
        "auto squelch failed: {}",
        String::from_utf8_lossy(&auto.stderr)
    );
    assert!(String::from_utf8_lossy(&auto.stdout).contains("TEST"));

    let bad = Command::new(env!("CARGO_BIN_EXE_multimode"))
        .args(["--stream", "--squelch", "loud"])
        .arg(&input)
        .output()
        .expect("run multimode");
    let _ = std::fs::remove_dir_all(&dir);
    assert!(!bad.status.success(), "garbage squelch should fail");
    assert!(
        String::from_utf8_lossy(&bad.stderr).contains("invalid --squelch"),
        "unexpected stderr: {}",
        String::from_utf8_lossy(&bad.stderr)
    );
}
