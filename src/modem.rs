//! Multi-hypothesis receiver: run several demodulator configurations over the
//! same audio, repair damaged frames with soft-decision CRC search, and merge
//! duplicate decodes of the same transmission.

use std::collections::{HashMap, HashSet};

use crate::afsk::{AfskConfig, decode_afsk};
use crate::afsk_aplus::{APlusConfig, decode_aplus};
use crate::afsk_mag::{MagConfig, decode_afsk_mag};
use crate::ax25::Ax25Frame;
use crate::fec::CorrectionConfig;
use crate::hdlc::DecodedFrame;

#[derive(Clone, Debug)]
pub enum Detector {
    /// Phase-difference (frequency discriminator) detector.
    Discriminator(AfskConfig),
    /// Envelope / space-gain-bank detector.
    Magnitude(MagConfig),
    /// Faithful port of Dire Wolf's A+ detector (RRC + nine gains + DPLL).
    DirewolfAPlus(APlusConfig),
}

#[derive(Clone, Debug)]
pub struct Hypothesis {
    pub name: String,
    pub detector: Detector,
}

#[derive(Clone, Debug)]
pub struct DecodeOptions {
    pub hypotheses: Vec<Hypothesis>,
    pub correction: Option<CorrectionConfig>,
    /// A repaired frame is only believed if the underlying corrupted
    /// candidate was reproduced by at least this many timing phases (or by
    /// both detector families).  This is the main defence against a 16-bit
    /// CRC blessing noise.
    pub min_correction_phases: usize,
    /// Merge decodes of the same payload within this many seconds.
    pub dedupe_window_s: f64,
}

#[derive(Clone, Debug)]
pub struct DetectedFrame {
    pub ax25: Ax25Frame,
    pub raw: Vec<u8>,
    pub time_s: f64,
    pub crc_ok: bool,
    pub corrected: bool,
    pub flips: usize,
    pub hypothesis: String,
    /// Number of independent hypotheses that produced the same payload.
    pub agreement: usize,
    /// How many distinct bit-timing phases reproduced this payload.
    pub phases: usize,
    /// How many detector families (discriminator / magnitude) reproduced it.
    pub families: usize,
    pub mean_confidence: f32,
    pub min_confidence: f32,
    pub flip_energy: f32,
}

/// Build the default ensemble of 1200-baud hypotheses.
///
/// Two detector families are deliberately combined: a frequency
/// discriminator, which is immune to tone-amplitude imbalance, and an
/// envelope detector with a space-gain bank, which is the architecture best
/// suited to the heavily de-emphasized WA8LMF Track 2.  Each family sweeps the
/// baseband filter cutoff, and every branch runs all timing phases.
pub fn default_bell202_hypotheses(sample_rate: f64, baud: f64) -> Vec<Hypothesis> {
    let mut out = Vec::new();
    let disc = |name: String, cutoff: f64, dpll: bool| Hypothesis {
        name,
        detector: Detector::Discriminator(AfskConfig {
            sample_rate,
            baud,
            mark_hz: 1200.0,
            space_hz: 2200.0,
            baseband_cutoff_hz: cutoff,
            decimation: 4,
            timing_phases: 8,
            dc_tau_s: 0.0,
            slicer_bias: 0.0,
            prefilter: false,
            prefilter_low_hz: 700.0,
            prefilter_high_hz: 3000.0,
            dpll,
            pll_locked_inertia: 0.74,
            pll_searching_inertia: 0.50,
            hdlc: Default::default(),
        }),
    };
    for (i, cutoff) in [400.0, 500.0, 600.0, 750.0, 900.0].into_iter().enumerate() {
        out.push(disc(format!("disc{i}_c{cutoff:.0}"), cutoff, false));
    }
    // DPLL variants track transmitters whose symbol rate is off nominal or
    // drifts, instead of relying on a fixed timing grid.  They dominate the
    // fixed discriminator branches on the WA8LMF Track 2 recording.
    for (i, cutoff) in [500.0, 800.0].into_iter().enumerate() {
        out.push(disc(format!("discdpll{i}_c{cutoff:.0}"), cutoff, true));
    }
    let mk = |name: String, f: &dyn Fn(&mut MagConfig)| {
        let mut cfg = MagConfig::bell202(sample_rate, baud);
        f(&mut cfg);
        Hypothesis {
            name,
            detector: Detector::Magnitude(cfg),
        }
    };
    // The original nominal-1200 magnitude cutoffs were superseded by the
    // deep-shelf, RRC+decimation-2 and A+ branches and were pruned after the
    // four-track checks showed no recall or precision change.
    // Matched-filter (RRC) envelope variants at decimation 4.  The
    // decimation-2 RRC+shelf branch below and the A+ RRC front-end cover this
    // ground; this trio was pruned after the four-track checks showed no
    // recall or precision change.
    // Inverse de-emphasis (Track 2 was de-emphasized more steeply than the
    // nominal 6 dB/octave).  The original 12 dB/1200 Hz variants were
    // superseded by the deeper 18 dB/1800 Hz branch below and were pruned
    // after the four-track checks showed no recall or precision change.
    // Stronger high-corner inverse de-emphasis.  A sweep against the flat
    // twin (same recording, no de-emphasis) shows this is what the steeper
    // WA8LMF de-emphasis actually needs: it brings KF6KED's GGA frame from
    // six bit errors down to two, and WA6LAW's Mic-E from eighteen to eight.
    out.push(mk("shelf_deep_c800".to_string(), &|c| {
        c.envelope_cutoff_hz = 800.0;
        c.shelf_stages = 2;
        c.shelf_corner_hz = 1800.0;
        c.shelf_gain_db = 18.0;
    }));
    // RRC matched filter at decimation 2, combined with the deep shelf.  The
    // other RRC branches decimate by 4; on the steeper de-emphasis the 2x
    // oversampled matched filter is what decodes N6EDL-2's long Mic-E cleanly
    // (it is flat-only with every decimation-4 branch).
    {
        let mut cfg = MagConfig::bell202(sample_rate, baud);
        cfg.decimation = 2;
        cfg.envelope_cutoff_hz = 800.0;
        cfg.rrc = Some((0.2, 2.8));
        cfg.shelf_stages = 2;
        cfg.shelf_corner_hz = 1800.0;
        cfg.shelf_gain_db = 18.0;
        out.push(Hypothesis {
            name: "rrc_shelf_dec2_c800".to_string(),
            detector: Detector::Magnitude(cfg),
        });
    }
    // Higher-corner inverse de-emphasis at decimation 2.  This brings
    // WA6LAW-14's Mic-E down to two adjacent bit pairs, both in the header
    // (digipeater path and PID), so the information field is untouched.
    {
        let mut cfg = MagConfig::bell202(sample_rate, baud);
        cfg.decimation = 2;
        cfg.envelope_cutoff_hz = 800.0;
        cfg.shelf_stages = 2;
        cfg.shelf_corner_hz = 2250.0;
        cfg.shelf_gain_db = 18.0;
        out.push(Hypothesis {
            name: "shelf_hi_dec2_c800".to_string(),
            detector: Detector::Magnitude(cfg),
        });
    }
    // Dire Wolf A+ front-end with the RRC envelope path.  The port's default
    // Butterworth filter is not sensitive enough on de-emphasized audio; RRC
    // with a narrow roll-off and 2x decimation is what recovers the weakest
    // frame on Track 2.  Fewer initial phases keep the 9-gain bank affordable.
    {
        let mut cfg = APlusConfig::direwolf(sample_rate);
        cfg.use_rrc = true;
        cfg.rrc_alpha = 0.1;
        cfg.rrc_span = 2.5;
        cfg.decimation = 2;
        cfg.initial_phases = 8;
        out.push(Hypothesis {
            name: "aplus_rrc".to_string(),
            detector: Detector::DirewolfAPlus(cfg),
        });
    }
    // Receiver/tone frequency offsets.  These contribute no exclusive clean
    // payloads, but they supply the corrupted candidate that repairs
    // WA6LAW-14 on the flat twin, so they stay.
    for (i, off) in [60.0f64, -40.0].into_iter().enumerate() {
        for (j, cutoff) in [600.0, 800.0].into_iter().enumerate() {
            out.push(mk(format!("foff{i}_{j}_c{cutoff:.0}"), &|c| {
                c.envelope_cutoff_hz = cutoff;
                c.freq_offset_hz = off;
            }));
        }
    }
    // Off-nominal symbol rates.  Several transmitters on the test CD run
    // about 0.5-1 % slow; over a 200-300 byte frame that is several bits of
    // timing drift, which a fixed 1200-baud grid cannot follow but Dire Wolf's
    // DPLL can.  A small bank recovers those frames.
    for baud_off in [1192.0, 1193.0, 1194.0, 1195.0] {
        for (j, cutoff) in [600.0, 800.0].into_iter().enumerate() {
            let mut c = MagConfig::bell202(sample_rate, baud_off);
            c.envelope_cutoff_hz = cutoff;
            out.push(Hypothesis {
                name: format!("baud{baud_off:.0}_{j}_c{cutoff:.0}"),
                detector: Detector::Magnitude(c),
            });
        }
    }
    out
}

/// Build a compact ensemble for 300-baud HF packet (mark 1600 Hz, space
/// 1800 Hz).
///
/// HF AFSK is narrow: 300 baud with a 200 Hz shift puts both tones within
/// +/-150 Hz of the 1700 Hz centre, so the frequency discriminator runs with
/// baseband cutoffs well below the 1200-baud bank and the envelope detector
/// uses a correspondingly narrow envelope filter.  The ordinary 1200-baud
/// ensemble is left untouched.
pub fn default_hf300_hypotheses(sample_rate: f64) -> Vec<Hypothesis> {
    const BAUD: f64 = 300.0;
    const MARK_HZ: f64 = 1600.0;
    const SPACE_HZ: f64 = 1800.0;
    let mut out = Vec::new();
    let disc = |name: String, cutoff: f64, dpll: bool| Hypothesis {
        name,
        detector: Detector::Discriminator(AfskConfig {
            sample_rate,
            baud: BAUD,
            mark_hz: MARK_HZ,
            space_hz: SPACE_HZ,
            baseband_cutoff_hz: cutoff,
            decimation: 4,
            timing_phases: 8,
            dc_tau_s: 0.0,
            slicer_bias: 0.0,
            prefilter: false,
            prefilter_low_hz: 1200.0,
            prefilter_high_hz: 2200.0,
            dpll,
            pll_locked_inertia: 0.74,
            pll_searching_inertia: 0.50,
            hdlc: Default::default(),
        }),
    };
    for (i, cutoff) in [150.0, 220.0, 300.0].into_iter().enumerate() {
        out.push(disc(format!("hf300_disc{i}_c{cutoff:.0}"), cutoff, false));
    }
    out.push(disc("hf300_discdpll_c220".to_string(), 220.0, true));
    for (i, cutoff) in [150.0, 220.0, 300.0].into_iter().enumerate() {
        let mut cfg = MagConfig::bell202(sample_rate, BAUD);
        cfg.mark_hz = MARK_HZ;
        cfg.space_hz = SPACE_HZ;
        cfg.envelope_cutoff_hz = cutoff;
        cfg.gains_db = vec![-6.0, -3.0, 0.0, 3.0, 6.0];
        out.push(Hypothesis {
            name: format!("hf300_mag{i}_c{cutoff:.0}"),
            detector: Detector::Magnitude(cfg),
        });
    }
    out
}

fn key_of(data: &[u8]) -> u64 {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};
    let mut h = DefaultHasher::new();
    data.hash(&mut h);
    h.finish()
}

/// Key identifying the sending application and frame type.  A repair may not
/// invent a new APRS data type for an application already seen cleanly.
type AppKey = (String, u8, String, u8, u8, Option<u8>);

/// Standard APRS path aliases.  These are protocol-defined names, not
/// observed stations, so a repaired path may use one even if this particular
/// recording never decoded it cleanly (e.g. WIDE3-2 on one twin track).
fn is_standard_aprs_alias(call: &str) -> bool {
    matches!(call, "RELAY" | "TRACE" | "GATE" | "ECHO" | "WIDE")
        || (call.len() == 5
            && call.starts_with("WIDE")
            && call.as_bytes()[4].is_ascii_digit()
            && (b'1'..=b'7').contains(&call.as_bytes()[4]))
}

pub struct Hit {
    pub frame: DecodedFrame,
    pub time_s: f64,
    pub phase: usize,
    /// 0 = discriminator, 1 = magnitude detector, 2 = A+ port.
    pub family: u8,
}

fn run_hypothesis(samples: &[f32], h: &Hypothesis) -> Vec<Hit> {
    match &h.detector {
        Detector::Discriminator(cfg) => decode_afsk(samples, cfg)
            .into_iter()
            .map(|f| Hit {
                frame: f.frame,
                time_s: f.time_s,
                phase: f.phase,
                family: 0,
            })
            .collect(),
        Detector::Magnitude(cfg) => decode_afsk_mag(samples, cfg)
            .into_iter()
            .map(|f| Hit {
                frame: f.frame,
                time_s: f.time_s,
                phase: f.phase,
                family: 1,
            })
            .collect(),
        Detector::DirewolfAPlus(cfg) => decode_aplus(samples, cfg)
            .into_iter()
            .map(|f| Hit {
                frame: f.frame,
                time_s: f.time_s,
                phase: f.phase,
                family: 2,
            })
            .collect(),
    }
}

/// Diagnostic/research entry point: every HDLC frame emitted by one
/// hypothesis, with its soft bits intact.  Soft-combining experiments need
/// the per-bit confidences, which [`decode_raw`] deliberately drops to keep
/// memory bounded.
pub fn decode_hypothesis_frames(samples: &[f32], h: &Hypothesis) -> Vec<Hit> {
    run_hypothesis(samples, h)
}

/// Decode a mono buffer with every hypothesis, in parallel when possible.
///
/// All hits are first grouped by (payload, time bucket).  Only groups with no
/// CRC-clean decode are offered to the corrector, and only once per unique
/// candidate -- corrections are expensive and doing them per hypothesis would
/// multiply both CPU time and false positives.
fn bit_distance(a: &[u8], b: &[u8]) -> Option<usize> {
    if a.len() != b.len() {
        return None;
    }
    Some(
        a.iter()
            .zip(b)
            .map(|(x, y)| (x ^ y).count_ones() as usize)
            .sum(),
    )
}

/// Bit distance between two bodies, tolerating insertions/deletions.
///
/// A repair that drops or inserts a byte (often the trailing CR) while
/// changing only a couple of bits is just as much a corrupted variant as an
/// equal-length one, but plain Hamming distance cannot see it.  Larger
/// truncations matter too: a header correction that changes the number of
/// address fields reinterprets the information field and can shorten the
/// apparent body by a whole 7-byte address.  Align the shorter body at
/// either end to catch those.
fn similar_bodies(a: &[u8], b: &[u8]) -> Option<usize> {
    if a.len() == b.len() {
        return bit_distance(a, b);
    }
    let (long, short) = if a.len() > b.len() { (a, b) } else { (b, a) };
    let diff = long.len() - short.len();
    let mut best = usize::MAX;
    if diff == 1 {
        for skip in 0..long.len() {
            let mut d = 0usize;
            for (i, &x) in long.iter().enumerate() {
                if i == skip {
                    continue;
                }
                let j = if i < skip { i } else { i - 1 };
                d += (x ^ short[j]).count_ones() as usize;
                if d > 40 {
                    break;
                }
            }
            best = best.min(d);
        }
    }
    if diff <= 16 && short.len() >= 8 {
        let hamming = |x: &[u8]| {
            x.iter()
                .zip(short)
                .map(|(p, q)| (p ^ q).count_ones() as usize)
                .sum::<usize>()
        };
        best = best.min(hamming(&long[..short.len()]));
        best = best.min(hamming(&long[diff..]));
    }
    if best == usize::MAX { None } else { Some(best) }
}

pub fn decode(samples: &[f32], _sample_rate: f64, opts: &DecodeOptions) -> Vec<DetectedFrame> {
    let n = opts.hypotheses.len().max(1);
    let threads = std::thread::available_parallelism()
        .map(|v| v.get())
        .unwrap_or(1)
        .min(n);
    let mut per_hyp: Vec<Vec<Hit>> = Vec::with_capacity(n);

    if threads <= 1 {
        for h in &opts.hypotheses {
            per_hyp.push(run_hypothesis(samples, h));
        }
    } else {
        // Round-robin over hypotheses instead of contiguous chunks.
        // Contiguous chunking can leave cores idle (e.g. 22 hypotheses over
        // 16 threads gives 11 groups) and can pair the expensive A+ branch
        // with another branch.  Round-robin uses every thread and, since A+
        // is near the front of the list, usually isolates it on its own
        // thread; the wall time is then bounded by A+ rather than by an
        // arbitrary chunk.
        let mut groups: Vec<Vec<(usize, &Hypothesis)>> = (0..threads).map(|_| Vec::new()).collect();
        for (i, h) in opts.hypotheses.iter().enumerate() {
            groups[i % threads].push((i, h));
        }
        let results: Vec<Vec<(usize, Vec<Hit>)>> = std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for group in groups {
                if group.is_empty() {
                    continue;
                }
                handles.push(scope.spawn(move || {
                    group
                        .into_iter()
                        .map(|(i, h)| (i, run_hypothesis(samples, h)))
                        .collect::<Vec<_>>()
                }));
            }
            handles
                .into_iter()
                .map(|h| h.join().expect("demod thread panicked"))
                .collect()
        });
        per_hyp = (0..n).map(|_| Vec::new()).collect();
        for part in results {
            for (i, hits) in part {
                per_hyp[i] = hits;
            }
        }
    }

    let bucket = |t: f64| (t / opts.dedupe_window_s.max(1e-3)).floor() as i64;
    struct Group {
        time_s: f64,
        hypothesis: String,
        agreement: usize,
        phases: [bool; 32],
        families: [bool; 4],
        clean: bool,
        best_frame: Option<DecodedFrame>,
        /// A few frames from different (family, phase) combinations.  A
        /// correction may succeed on one demodulator variant even when the
        /// highest-confidence one has a high-confidence bit error.
        frames: Vec<(u8, usize, DecodedFrame)>,
        best_conf: f32,
    }
    let mut groups: HashMap<(u64, i64), Group> = HashMap::new();
    let mut order: Vec<(u64, i64)> = Vec::new();

    for (hi, frames) in per_hyp.iter().enumerate() {
        let hname = &opts.hypotheses[hi].name;
        for hit in frames {
            let frame = &hit.frame;
            let data = &frame.data;
            let k = (key_of(data), bucket(hit.time_s));
            let mean_conf = frame.mean_confidence();
            match groups.get_mut(&k) {
                Some(g) => {
                    g.agreement += 1;
                    g.phases[hit.phase.min(31)] = true;
                    g.families[hit.family as usize] = true;
                    if frame.crc_ok && !g.clean {
                        g.clean = true;
                        g.time_s = hit.time_s;
                        g.hypothesis = hname.clone();
                    }
                    if mean_conf > g.best_conf {
                        g.best_conf = mean_conf;
                        g.best_frame = Some(frame.clone());
                    }
                    if g.frames.len() < 8
                        && !g
                            .frames
                            .iter()
                            .any(|(f, p, _)| *f == hit.family && *p == hit.phase)
                    {
                        g.frames.push((hit.family, hit.phase, frame.clone()));
                    }
                }
                None => {
                    let mut phases = [false; 32];
                    phases[hit.phase.min(31)] = true;
                    let mut families = [false; 4];
                    families[hit.family as usize] = true;
                    order.push(k);
                    groups.insert(
                        k,
                        Group {
                            time_s: hit.time_s,
                            hypothesis: hname.clone(),
                            agreement: 1,
                            phases,
                            families,
                            clean: frame.crc_ok,
                            best_frame: Some(frame.clone()),
                            frames: vec![(hit.family, hit.phase, frame.clone())],
                            best_conf: mean_conf,
                        },
                    );
                }
            }
        }
    }

    let mut out = Vec::with_capacity(order.len());
    struct CorrAgg {
        data: Vec<u8>,
        body: u64,
        time_s: f64,
        hypothesis: String,
        phases: [bool; 32],
        families: [bool; 4],
        agreement: usize,
        flips: usize,
        flip_energy: f32,
        mean_confidence: f32,
        min_confidence: f32,
        /// True when any contributor needed the widened repair gate.
        relaxed: bool,
        /// True when every contribution flipped only address/control/PID bits.
        header_only: bool,
    }
    let mut repaired: HashMap<(u64, i64), CorrAgg> = HashMap::new();
    let mut repaired_order: Vec<(u64, i64)> = Vec::new();

    let mut clean_bodies: HashSet<u64> = HashSet::new();
    let mut known_digis: HashSet<(String, u8)> = HashSet::new();
    // The APRS data-type byte is a property of the sending application.  For
    // each (source, destination, control, PID) seen in a clean decode, record
    // the first information byte.  A repair may not invent a new data type
    // for an application that is already known: that is the signature of a
    // CRC collision in the information field (Track 2's KD6UZM false repair
    // turned a Mic-E '`' into 'f').
    let mut clean_types: HashMap<AppKey, HashSet<u8>> = HashMap::new();
    let mut pending: Vec<((u64, i64), Group)> = Vec::new();
    // HashMap iteration order is randomized; sort the groups so the chosen
    // representative timestamp and the repair aggregation are reproducible.
    let mut drained: Vec<((u64, i64), Group)> = groups.drain().collect();
    drained.sort_by(|(ka, ga), (kb, gb)| {
        ga.time_s
            .partial_cmp(&gb.time_s)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(ka.cmp(kb))
    });
    for (k, g) in drained {
        let raw = match &g.best_frame {
            Some(f) => f,
            None => continue,
        };
        if g.clean {
            let data = raw.data.clone();
            let parsed = match Ax25Frame::parse(&data) {
                Ok(p) => p,
                Err(_) => continue,
            };
            clean_bodies.insert(parsed.body_key());
            for d in &parsed.digipeaters {
                known_digis.insert((d.call.clone(), d.ssid));
            }
            if let Some(&first) = parsed.info.first() {
                clean_types
                    .entry((
                        parsed.src.call.clone(),
                        parsed.src.ssid,
                        parsed.dest.call.clone(),
                        parsed.dest.ssid,
                        parsed.control,
                        parsed.pid,
                    ))
                    .or_default()
                    .insert(first);
            }
            out.push(DetectedFrame {
                raw: data,
                ax25: parsed,
                time_s: g.time_s,
                crc_ok: true,
                corrected: false,
                flips: 0,
                flip_energy: 0.0,
                hypothesis: g.hypothesis,
                agreement: g.agreement,
                phases: g.phases.iter().filter(|&&b| b).count(),
                families: g.families.iter().filter(|&&b| b).count(),
                mean_confidence: raw.mean_confidence(),
                min_confidence: raw.min_confidence(),
            });
            continue;
        }
        pending.push((k, g));
    }

    for (k, g) in pending {
        let raw = match &g.best_frame {
            Some(f) => f,
            None => continue,
        };
        let Some(cfg) = &opts.correction else {
            continue;
        };
        let group_phases = g.phases.iter().filter(|&&b| b).count();
        let group_families = g.families.iter().filter(|&&b| b).count();
        let try_one = |f: &DecodedFrame, scale: f32| {
            crate::fec::syndrome_correct_ax25_scaled(f, cfg.max_flips, scale)
        };
        let mut c = None;
        let mut used_relaxed = false;
        let mut order: Vec<usize> = (0..g.frames.len()).collect();
        order.sort_by(|&a, &b| {
            g.frames[b]
                .2
                .mean_confidence()
                .partial_cmp(&g.frames[a].2.mean_confidence())
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        for &idx in &order {
            if let Some(r) = try_one(&g.frames[idx].2, 1.0) {
                c = Some(r);
                break;
            }
        }
        // A candidate reproduced by four or more independent timing phases,
        // from at least two detector families, is almost certainly a real
        // transmission.  Allow it to repair a bit the demodulator was
        // confident about (Dire Wolf -F 3 does this for the W6OFR Mic-E on
        // Tracks 1/2).  Weaker candidates keep the strict gate, which is what
        // rejects CRC-blessed noise.
        const RELAXED_GATE_MIN_PHASES: usize = 4;
        const RELAXED_GATE_MIN_FAMILIES: usize = 2;
        if c.is_none()
            && opts.min_correction_phases >= 3
            && group_phases >= RELAXED_GATE_MIN_PHASES
            && group_families >= RELAXED_GATE_MIN_FAMILIES
        {
            for &idx in &order {
                if let Some(r) = try_one(&g.frames[idx].2, 2.5) {
                    used_relaxed = true;
                    c = Some(r);
                    break;
                }
            }
        }
        let Some(c) = c else { continue };
        let parsed = match Ax25Frame::parse(&c.data) {
            Ok(p) => p,
            Err(_) => continue,
        };
        let info_start = (c.data.len() - parsed.info.len()) * 8;
        let correction_header_only = c.flips.iter().all(|&p| p < info_start);
        // A widened-gate correction is trusted only for the address/control
        // header.  Widening it over the information field would let the
        // search invent payload bytes that still pass CRC and AX.25
        // validation (several false Track 1/2 repairs had exactly that
        // shape).  Restricting it to the header keeps the corrected payload
        // identical to what the demodulator actually produced.
        if used_relaxed && !correction_header_only {
            continue;
        }
        let body = parsed.body_key();
        let kk = (key_of(&c.data), k.1);
        match repaired.get_mut(&kk) {
            Some(a) => {
                for i in 0..32 {
                    a.phases[i] |= g.phases[i];
                }
                for i in 0..4 {
                    a.families[i] |= g.families[i];
                }
                a.agreement += g.agreement;
                a.relaxed |= used_relaxed;
                a.header_only &= correction_header_only;
                a.flips = a.flips.min(c.flips.len());
                a.flip_energy = a.flip_energy.min(c.flip_energy);
                a.mean_confidence = a.mean_confidence.max(raw.mean_confidence());
                a.min_confidence = a.min_confidence.max(raw.min_confidence());
            }
            None => {
                repaired_order.push(kk);
                repaired.insert(
                    kk,
                    CorrAgg {
                        data: c.data,
                        body,
                        time_s: g.time_s,
                        hypothesis: g.hypothesis,
                        phases: g.phases,
                        families: g.families,
                        agreement: g.agreement,
                        flips: c.flips.len(),
                        flip_energy: c.flip_energy,
                        mean_confidence: raw.mean_confidence(),
                        min_confidence: raw.min_confidence(),
                        relaxed: used_relaxed,
                        header_only: correction_header_only,
                    },
                );
            }
        }
    }

    for kk in repaired_order {
        let Some(a) = repaired.remove(&kk) else {
            continue;
        };
        let phases = a.phases.iter().filter(|&&b| b).count();
        let families = a.families.iter().filter(|&&b| b).count();
        let parsed = match Ax25Frame::parse(&a.data) {
            Ok(p) => p,
            Err(_) => continue,
        };
        // An NMEA sentence's *HH checksum is independent evidence on top of
        // the 16-bit FCS (and is validated below).  Two timing phases plus a
        // valid sentence checksum is therefore as trustworthy as three bare
        // phases; this is what recovers KF6KED's GGA frame on the
        // de-emphasized twin, where only two phases reproduce the candidate.
        let nmea_confirmed = parsed.has_valid_nmea_checksum();
        // A single-bit repair is uniquely determined by the syndrome and, when
        // it is confined to the header, cannot alter the information field.
        // The three-phase rule exists to reject CRC-blessed noise; a one-bit
        // header fix from one timing phase is far more specific than that
        // (this recovers KD6VLP on the flat twin, where only one phase
        // reproduces the candidate).
        //
        // A four-bit (two adjacent-pair) repair is likewise accepted from a
        // single phase when every flipped bit is in the header: the payload is
        // untouched, and the two pairs still have to pass the soft-reliability
        // gate.  This recovers WA6LAW-14 on the de-emphasized twin, whose
        // errors are confined to the digipeater path and PID.
        let one_bit_header = a.flips == 1 && a.header_only;
        let four_bit_header = a.flips == 4 && a.header_only;
        if phases < opts.min_correction_phases
            && families < 2
            && !(nmea_confirmed && phases >= 2)
            && !one_bit_header
            && !four_bit_header
        {
            continue;
        }
        if !parsed.is_plausible_corrected() {
            continue;
        }
        let base = opts
            .correction
            .as_ref()
            .map(|c| c.max_flip_energy)
            .unwrap_or(f32::INFINITY);
        // A four-bit repair is two wrong tone decisions.  Accept a higher
        // total energy only when several timing phases independently produced
        // the same corrupted candidate; otherwise the confident-bit search
        // would manufacture frames.
        // The strongest validation: the packet body (source, destination,
        // control, PID and information) must already have been decoded
        // cleanly from some copy of this packet.  Random CRC collisions do
        // not reproduce a known body.  For frames with no clean sibling, fall
        // back to a strict soft-energy test.
        let whitelisted = clean_bodies.contains(&a.body);
        // A repair that invents a digipeater call not seen anywhere in the
        // clean decodes is a corrupted path, not a new packet.
        let digis_known = parsed.digipeaters.iter().all(|d| {
            known_digis.contains(&(d.call.clone(), d.ssid)) || is_standard_aprs_alias(&d.call)
        });
        let type_known = match parsed.info.first() {
            None => true,
            Some(&first) => clean_types
                .get(&(
                    parsed.src.call.clone(),
                    parsed.src.ssid,
                    parsed.dest.call.clone(),
                    parsed.dest.ssid,
                    parsed.control,
                    parsed.pid,
                ))
                .is_none_or(|types| types.contains(&first)),
        };
        // The widened gate exists because a weak bit can be confidently wrong
        // on one demodulator while several other phases agree on the frame
        // (Track 1's W6OFR).  Let the final soft-energy test scale with it;
        // otherwise the gate would be undone here.
        let base = if a.relaxed || one_bit_header {
            base * 2.5
        } else {
            base
        };
        let accept = if !digis_known || !type_known {
            false
        } else if whitelisted {
            true
        } else if a.flips >= 3 {
            a.flip_energy / (a.flips as f32) <= 0.5
        } else {
            a.flip_energy <= base
        };
        if !accept {
            continue;
        }
        out.push(DetectedFrame {
            raw: a.data,
            ax25: parsed,
            time_s: a.time_s,
            crc_ok: true,
            corrected: true,
            flips: a.flips,
            flip_energy: a.flip_energy,
            hypothesis: a.hypothesis,
            agreement: a.agreement,
            phases,
            families,
            mean_confidence: a.mean_confidence,
            min_confidence: a.min_confidence,
        });
    }

    // Merge decodes of the same transmission using a sliding time window.
    // Fixed time buckets are wrong here: different hypotheses report frame
    // ends a few milliseconds apart, and a bucket boundary must not turn one
    // transmission into two.
    let mut items = out;
    items.sort_by(|a, b| {
        key_of(&a.raw).cmp(&key_of(&b.raw)).then(
            a.time_s
                .partial_cmp(&b.time_s)
                .unwrap_or(std::cmp::Ordering::Equal),
        )
    });
    let mut out: Vec<DetectedFrame> = Vec::with_capacity(items.len());
    for f in items {
        if let Some(last) = out.last_mut() {
            if key_of(&last.raw) == key_of(&f.raw)
                && (f.time_s - last.time_s).abs() <= opts.dedupe_window_s.max(1e-3)
            {
                last.agreement += f.agreement;
                last.phases = last.phases.max(f.phases);
                last.families = last.families.max(f.families);
                last.mean_confidence = last.mean_confidence.max(f.mean_confidence);
                last.min_confidence = last.min_confidence.max(f.min_confidence);
                if last.corrected && !f.corrected {
                    let a = last.agreement;
                    let p = last.phases;
                    let fa = last.families;
                    let mc = last.mean_confidence;
                    let nc = last.min_confidence;
                    *last = f;
                    last.agreement = a;
                    last.phases = p;
                    last.families = fa;
                    last.mean_confidence = mc;
                    last.min_confidence = nc;
                }
                continue;
            }
        }
        out.push(f);
    }

    // A repaired payload that is merely a corrupted variant of a frame we
    // already decoded cleanly at the same instant is a false repair: the
    // syndrome search found *a* bit pattern satisfying the CRC, not the
    // transmitted one.  Drop it.  (The true frame is already in `out`.)
    let clean: Vec<usize> = (0..out.len()).filter(|&i| !out[i].corrected).collect();
    let mut drop = vec![false; out.len()];
    for i in 0..out.len() {
        if !out[i].corrected {
            continue;
        }
        let body_i = out[i].ax25.body_bytes();
        for &j in &clean {
            if (out[i].time_s - out[j].time_s).abs() > 1.5 {
                continue;
            }
            let body_j = out[j].ax25.body_bytes();
            // An identical body is a legitimate new digipeater path and must
            // be kept; only compare raw frames when the bodies differ.
            if body_i == body_j {
                continue;
            }
            if let Some(d) = bit_distance(&body_i, &body_j) {
                if d <= 12 {
                    drop[i] = true;
                    break;
                }
            }
            // A repaired body that is *similar but not identical* to a body
            // decoded cleanly at the same instant is a corrupted variant.
            if let Some(d) = similar_bodies(&body_i, &body_j) {
                if (1..=40).contains(&d) {
                    drop[i] = true;
                    break;
                }
            }
        }
    }
    // Also collapse multiple repaired variants of one transmission, keeping
    // the one the demodulator was least confident about (lowest repair
    // energy).
    let kept = out;
    let mut filtered: Vec<DetectedFrame> = Vec::with_capacity(kept.len());
    for i in 0..kept.len() {
        if drop[i] {
            continue;
        }
        if kept[i].corrected {
            let mut replaced = false;
            let mut remove: Option<usize> = None;
            for (k, f) in filtered.iter().enumerate() {
                if !f.corrected || (f.time_s - kept[i].time_s).abs() > 1.5 {
                    continue;
                }
                if let Some(d) = bit_distance(&f.raw, &kept[i].raw) {
                    if d <= 12 {
                        if kept[i].flip_energy < f.flip_energy {
                            remove = Some(k);
                        } else {
                            replaced = true;
                        }
                        break;
                    }
                }
            }
            if let Some(k) = remove {
                filtered.remove(k);
            } else if replaced {
                continue;
            }
        }
        filtered.push(kept[i].clone());
    }
    let mut out = filtered;
    out.sort_by(|a, b| {
        a.time_s
            .partial_cmp(&b.time_s)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    out
}

/// Diagnostic: every HDLC frame emitted by every hypothesis, before any
/// merging, filtering or correction.
#[derive(Clone, Debug)]
pub struct RawHit {
    pub time_s: f64,
    pub data: Vec<u8>,
    /// Full frame bytes including the two FCS octets.
    pub full: Vec<u8>,
    pub crc_ok: bool,
    pub confidence: f32,
    pub phase: usize,
    pub family: u8,
    pub hypothesis: String,
}

pub fn decode_raw(samples: &[f32], opts: &DecodeOptions) -> Vec<RawHit> {
    let n = opts.hypotheses.len().max(1);
    let threads = std::thread::available_parallelism()
        .map(|v| v.get())
        .unwrap_or(1)
        .min(n);
    let mut out = Vec::new();
    let run = |hs: &[Hypothesis]| -> Vec<RawHit> {
        let mut v = Vec::new();
        for h in hs {
            for hit in run_hypothesis(samples, h) {
                v.push(RawHit {
                    time_s: hit.time_s,
                    data: hit.frame.data.clone(),
                    full: hit.frame.bytes.clone(),
                    crc_ok: hit.frame.crc_ok,
                    confidence: hit.frame.mean_confidence(),
                    phase: hit.phase,
                    family: hit.family,
                    hypothesis: h.name.clone(),
                });
            }
        }
        v
    };
    if threads <= 1 {
        out = run(&opts.hypotheses);
    } else {
        let chunk = n.div_ceil(threads);
        let parts: Vec<Vec<RawHit>> = std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for group in opts.hypotheses.chunks(chunk) {
                handles.push(scope.spawn(move || run(group)));
            }
            handles
                .into_iter()
                .map(|h| h.join().expect("demod thread panicked"))
                .collect()
        });
        for p in parts {
            out.extend(p);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn similar_bodies_tolerates_one_indel() {
        let clean = b"=3410.20N/11819.98W_Home QTH, Burbank, CA.\r";
        let corrupt = b"=3410.20N/11819.98W_Home QTH, Burbank,8CA.";
        // Dropping the trailing CR aligns the rest with a two-bit difference.
        assert_eq!(similar_bodies(clean, corrupt), Some(2));
        // At equal length this is bitwise Hamming distance ('c' vs 'd' differ
        // in three bits).
        assert_eq!(similar_bodies(b"abc", b"abd"), Some(3));
        // Length differences beyond one byte are not treated as variants for
        // short bodies...
        assert_eq!(similar_bodies(b"abc", b"abcdef"), None);
        // ...but a real 7-byte truncation (a header repair that changes the
        // address count) aligns as a prefix and is caught.
        let clean =
            b"!3419.82N111836.06W#PHG6860/W1 on Oat Mtn./A=003747/k6ccc@amsat.org for info\r";
        let truncated = b"!3419.82N111836.06W#PPG6860/W1 on Oat Mtn./A=003747/k6ccc@amsat.org fo";
        assert!(similar_bodies(clean, truncated).unwrap() <= 40);
    }
}
