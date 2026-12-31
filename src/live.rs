//! Live audio input/output for the AX.25 softmodem.
//!
//! This module wraps the platform audio API (cpal, which on Linux talks to
//! ALSA; the ALSA `default` PCM routes through PipeWire/PulseAudio when a
//! sound server is running) and provides:
//!
//! * input capture with an explicit sample rate/channel choice and a
//!   non-blocking path from the real-time callback to a consumer thread;
//! * output playback of a finished AFSK transmission, with a stop flag so a
//!   long transmission can be aborted cleanly;
//! * simultaneous WAV recording of several inputs (typically the wideband
//!   discriminator output and the receiver's speaker audio), each at its own
//!   native rate;
//! * a carrier-sense (DCD) detector driven by audio energy with either a
//!   fixed dBFS threshold or an adaptive noise-floor mode;
//! * a streaming multi-hypothesis receiver that keeps up with real time; and
//! * a transmit scheduler that combines CSMA, PTT and playback.
//!
//! All device I/O lives behind small, mockable pieces: the CSMA decision
//! logic is in [`crate::csma`], PTT is in [`crate::ptt`], and the AFSK
//! generation is in [`crate::tx`].

use std::collections::{HashSet, VecDeque};
use std::fs::File;
use std::io::BufWriter;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender, TrySendError};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, Sample, SampleFormat, SizedSample, SupportedStreamConfig};

use crate::afsk::{AfskDemod, AfskFront, Complex, front_key};
use crate::afsk_aplus::APlusDemod;
use crate::afsk_mag::AfskMagDemod;
use crate::ax25::Ax25Frame;
use crate::csma::{Csma, CsmaAction};
use crate::fec::{CorrectionConfig, syndrome_correct_ax25};
use crate::g3ruh::G3ruhStreamDemod;
use crate::hdlc::{DecodedFrame as HdlcFrame, HdlcConfig};
use crate::modem::{Detector, Hypothesis, default_bell202_hypotheses};
use crate::ptt::Ptt;

/// Preferred capture/output rate when the device supports it.
pub const DEFAULT_RATE: u32 = 48_000;

// ---------------------------------------------------------------------------
// Device enumeration and selection
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, serde::Serialize)]
pub struct ConfigSummary {
    pub channels: Vec<u16>,
    pub min_rate: u32,
    pub max_rate: u32,
    pub formats: Vec<String>,
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct DeviceInfo {
    pub id: String,
    pub name: String,
    pub input: Option<ConfigSummary>,
    pub output: Option<ConfigSummary>,
    pub default_input: bool,
    pub default_output: bool,
}

fn summarize(
    ranges: impl Iterator<Item = cpal::SupportedStreamConfigRange>,
) -> Option<ConfigSummary> {
    let mut channels = Vec::new();
    let mut formats = Vec::new();
    let mut min_rate = u32::MAX;
    let mut max_rate = 0;
    let mut any = false;
    for r in ranges {
        any = true;
        if !channels.contains(&r.channels()) {
            channels.push(r.channels());
        }
        let f = format!("{}", r.sample_format());
        if !formats.contains(&f) {
            formats.push(f);
        }
        min_rate = min_rate.min(r.min_sample_rate());
        max_rate = max_rate.max(r.max_sample_rate());
    }
    any.then(|| {
        channels.sort_unstable();
        ConfigSummary {
            channels,
            min_rate,
            max_rate,
            formats,
        }
    })
}

/// Enumerate every audio device the default host reports.
pub fn list_devices() -> Result<Vec<DeviceInfo>> {
    let host = cpal::default_host();
    let default_input = host.default_input_device().and_then(|d| d.id().ok());
    let default_output = host.default_output_device().and_then(|d| d.id().ok());
    let mut out = Vec::new();
    let devices = host
        .devices()
        .context("enumerating audio devices")?
        .collect::<Vec<_>>();
    for d in devices {
        let Ok(id) = d.id() else { continue };
        let id_s = id.to_string();
        let input = d
            .supported_input_configs()
            .ok()
            .and_then(|r| summarize(r.collect::<Vec<_>>().into_iter()));
        let output = d
            .supported_output_configs()
            .ok()
            .and_then(|r| summarize(r.collect::<Vec<_>>().into_iter()));
        out.push(DeviceInfo {
            default_input: default_input.as_ref() == Some(&id),
            default_output: default_output.as_ref() == Some(&id),
            id: id_s,
            name: d.to_string(),
            input,
            output,
        });
    }
    Ok(out)
}

/// Resolve a device selector.
///
/// `None` or `"default"` selects the host default.  Otherwise the selector
/// may be a full cpal device id (`alsa:hw:CARD=YOURDEVICE,DEV=0`), an exact device
/// name, or a case-insensitive substring of either.  Ambiguous substrings are
/// rejected with the candidate list.
pub fn select_device(selector: Option<&str>, want_input: bool) -> Result<cpal::Device> {
    let host = cpal::default_host();
    let default = if want_input {
        host.default_input_device()
    } else {
        host.default_output_device()
    };
    let Some(sel) = selector else {
        return default.with_context(|| {
            format!(
                "no default {} device; use `live devices` and pass one explicitly",
                if want_input { "input" } else { "output" }
            )
        });
    };
    if sel.is_empty() || sel.eq_ignore_ascii_case("default") {
        return default.with_context(|| {
            format!(
                "no default {} device; use `live devices` and pass one explicitly",
                if want_input { "input" } else { "output" }
            )
        });
    }
    if let Ok(id) = sel.parse::<cpal::DeviceId>()
        && let Some(d) = host.device_by_id(&id)
    {
        return Ok(d);
    }
    let devices = host
        .devices()
        .context("enumerating audio devices")?
        .collect::<Vec<_>>();
    let supports = |d: &cpal::Device| {
        if want_input {
            d.supported_input_configs()
                .map(|mut i| i.next().is_some())
                .unwrap_or(false)
        } else {
            d.supported_output_configs()
                .map(|mut i| i.next().is_some())
                .unwrap_or(false)
        }
    };
    let needle = sel.to_ascii_lowercase();
    let exact: Vec<&cpal::Device> = devices
        .iter()
        .filter(|d| supports(d))
        .filter(|d| d.id().map(|i| i.to_string() == sel).unwrap_or(false) || d.to_string() == sel)
        .collect();
    let candidates: Vec<&cpal::Device> = if exact.is_empty() {
        devices
            .iter()
            .filter(|d| supports(d))
            .filter(|d| {
                d.id()
                    .map(|i| i.to_string().to_ascii_lowercase().contains(&needle))
                    .unwrap_or(false)
                    || d.to_string().to_ascii_lowercase().contains(&needle)
            })
            .collect()
    } else {
        exact
    };
    match candidates.len() {
        0 => bail!(
            "no audio {} device matches {sel:?}; run `live devices`",
            if want_input { "input" } else { "output" }
        ),
        1 => Ok(candidates[0].clone()),
        _ => {
            let names: Vec<String> = candidates
                .iter()
                .map(|d| {
                    d.id()
                        .map(|i| i.to_string())
                        .unwrap_or_else(|_| d.to_string())
                })
                .collect();
            bail!(
                "device selector {sel:?} is ambiguous; candidates: {}",
                names.join(", ")
            )
        }
    }
}

fn format_score(f: SampleFormat) -> i32 {
    match f {
        SampleFormat::F32 => 60,
        SampleFormat::I16 => 50,
        SampleFormat::I32 => 40,
        SampleFormat::I24 => 35,
        SampleFormat::F64 => 30,
        SampleFormat::U16 => 20,
        SampleFormat::U8 => 10,
        SampleFormat::I8 => 10,
        SampleFormat::U24 => 5,
        SampleFormat::I64 | SampleFormat::U32 | SampleFormat::U64 => 1,
        _ => -1,
    }
}

/// Choose a stream configuration, honouring an explicit rate and/or channel
/// count when the device supports them.
pub fn choose_config(
    device: &cpal::Device,
    input: bool,
    rate: Option<u32>,
    channels: Option<u16>,
) -> Result<SupportedStreamConfig> {
    let default = if input {
        device.default_input_config().ok()
    } else {
        device.default_output_config().ok()
    };
    let ranges: Vec<cpal::SupportedStreamConfigRange> = if input {
        device
            .supported_input_configs()
            .context("querying input configurations")?
            .collect()
    } else {
        device
            .supported_output_configs()
            .context("querying output configurations")?
            .collect()
    };
    if ranges.is_empty() {
        bail!(
            "device has no supported {} configurations",
            if input { "input" } else { "output" }
        );
    }
    let default_rate = default.map(|d| d.sample_rate());
    let mut best: Option<(i32, SupportedStreamConfig)> = None;
    for r in ranges {
        if r.sample_format().is_dsd() || format_score(r.sample_format()) < 0 {
            continue;
        }
        if let Some(ch) = channels
            && r.channels() != ch
        {
            continue;
        }
        let target_rate = if let Some(req) = rate {
            if !r.contains_rate(req) {
                continue;
            }
            req
        } else if let Some(dr) = default_rate {
            if r.contains_rate(dr) {
                dr
            } else if let Some(c) = r.try_with_standard_sample_rate() {
                c.sample_rate()
            } else {
                r.max_sample_rate()
            }
        } else if let Some(c) = r.try_with_standard_sample_rate() {
            c.sample_rate()
        } else {
            r.max_sample_rate()
        };
        let Some(cfg) = r.try_with_sample_rate(target_rate) else {
            continue;
        };
        let mut score = format_score(cfg.sample_format());
        if let Some(d) = default {
            if d.channels() == cfg.channels() {
                score += 8;
            }
            if d.sample_rate() == cfg.sample_rate() {
                score += 4;
            }
        }
        if channels.is_none() && cfg.channels() == 1 {
            score += 1;
        }
        if best.as_ref().is_none_or(|(s, _)| score > *s) {
            best = Some((score, cfg));
        }
    }
    if let Some((_, cfg)) = best {
        return Ok(cfg);
    }
    if rate.is_none()
        && channels.is_none()
        && let Some(d) = default
    {
        return Ok(d);
    }
    bail!(
        "no {} configuration with rate={rate:?} channels={channels:?}; device supports {}",
        if input { "input" } else { "output" },
        describe_ranges(device, input)
    )
}

fn describe_ranges(device: &cpal::Device, input: bool) -> String {
    let ranges: Vec<cpal::SupportedStreamConfigRange> = if input {
        device
            .supported_input_configs()
            .map(|r| r.collect())
            .unwrap_or_default()
    } else {
        device
            .supported_output_configs()
            .map(|r| r.collect())
            .unwrap_or_default()
    };
    ranges
        .iter()
        .map(|r| {
            format!(
                "{}ch {}-{}Hz {}",
                r.channels(),
                r.min_sample_rate(),
                r.max_sample_rate(),
                r.sample_format()
            )
        })
        .collect::<Vec<_>>()
        .join("; ")
}

// ---------------------------------------------------------------------------
// Capture
// ---------------------------------------------------------------------------

/// An open input stream feeding `f32` blocks to a consumer thread.
///
/// The cpal stream stays on the thread that created it (streams are not
/// guaranteed to be `Send`); only the receiving half travels to the consumer.
pub struct Capture {
    stream: cpal::Stream,
    pub rx: Receiver<Vec<f32>>,
    pub device_name: String,
    pub sample_rate: u32,
    pub channels: u16,
    pub sample_format: SampleFormat,
    pub overflow_blocks: Arc<AtomicU64>,
    pub errored: Arc<AtomicBool>,
}

impl Capture {
    pub fn open(selector: Option<&str>, rate: Option<u32>, channels: Option<u16>) -> Result<Self> {
        let device = select_device(selector, true)?;
        let device_name = device.to_string();
        let config = choose_config(&device, true, rate, channels)?;
        let sample_rate = config.sample_rate();
        let n_channels = config.channels();
        let sample_format = config.sample_format();

        let (tx, rx) = mpsc::sync_channel::<Vec<f32>>(64);
        let overflow_blocks = Arc::new(AtomicU64::new(0));
        let errored = Arc::new(AtomicBool::new(false));
        let stream = build_input_stream(
            &device,
            &config.config(),
            tx,
            overflow_blocks.clone(),
            errored.clone(),
            sample_format,
        )?;
        stream.play().context("starting input stream")?;
        Ok(Self {
            stream,
            rx,
            device_name,
            sample_rate,
            channels: n_channels,
            sample_format,
            overflow_blocks,
            errored,
        })
    }

    pub fn pause(&self) {
        let _ = self.stream.pause();
    }

    /// Number of audio blocks dropped because the consumer fell behind.
    pub fn dropped_blocks(&self) -> u64 {
        self.overflow_blocks.load(Ordering::Relaxed)
    }
}

fn build_input_stream(
    device: &cpal::Device,
    config: &cpal::StreamConfig,
    tx: SyncSender<Vec<f32>>,
    overflow: Arc<AtomicU64>,
    errored: Arc<AtomicBool>,
    format: SampleFormat,
) -> Result<cpal::Stream> {
    macro_rules! arm {
        ($ty:ty) => {
            build_input_typed::<$ty>(device, config, tx, overflow, errored)
        };
    }
    match format {
        SampleFormat::I8 => arm!(i8),
        SampleFormat::I16 => arm!(i16),
        SampleFormat::I24 => arm!(cpal::I24),
        SampleFormat::I32 => arm!(i32),
        SampleFormat::I64 => arm!(i64),
        SampleFormat::U8 => arm!(u8),
        SampleFormat::U16 => arm!(u16),
        SampleFormat::U24 => arm!(cpal::U24),
        SampleFormat::U32 => arm!(u32),
        SampleFormat::U64 => arm!(u64),
        SampleFormat::F32 => arm!(f32),
        SampleFormat::F64 => arm!(f64),
        other => bail!("unsupported input sample format {other}"),
    }
}

fn build_input_typed<T>(
    device: &cpal::Device,
    config: &cpal::StreamConfig,
    tx: SyncSender<Vec<f32>>,
    overflow: Arc<AtomicU64>,
    errored: Arc<AtomicBool>,
) -> Result<cpal::Stream>
where
    T: SizedSample,
    f32: FromSample<T>,
{
    let err_fn = move |err: cpal::Error| {
        eprintln!("audio input error: {err}");
        errored.store(true, Ordering::Relaxed);
    };
    let stream = device
        .build_input_stream::<T, _, _>(
            *config,
            move |data: &[T], _: &cpal::InputCallbackInfo| {
                let mut block = Vec::with_capacity(data.len());
                for &s in data {
                    block.push(f32::from_sample(s));
                }
                match tx.try_send(block) {
                    Ok(()) => {}
                    Err(TrySendError::Full(_)) | Err(TrySendError::Disconnected(_)) => {
                        overflow.fetch_add(1, Ordering::Relaxed);
                    }
                }
            },
            err_fn,
            None,
        )
        .context("building input stream")?;
    Ok(stream)
}

// ---------------------------------------------------------------------------
// Playback
// ---------------------------------------------------------------------------

struct PlaybackSource {
    samples: Vec<f32>,
    pos: usize,
}

impl PlaybackSource {
    /// Copy as much of the source as fits into `out`; return how many samples
    /// remain unplayed.  Split out from the audio callback so it can be
    /// tested without a device (the callback writes directly into the typed
    /// output buffer to avoid per-callback allocation).
    #[cfg(test)]
    fn fill(&mut self, out: &mut [f32]) -> usize {
        let mut filled = 0usize;
        while filled < out.len() && self.pos < self.samples.len() {
            out[filled] = self.samples[self.pos];
            self.pos += 1;
            filled += 1;
        }
        self.samples.len() - self.pos
    }
}

/// An output stream that plays a mono buffer to every output channel.
pub struct Playback {
    stream: cpal::Stream,
    source: Arc<std::sync::Mutex<PlaybackSource>>,
    remaining: Arc<AtomicUsize>,
    pub device_name: String,
    pub sample_rate: u32,
    pub channels: u16,
    /// Extra wait after the callback drains the buffer, to cover the device's
    /// own buffering before PTT is released.
    pub drain: Duration,
}

impl Playback {
    pub fn open(selector: Option<&str>, rate: Option<u32>, channels: Option<u16>) -> Result<Self> {
        let device = select_device(selector, false)?;
        let device_name = device.to_string();
        let config = choose_config(&device, false, rate, channels)?;
        let sample_rate = config.sample_rate();
        let n_channels = config.channels();
        let sample_format = config.sample_format();
        let source = Arc::new(std::sync::Mutex::new(PlaybackSource {
            samples: Vec::new(),
            pos: 0,
        }));
        let remaining = Arc::new(AtomicUsize::new(0));
        let stream = build_output_stream(
            &device,
            &config.config(),
            source.clone(),
            remaining.clone(),
            sample_format,
        )?;
        Ok(Self {
            stream,
            source,
            remaining,
            device_name,
            sample_rate,
            channels: n_channels,
            drain: Duration::from_millis(150),
        })
    }

    /// Play a mono buffer, duplicating it across all output channels.
    ///
    /// Returns `Ok(true)` when the whole buffer played, `Ok(false)` when
    /// `stop` was raised first.  The stream is paused again in either case.
    pub fn play(&self, mono: &[f32], stop: &AtomicBool) -> Result<bool> {
        let mut interleaved = Vec::with_capacity(mono.len().saturating_mul(self.channels as usize));
        for &s in mono {
            for _ in 0..self.channels {
                interleaved.push(s);
            }
        }
        {
            let mut src = self.source.lock().expect("playback buffer poisoned");
            src.samples = interleaved;
            src.pos = 0;
        }
        let total = self.source.lock().unwrap().samples.len();
        self.remaining.store(total, Ordering::SeqCst);
        if total == 0 {
            return Ok(true);
        }
        self.stream.play().context("starting playback")?;
        let mut completed = false;
        let deadline = Instant::now()
            + Duration::from_secs_f64(total as f64 / self.sample_rate as f64)
            + Duration::from_secs(5);
        while Instant::now() < deadline {
            if stop.load(Ordering::SeqCst) {
                break;
            }
            if self.remaining.load(Ordering::Acquire) == 0 {
                completed = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(3));
        }
        if completed {
            std::thread::sleep(self.drain);
        }
        let _ = self.stream.pause();
        if !completed {
            self.remaining.store(0, Ordering::SeqCst);
        }
        Ok(completed)
    }
}

fn build_output_stream(
    device: &cpal::Device,
    config: &cpal::StreamConfig,
    source: Arc<std::sync::Mutex<PlaybackSource>>,
    remaining: Arc<AtomicUsize>,
    format: SampleFormat,
) -> Result<cpal::Stream> {
    macro_rules! arm {
        ($ty:ty) => {
            build_output_typed::<$ty>(device, config, source, remaining)
        };
    }
    match format {
        SampleFormat::I8 => arm!(i8),
        SampleFormat::I16 => arm!(i16),
        SampleFormat::I24 => arm!(cpal::I24),
        SampleFormat::I32 => arm!(i32),
        SampleFormat::I64 => arm!(i64),
        SampleFormat::U8 => arm!(u8),
        SampleFormat::U16 => arm!(u16),
        SampleFormat::U24 => arm!(cpal::U24),
        SampleFormat::U32 => arm!(u32),
        SampleFormat::U64 => arm!(u64),
        SampleFormat::F32 => arm!(f32),
        SampleFormat::F64 => arm!(f64),
        other => bail!("unsupported output sample format {other}"),
    }
}

fn build_output_typed<T>(
    device: &cpal::Device,
    config: &cpal::StreamConfig,
    source: Arc<std::sync::Mutex<PlaybackSource>>,
    remaining: Arc<AtomicUsize>,
) -> Result<cpal::Stream>
where
    T: SizedSample + FromSample<f32>,
{
    let err_fn = |err: cpal::Error| eprintln!("audio output error: {err}");
    let stream = device
        .build_output_stream::<T, _, _>(
            *config,
            move |out: &mut [T], _: &cpal::OutputCallbackInfo| {
                for x in out.iter_mut() {
                    *x = T::from_sample(0.0f32);
                }
                if let Ok(mut src) = source.try_lock() {
                    let mut filled = 0usize;
                    while filled < out.len() && src.pos < src.samples.len() {
                        out[filled] = T::from_sample(src.samples[src.pos]);
                        src.pos += 1;
                        filled += 1;
                    }
                    remaining.store(src.samples.len() - src.pos, Ordering::Release);
                }
            },
            err_fn,
            None,
        )
        .context("building output stream")?;
    Ok(stream)
}

// ---------------------------------------------------------------------------
// Recording
// ---------------------------------------------------------------------------

/// A mono/stereo 16-bit WAV recorder fed from an audio consumer thread.
pub struct WavRecorder {
    writer: hound::WavWriter<BufWriter<File>>,
    pub path: PathBuf,
    pub sample_rate: u32,
    pub channels: u16,
    pub frames: u64,
}

impl WavRecorder {
    pub fn create(path: PathBuf, sample_rate: u32, channels: u16) -> Result<Self> {
        if channels == 0 {
            bail!("cannot record zero channels");
        }
        let spec = hound::WavSpec {
            channels,
            sample_rate,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let writer = hound::WavWriter::create(&path, spec)
            .with_context(|| format!("creating {}", path.display()))?;
        Ok(Self {
            writer,
            path,
            sample_rate,
            channels,
            frames: 0,
        })
    }

    /// Append interleaved samples in [-1, 1].
    pub fn push(&mut self, interleaved: &[f32]) -> Result<()> {
        for &s in interleaved {
            let v = (s.clamp(-1.0, 1.0) * i16::MAX as f32).round() as i16;
            self.writer.write_sample(v)?;
        }
        self.frames += (interleaved.len() / self.channels as usize) as u64;
        Ok(())
    }

    pub fn seconds(&self) -> f64 {
        self.frames as f64 / self.sample_rate as f64
    }

    pub fn finish(self) -> Result<()> {
        self.writer.finalize()?;
        Ok(())
    }
}

/// A UTC timestamp suitable for file names (`YYYYmmdd-HHMMSS`).
pub fn utc_stamp() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let (y, m, d) = civil_from_days(days);
    let (hh, mm, ss) = (rem / 3600, (rem % 3600) / 60, rem % 60);
    format!("{y:04}{m:02}{d:02}-{hh:02}{mm:02}{ss:02}")
}

/// Format an absolute UTC time as `YYYY-MM-DDTHH:MM:SS.mmmZ`.
pub fn utc_datetime(time: SystemTime) -> String {
    let d = time.duration_since(UNIX_EPOCH).unwrap_or_default();
    let secs = d.as_secs() as i64;
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let (y, m, day) = civil_from_days(days);
    format!(
        "{y:04}-{m:02}-{day:02}T{:02}:{:02}:{:02}.{:03}Z",
        rem / 3600,
        (rem % 3600) / 60,
        rem % 60,
        d.subsec_millis()
    )
}

/// Current UTC clock as `HH:MM:SS.mmm`, for monitor output.
pub fn utc_clock() -> String {
    let d = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let rem = d.as_secs() % 86_400;
    format!(
        "{:02}:{:02}:{:02}.{:03}",
        rem / 3600,
        (rem % 3600) / 60,
        rem % 60,
        d.subsec_millis()
    )
}

/// Howard Hinnant's `civil_from_days` (days since 1970-01-01 to Y-M-D).
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

// ---------------------------------------------------------------------------
// Carrier sense (DCD)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct DcdConfig {
    /// Absolute busy threshold in dBFS.  `None` enables the adaptive mode.
    pub threshold_dbfs: Option<f32>,
    /// Adaptive mode: how far above the tracked noise floor is "busy".
    pub above_floor_db: f32,
    /// Keep DCD asserted this long after the last loud block.
    pub hang: Duration,
}

impl Default for DcdConfig {
    fn default() -> Self {
        Self {
            threshold_dbfs: None,
            above_floor_db: 6.0,
            hang: Duration::from_millis(100),
        }
    }
}

/// Thread-safe carrier-sense state updated by the capture consumer and read
/// by the transmit scheduler.
pub struct DcdState {
    cfg: DcdConfig,
    start: Instant,
    /// Nanoseconds since `start` at the last busy observation; 0 = never.
    last_busy_ns: AtomicU64,
    /// Noise floor in dBFS, as f32 bits.
    floor_bits: AtomicU32,
    /// Whether any block has been observed (the first one seeds the floor).
    seeded: AtomicBool,
    /// Nanoseconds since `start` at the previous observation.
    last_obs_ns: AtomicU64,
}

fn now_ns(now: Instant, start: Instant) -> u64 {
    now.duration_since(start).as_nanos().min(u64::MAX as u128) as u64
}

impl DcdState {
    pub fn new(cfg: DcdConfig) -> Self {
        Self {
            cfg,
            start: Instant::now(),
            last_busy_ns: AtomicU64::new(0),
            floor_bits: AtomicU32::new((-90.0f32).to_bits()),
            seeded: AtomicBool::new(false),
            last_obs_ns: AtomicU64::new(0),
        }
    }

    pub fn config(&self) -> &DcdConfig {
        &self.cfg
    }

    /// RMS level of a block in dBFS (clamped at -120).
    pub fn level_dbfs(block: &[f32]) -> f32 {
        if block.is_empty() {
            return -120.0;
        }
        let sum: f64 = block.iter().map(|s| (*s as f64) * (*s as f64)).sum();
        let rms = (sum / block.len() as f64).sqrt();
        (20.0 * rms.max(1e-6).log10()) as f32
    }

    pub fn observe(&self, block: &[f32]) {
        self.observe_at(block, Instant::now());
    }

    /// Update the detector with a block at an explicit instant (test hook).
    ///
    /// Adaptive mode seeds its noise floor from the first block and then
    /// tracks it asymmetrically: quickly downwards, very slowly upwards.  A
    /// long transmission therefore cannot drag the floor up and hide itself,
    /// while a persistently noisy receiver still converges instead of
    /// latching busy forever.
    pub fn observe_at(&self, block: &[f32], now: Instant) {
        let db = Self::level_dbfs(block);
        let busy = match self.cfg.threshold_dbfs {
            Some(threshold) => db > threshold,
            None => {
                if !self.seeded.swap(true, Ordering::Relaxed) {
                    // First block: assume the channel is quiet.
                    self.floor_bits.store(db.to_bits(), Ordering::Relaxed);
                    self.last_obs_ns
                        .store(now_ns(now, self.start), Ordering::Relaxed);
                    false
                } else {
                    let floor = f32::from_bits(self.floor_bits.load(Ordering::Relaxed));
                    let now_ns = now_ns(now, self.start);
                    let prev = self.last_obs_ns.swap(now_ns, Ordering::Relaxed);
                    let dt = ((now_ns.saturating_sub(prev)) as f64 / 1e9).clamp(0.001, 1.0);
                    let delta = db - floor;
                    // Downward tau 0.3 s, upward tau 15 s.
                    let tau = if delta < 0.0 { 0.3 } else { 15.0 };
                    let alpha = 1.0 - (-dt / tau).exp();
                    let next = floor + delta * alpha as f32;
                    self.floor_bits.store(next.to_bits(), Ordering::Relaxed);
                    delta > self.cfg.above_floor_db
                }
            }
        };
        if busy {
            self.last_busy_ns
                .store(now_ns(now, self.start).max(1), Ordering::Relaxed);
        }
    }

    pub fn busy(&self) -> bool {
        self.busy_at(Instant::now())
    }

    pub fn busy_at(&self, now: Instant) -> bool {
        let last = self.last_busy_ns.load(Ordering::Relaxed);
        if last == 0 {
            return false;
        }
        let now_ns = now
            .duration_since(self.start)
            .as_nanos()
            .min(u64::MAX as u128) as u64;
        now_ns.saturating_sub(last) < self.cfg.hang.as_nanos().min(u64::MAX as u128) as u64
    }

    /// Current noise-floor estimate, for diagnostics.
    pub fn noise_floor_dbfs(&self) -> f32 {
        f32::from_bits(self.floor_bits.load(Ordering::Relaxed))
    }
}

// ---------------------------------------------------------------------------
// Streaming receiver
// ---------------------------------------------------------------------------

/// One frame recovered from the live audio stream.
#[derive(Clone, Debug)]
pub struct LiveFrame {
    /// Seconds since the capture stream started at the start of the burst.
    pub time_s: f64,
    pub ax25: Ax25Frame,
    pub data: Vec<u8>,
    pub corrected: bool,
    pub flips: usize,
    pub hypothesis: String,
    pub mean_confidence: f32,
    pub min_confidence: f32,
}

// The two demodulators are large structs, but they are stored behind a Vec
// and each element costs one enum-sized allocation either way.
#[allow(clippy::large_enum_variant)]
enum StreamDemod {
    /// Discriminator demodulator plus the index of its shared front-end
    /// stream in `LiveDecoder::disc_out`.
    Disc(AfskDemod, usize),
    Mag(AfskMagDemod),
    Aplus(APlusDemod),
    G3ruh(G3ruhStreamDemod),
}

impl StreamDemod {
    fn process(
        &mut self,
        samples: &[f32],
        sample_rate: f64,
        disc_out: &[Vec<(Complex, u64)>],
    ) -> Vec<(HdlcFrame, f64)> {
        match self {
            StreamDemod::Disc(d, front) => d
                .process_mixed(&disc_out[*front])
                .into_iter()
                .map(|f| {
                    let time_s = f.frame.start_sample as f64 / sample_rate;
                    (f.frame, time_s)
                })
                .collect(),
            StreamDemod::Mag(d) => d
                .process(samples)
                .into_iter()
                .map(|f| {
                    let time_s = f.frame.start_sample as f64 / sample_rate;
                    (f.frame, time_s)
                })
                .collect(),
            StreamDemod::Aplus(d) => d
                .process(samples)
                .into_iter()
                .map(|f| {
                    let time_s = f.frame.start_sample as f64 / sample_rate;
                    (f.frame, time_s)
                })
                .collect(),
            StreamDemod::G3ruh(d) => d
                .process(samples)
                .into_iter()
                .map(|f| {
                    let time_s = f.start_sample as f64 / sample_rate;
                    (f, time_s)
                })
                .collect(),
        }
    }

    fn flush(&mut self) -> Vec<(HdlcFrame, f64)> {
        match self {
            StreamDemod::G3ruh(d) => d
                .flush()
                .into_iter()
                .map(|f| {
                    let time_s = f.start_sample as f64 / d.sample_rate();
                    (f, time_s)
                })
                .collect(),
            _ => Vec::new(),
        }
    }
}

/// The hypotheses used for live decoding.
///
/// The discriminator bank plus the three inverse-de-emphasis envelope
/// branches keeps up with real time by a wide margin while retaining the
/// branches that matter for weak and de-emphasized audio.  The expensive A+
/// port is included when `aplus` is enabled; frequency-offset and
/// off-nominal-baud banks remain file-decoder only.
pub fn live_hypotheses(sample_rate: f64, aplus: bool) -> Vec<Hypothesis> {
    default_bell202_hypotheses(sample_rate, 1200.0)
        .into_iter()
        .filter(|h| {
            h.name.starts_with("disc")
                || matches!(
                    h.name.as_str(),
                    "shelf_deep_c800" | "rrc_shelf_dec2_c800" | "shelf_hi_dec2_c800"
                )
                || (aplus && h.name == "aplus_rrc")
        })
        .collect()
}

/// Maximum start-sample spread for candidates belonging to one burst.
///
/// Eight symbol periods separate back-to-back frames at high symbol rates.
/// AFSK receivers run several hypotheses whose envelope/RRC/shelf filters
/// have different group delays (up to ~11 ms across the live bank), so the
/// tolerance must exceed that spread or the same transmission is reported
/// twice by two branches.
fn burst_tolerance_for(sample_rate: f64, baud: f64) -> u64 {
    let symbols = ((sample_rate / baud.max(1.0)) * 8.0).ceil().max(1.0) as u64;
    if baud >= 4800.0 {
        symbols
    } else {
        symbols.max((sample_rate * 0.014).ceil() as u64)
    }
}

/// Real-time streaming receiver: feed arbitrary-sized mono blocks, get
/// completed frames back.  Hits from all hypotheses of one transmission are
/// arbitrated as a burst (a CRC-clean decode suppresses repaired variants, and
/// the best repair wins when no branch was clean), duplicate bursts are
/// collapsed, and optional CRC-aided repair is applied with the same one-shot
/// rules as the `decode --stdin` path.
pub struct LiveDecoder {
    demods: Vec<(String, StreamDemod)>,
    /// Shared discriminator front-ends, one per distinct [`front_key`], and
    /// each one's mixed output for the current input block.
    disc_fronts: Vec<AfskFront>,
    disc_out: Vec<Vec<(Complex, u64)>>,
    recent: VecDeque<RecentFrame>,
    fix: Option<CorrectionConfig>,
    allow_bad_checksums: bool,
    sample_rate: f64,
    /// Maximum start-sample spread for candidates of the same burst, scaled
    /// to the symbol period so 9600-baud back-to-back frames are not merged.
    burst_tolerance: u64,
    total_samples: u64,
    pub repaired: usize,
}

impl LiveDecoder {
    pub fn new(sample_rate: f64, fix_level: u8, aplus: bool) -> Self {
        Self::with_baud(sample_rate, fix_level, aplus, 1200.0)
    }

    /// Build a live decoder for 300-baud HF AFSK, 1200-baud Bell 202 AFSK or
    /// 9600-baud G3RUH.
    pub fn with_baud(sample_rate: f64, fix_level: u8, aplus: bool, baud: f64) -> Self {
        let mut demods = Vec::new();
        let mut disc_fronts: Vec<AfskFront> = Vec::new();
        let mut disc_keys: Vec<crate::afsk::AfskFrontKey> = Vec::new();
        if (baud - 9600.0).abs() < 0.5 {
            demods.push((
                "g3ruh".to_string(),
                StreamDemod::G3ruh(G3ruhStreamDemod::new(sample_rate, HdlcConfig::default())),
            ));
        } else {
            let hypotheses = if (baud - 300.0).abs() < 0.5 {
                crate::modem::default_hf300_hypotheses(sample_rate)
            } else {
                live_hypotheses(sample_rate, aplus)
            };
            for h in hypotheses {
                match h.detector {
                    Detector::Discriminator(cfg) => {
                        let key = front_key(&cfg);
                        let index = match disc_keys.iter().position(|&k| k == key) {
                            Some(index) => index,
                            None => {
                                disc_fronts.push(AfskFront::new(&cfg));
                                disc_keys.push(key);
                                disc_keys.len() - 1
                            }
                        };
                        demods.push((h.name, StreamDemod::Disc(AfskDemod::new_shared(cfg), index)));
                    }
                    Detector::Magnitude(cfg) => {
                        demods.push((h.name, StreamDemod::Mag(AfskMagDemod::new(cfg))));
                    }
                    Detector::DirewolfAPlus(cfg) => {
                        demods.push((h.name, StreamDemod::Aplus(APlusDemod::new(cfg))));
                    }
                }
            }
        }
        let disc_out = vec![Vec::new(); disc_fronts.len()];
        Self {
            demods,
            disc_fronts,
            disc_out,
            recent: VecDeque::new(),
            fix: (fix_level > 0).then_some(CorrectionConfig {
                max_flips: fix_level as usize,
                candidate_bits: 20,
                require_ax25: true,
                max_flip_energy: 1.2,
            }),
            allow_bad_checksums: false,
            sample_rate,
            burst_tolerance: burst_tolerance_for(sample_rate, baud),
            total_samples: 0,
            repaired: 0,
        }
    }

    pub fn set_allow_bad_checksums(&mut self, allow: bool) {
        self.allow_bad_checksums = allow;
    }

    pub fn hypotheses(&self) -> impl Iterator<Item = &str> {
        self.demods.iter().map(|(n, _)| n.as_str())
    }

    pub fn process(&mut self, mono: &[f32]) -> Vec<LiveFrame> {
        if mono.is_empty() {
            return Vec::new();
        }
        self.total_samples += mono.len() as u64;
        // Run each distinct discriminator front-end once, then feed every
        // hypothesis sharing it from the same mixed baseband stream.
        for (front, out) in self.disc_fronts.iter_mut().zip(self.disc_out.iter_mut()) {
            front.process(mono, out);
        }
        let mut hits: Vec<(f64, HdlcFrame, String)> = Vec::new();
        let disc_out = &self.disc_out;
        for (name, demod) in &mut self.demods {
            for (frame, t) in demod.process(mono, self.sample_rate, disc_out) {
                hits.push((t, frame, name.clone()));
            }
        }
        self.finish(hits)
    }

    /// Flush buffered demods at end of capture (G3RUH windows).
    pub fn flush(&mut self) -> Vec<LiveFrame> {
        let mut hits: Vec<(f64, HdlcFrame, String)> = Vec::new();
        for (name, demod) in &mut self.demods {
            for (frame, t) in demod.flush() {
                hits.push((t, frame, name.clone()));
            }
        }
        self.finish(hits)
    }

    fn finish(&mut self, mut hits: Vec<(f64, HdlcFrame, String)>) -> Vec<LiveFrame> {
        hits.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

        let mut candidates = Vec::new();
        for (time_s, frame, hypothesis) in hits {
            let (data, corrected, flips, flip_energy, flip_positions) = if frame.crc_ok {
                (frame.data.clone(), false, 0, 0.0, Vec::new())
            } else if let Some(cfg) = &self.fix {
                match syndrome_correct_ax25(&frame, cfg.max_flips) {
                    Some(c) => {
                        let count = c.flips.len();
                        (c.data, true, count, c.flip_energy, c.flips)
                    }
                    None => continue,
                }
            } else {
                continue;
            };
            let Ok(ax25) = Ax25Frame::parse(&data) else {
                continue;
            };
            if corrected && !ax25.is_plausible_corrected() {
                continue;
            }
            // A multi-bit single-phase repair that edits the information field
            // is a classic false repair: the FCS lets the search invent
            // plausible payload text (a comma here, a digit there).  Allow
            // header/FCS fixes, but leave payload-changing repairs to the
            // multi-phase file decoder.
            if corrected && flips >= 3 {
                let info_start = data.len().saturating_sub(ax25.info.len()) * 8;
                let info_end = data.len() * 8;
                if flip_positions
                    .iter()
                    .any(|&p| p >= info_start && p < info_end)
                {
                    continue;
                }
            }
            if !self.allow_bad_checksums && ax25.nmea_checksum_ok() == Some(false) {
                continue;
            }
            candidates.push(LiveCandidate {
                time_s,
                start_sample: frame.start_sample,
                hypothesis,
                ax25,
                data,
                corrected,
                flips,
                flip_energy,
                mean_confidence: frame.mean_confidence(),
                min_confidence: frame.min_confidence(),
            });
        }

        // All hypotheses see the same audio, so decodes of one transmission
        // share a start sample even when branches disagree on bits or one
        // truncates the frame.  Pick one winner per burst before deduping.
        let burst_tolerance = self.burst_tolerance;
        let clusters = cluster_bursts(candidates, burst_tolerance);
        let mut selected: Vec<LiveCandidate> = clusters
            .into_iter()
            .filter_map(select_burst_frame)
            .collect();
        selected.sort_by(|a, b| {
            a.time_s
                .partial_cmp(&b.time_s)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let mut out = Vec::new();
        for candidate in selected {
            let key = payload_key(&candidate.data);
            while let Some(old) = self.recent.front() {
                if candidate.time_s - old.time_s > 0.5 {
                    self.recent.pop_front();
                } else {
                    break;
                }
            }
            if self.recent.iter().any(|old| {
                old.key == key
                    && old.start_sample.abs_diff(candidate.start_sample) <= burst_tolerance
            }) {
                continue;
            }
            self.recent.push_back(RecentFrame {
                key,
                time_s: candidate.time_s,
                start_sample: candidate.start_sample,
            });
            if candidate.corrected {
                self.repaired += 1;
            }
            out.push(LiveFrame {
                time_s: candidate.time_s,
                mean_confidence: candidate.mean_confidence,
                min_confidence: candidate.min_confidence,
                ax25: candidate.ax25,
                data: candidate.data,
                corrected: candidate.corrected,
                flips: candidate.flips,
                hypothesis: candidate.hypothesis,
            });
        }
        out
    }

    /// Seconds of audio consumed so far.
    pub fn elapsed_s(&self) -> f64 {
        self.total_samples as f64 / self.sample_rate
    }
}

struct RecentFrame {
    key: u64,
    time_s: f64,
    start_sample: u64,
}

#[derive(Clone)]
struct LiveCandidate {
    time_s: f64,
    start_sample: u64,
    hypothesis: String,
    ax25: Ax25Frame,
    data: Vec<u8>,
    corrected: bool,
    flips: usize,
    flip_energy: f32,
    mean_confidence: f32,
    min_confidence: f32,
}

fn cluster_bursts(
    mut candidates: Vec<LiveCandidate>,
    burst_tolerance: u64,
) -> Vec<Vec<LiveCandidate>> {
    candidates.sort_by(|a, b| {
        a.start_sample.cmp(&b.start_sample).then_with(|| {
            a.time_s
                .partial_cmp(&b.time_s)
                .unwrap_or(std::cmp::Ordering::Equal)
        })
    });
    let mut clusters: Vec<Vec<LiveCandidate>> = Vec::new();
    for candidate in candidates {
        if let Some(last) = clusters.last_mut()
            && candidate.start_sample.saturating_sub(last[0].start_sample) <= burst_tolerance
        {
            last.push(candidate);
            continue;
        }
        clusters.push(vec![candidate]);
    }
    clusters
}

/// Choose the single frame to report for one burst.
///
/// A CRC-clean decode always wins; a repaired variant that differs from it is
/// a false repair.  With no clean decode, the payload needing the fewest bit
/// flips wins, with agreement across hypotheses breaking ties.
fn select_burst_frame(candidates: Vec<LiveCandidate>) -> Option<LiveCandidate> {
    let has_clean = candidates.iter().any(|c| !c.corrected);
    let pool: Vec<LiveCandidate> = if has_clean {
        candidates.into_iter().filter(|c| !c.corrected).collect()
    } else {
        candidates
    };
    let mut groups: Vec<Vec<LiveCandidate>> = Vec::new();
    for candidate in pool {
        if let Some(group) = groups.iter_mut().find(|g| g[0].data == candidate.data) {
            group.push(candidate);
        } else {
            groups.push(vec![candidate]);
        }
    }
    let mut best: Option<Vec<LiveCandidate>> = None;
    for group in groups {
        best = Some(match best {
            None => group,
            Some(prev) => {
                if group_better(&group, &prev, has_clean) {
                    group
                } else {
                    prev
                }
            }
        });
    }
    let group = best?;
    let mut iter = group.into_iter();
    let mut best = iter.next()?;
    for candidate in iter {
        let better = candidate.flips < best.flips
            || (candidate.flips == best.flips && candidate.flip_energy < best.flip_energy);
        if better {
            best = candidate;
        }
    }
    Some(best)
}

fn group_stats(group: &[LiveCandidate]) -> (usize, usize, usize, f32, f32, f64) {
    let min_flips = group.iter().map(|c| c.flips).min().unwrap_or(0);
    let hypotheses: HashSet<&str> = group.iter().map(|c| c.hypothesis.as_str()).collect();
    let count = group.len();
    let energy = group
        .iter()
        .map(|c| c.flip_energy)
        .fold(f32::INFINITY, f32::min);
    let confidence = group
        .iter()
        .map(|c| c.mean_confidence)
        .fold(0.0f32, f32::max);
    let time_s = group.iter().map(|c| c.time_s).fold(f64::INFINITY, f64::min);
    (
        min_flips,
        hypotheses.len(),
        count,
        energy,
        confidence,
        time_s,
    )
}

fn group_better(a: &[LiveCandidate], b: &[LiveCandidate], clean: bool) -> bool {
    let (af, au, ac, ae, aconf, at) = group_stats(a);
    let (bf, bu, bc, be, bconf, bt) = group_stats(b);
    if clean {
        au > bu || (au == bu && (ac > bc || (ac == bc && aconf > bconf)))
    } else {
        af < bf
            || (af == bf
                && (au > bu
                    || (au == bu && (ac > bc || (ac == bc && (ae < be || (ae == be && at < bt)))))))
    }
}

fn payload_key(data: &[u8]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    data.hash(&mut h);
    h.finish()
}

/// Convert interleaved samples to mono, either by selecting one channel or by
/// averaging all of them.
pub fn to_mono(block: &[f32], channels: u16, channel: Option<usize>) -> Vec<f32> {
    let ch = channels.max(1) as usize;
    if ch == 1 && channel.unwrap_or(0) == 0 {
        return block.to_vec();
    }
    let out_len = block.len() / ch;
    match channel {
        Some(c) if c < ch => block.iter().skip(c).step_by(ch).copied().collect(),
        _ => {
            let mut out = Vec::with_capacity(out_len);
            for frame in block.chunks_exact(ch) {
                out.push(frame.iter().sum::<f32>() / ch as f32);
            }
            out
        }
    }
}

// ---------------------------------------------------------------------------
// Transmission scheduling
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TxOutcome {
    /// The frame was keyed, played and unkeyed.
    Sent,
    /// A stop flag interrupted the wait or the transmission.
    Cancelled,
    /// No transmission opportunity appeared before the deadline.
    TimedOut,
}

/// Wait for CSMA clearance, key PTT, play `samples`, wait TXTAIL, unkey.
///
/// The caller has already added the leading/trailing flags to `samples`; the
/// TXDELAY and TXTAIL waits here are the keying delays around them.
#[allow(clippy::too_many_arguments)]
fn reset_aborted_wait(csma: &mut Csma, no_csma: bool) {
    if !no_csma {
        csma.reset();
    }
}

pub fn transmit(
    samples: &[f32],
    playback: &Playback,
    ptt: &mut Ptt,
    csma: &mut Csma,
    dcd: Option<&DcdState>,
    no_csma: bool,
    timeout: Duration,
    stop: &AtomicBool,
) -> Result<TxOutcome> {
    if !no_csma {
        let dcd = dcd.context("CSMA needs a discriminator input for carrier sense")?;
        let began = Instant::now();
        let poll = (csma.config().slot_time / 4)
            .clamp(Duration::from_millis(1), Duration::from_millis(10));
        loop {
            if stop.load(Ordering::SeqCst) {
                reset_aborted_wait(csma, no_csma);
                return Ok(TxOutcome::Cancelled);
            }
            let now = began.elapsed();
            // A zero timeout means "wait indefinitely".
            if !timeout.is_zero() && now > timeout {
                reset_aborted_wait(csma, no_csma);
                return Ok(TxOutcome::TimedOut);
            }
            if csma.poll(now, dcd.busy()) == CsmaAction::Transmit {
                break;
            }
            if !sleep_interruptible(poll, stop) {
                reset_aborted_wait(csma, no_csma);
                return Ok(TxOutcome::Cancelled);
            }
        }
    }
    if stop.load(Ordering::SeqCst) {
        reset_aborted_wait(csma, no_csma);
        return Ok(TxOutcome::Cancelled);
    }

    let timing = csma.config();
    let tx_delay = timing.tx_delay;
    let tx_tail = timing.tx_tail;

    if let Err(e) = ptt.key() {
        reset_aborted_wait(csma, no_csma);
        return Err(e).context("keying PTT");
    }
    if !sleep_interruptible(tx_delay, stop) {
        let _ = ptt.unkey();
        reset_aborted_wait(csma, no_csma);
        return Ok(TxOutcome::Cancelled);
    }
    let played = playback.play(samples, stop);
    // Release PTT even when playback failed.
    let tail_ok = matches!(&played, Ok(true)) && sleep_interruptible(tx_tail, stop);
    let unkey = ptt.unkey();
    let played = match played {
        Ok(p) => p,
        Err(e) => {
            reset_aborted_wait(csma, no_csma);
            return Err(e);
        }
    };
    if let Err(e) = unkey {
        reset_aborted_wait(csma, no_csma);
        return Err(e).context("unkeying PTT");
    }
    csma.transmitted();
    if played && tail_ok {
        Ok(TxOutcome::Sent)
    } else {
        Ok(TxOutcome::Cancelled)
    }
}

fn sleep_interruptible(d: Duration, stop: &AtomicBool) -> bool {
    let deadline = Instant::now() + d;
    loop {
        if stop.load(Ordering::SeqCst) {
            return false;
        }
        let now = Instant::now();
        if now >= deadline {
            return true;
        }
        std::thread::sleep((deadline - now).min(Duration::from_millis(10)));
    }
}

// ---------------------------------------------------------------------------
// Process signal handling
// ---------------------------------------------------------------------------

static STOP: AtomicBool = AtomicBool::new(false);

#[cfg(unix)]
extern "C" fn on_signal(_: libc::c_int) {
    STOP.store(true, Ordering::SeqCst);
}

/// Install SIGINT/SIGTERM handlers that raise the shared stop flag.  Recording
/// and transmission loops poll [`stop_requested`], so WAV headers are
/// finalised and PTT is released on Ctrl-C.
pub fn install_signal_handlers() -> Result<()> {
    #[cfg(unix)]
    unsafe {
        let mut action: libc::sigaction = std::mem::zeroed();
        action.sa_sigaction = on_signal as extern "C" fn(libc::c_int) as libc::sighandler_t;
        libc::sigemptyset(&mut action.sa_mask);
        action.sa_flags = 0;
        for sig in [libc::SIGINT, libc::SIGTERM] {
            if libc::sigaction(sig, &action, std::ptr::null_mut()) != 0 {
                return Err(std::io::Error::last_os_error()).context("installing signal handler");
            }
        }
    }
    Ok(())
}

pub fn stop_requested() -> bool {
    STOP.load(Ordering::SeqCst)
}

/// File name for a recording: `<prefix>-<UTC timestamp>.wav`.
pub fn recording_path(dir: &Path, prefix: &str, stamp: &str) -> PathBuf {
    dir.join(format!("{prefix}-{stamp}.wav"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ax25::{build_ui_frame, with_fcs};
    use crate::g3ruh;
    use crate::tx::{AfskParams, TxTiming, build_transmission};

    #[test]
    fn mono_conversion_averages_or_selects() {
        let block = [0.5, -0.5, 0.25, 0.75];
        assert_eq!(to_mono(&block, 1, None), vec![0.5, -0.5, 0.25, 0.75]);
        assert_eq!(to_mono(&block, 2, None), vec![0.0, 0.5]);
        assert_eq!(to_mono(&block, 2, Some(0)), vec![0.5, 0.25]);
        assert_eq!(to_mono(&block, 2, Some(1)), vec![-0.5, 0.75]);
        // Out-of-range channel falls back to averaging rather than panicking.
        assert_eq!(to_mono(&block, 2, Some(7)), vec![0.0, 0.5]);
    }

    #[test]
    fn playback_source_fill_and_remaining() {
        let mut src = PlaybackSource {
            samples: vec![0.1, 0.2, 0.3],
            pos: 0,
        };
        let mut out = [0.0f32; 2];
        assert_eq!(src.fill(&mut out), 1);
        assert_eq!(out, [0.1, 0.2]);
        assert_eq!(src.fill(&mut out), 0);
        // Only the first slot was written; the caller (or the audio device)
        // owns anything past the returned fill point.
        assert_eq!(out[0], 0.3);
    }

    #[test]
    fn dcd_fixed_threshold_and_hang() {
        let state = DcdState::new(DcdConfig {
            threshold_dbfs: Some(-30.0),
            hang: Duration::from_millis(20),
            ..Default::default()
        });
        let t0 = state.start;
        assert!(!state.busy_at(t0));
        let quiet = vec![0.001f32; 480];
        state.observe_at(&quiet, t0 + Duration::from_millis(10));
        assert!(!state.busy_at(t0 + Duration::from_millis(10)));

        let loud = vec![0.5f32; 480];
        state.observe_at(&loud, t0 + Duration::from_millis(100));
        assert!(state.busy_at(t0 + Duration::from_millis(110)));
        assert!(!state.busy_at(t0 + Duration::from_millis(121)));
    }

    #[test]
    fn dcd_adaptive_floor_learns_quiet_channel() {
        let state = DcdState::new(DcdConfig {
            threshold_dbfs: None,
            above_floor_db: 6.0,
            hang: Duration::from_millis(10),
        });
        let t0 = state.start;
        let quiet = vec![0.001f32; 480]; // -60 dBFS
        for i in 0..40 {
            state.observe_at(&quiet, t0 + Duration::from_millis(i * 10));
        }
        assert!(!state.busy_at(t0 + Duration::from_millis(400)));
        let loud = vec![0.2f32; 480]; // -14 dBFS
        state.observe_at(&loud, t0 + Duration::from_millis(410));
        assert!(state.busy_at(t0 + Duration::from_millis(415)));
    }

    #[test]
    fn dcd_adaptive_seeds_from_first_block_instead_of_latching() {
        let state = DcdState::new(DcdConfig {
            threshold_dbfs: None,
            above_floor_db: 6.0,
            hang: Duration::from_millis(10),
        });
        let t0 = state.start;
        let loud = vec![0.2f32; 480];
        // A noisy receiver at startup must not read as "busy forever".
        state.observe_at(&loud, t0 + Duration::from_millis(10));
        assert!(!state.busy_at(t0 + Duration::from_millis(10)));
        state.observe_at(&loud, t0 + Duration::from_millis(30));
        assert!(!state.busy_at(t0 + Duration::from_millis(30)));
        // 20 dB above the seeded floor is a carrier.
        let louder = vec![2.0f32; 480];
        state.observe_at(&louder, t0 + Duration::from_millis(50));
        assert!(state.busy_at(t0 + Duration::from_millis(50)));
    }

    #[test]
    fn utc_stamp_is_well_formed() {
        let s = utc_stamp();
        assert_eq!(s.len(), 15, "{s}");
        assert_eq!(s.as_bytes()[8], b'-');
        assert!(s[..8].bytes().all(|b| b.is_ascii_digit()));
    }

    #[test]
    fn civil_from_days_matches_known_dates() {
        assert_eq!(civil_from_days(0), (1970, 1, 1));
        assert_eq!(civil_from_days(20_000), (2024, 10, 4));
    }

    #[test]
    fn wav_recorder_roundtrip() {
        let path = std::env::temp_dir().join(format!(
            "wavecore-rec-{}-{}.wav",
            std::process::id(),
            utc_stamp()
        ));
        let mut rec = WavRecorder::create(path.clone(), 48_000, 2).unwrap();
        rec.push(&[0.0, 0.5, -0.5, 1.0]).unwrap();
        assert_eq!(rec.frames, 2);
        assert!((rec.seconds() - 2.0 / 48_000.0).abs() < 1e-9);
        rec.finish().unwrap();
        let mut reader = hound::WavReader::open(&path).unwrap();
        let spec = reader.spec();
        assert_eq!(spec.channels, 2);
        assert_eq!(spec.sample_rate, 48_000);
        let samples: Vec<i16> = reader.samples::<i16>().map(|s| s.unwrap()).collect();
        assert_eq!(samples.len(), 4);
        assert!((samples[1] as f32 / i16::MAX as f32 - 0.5).abs() < 1e-3);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn live_hypotheses_selects_the_expected_bank() {
        let hs = live_hypotheses(48_000.0, false);
        assert!(hs.len() >= 9, "{} hypotheses", hs.len());
        assert!(hs.iter().any(|h| h.name == "disc0_c400"));
        assert!(hs.iter().any(|h| h.name == "shelf_deep_c800"));
        assert!(!hs.iter().any(|h| h.name == "aplus_rrc"));
        let with_aplus = live_hypotheses(48_000.0, true);
        assert!(with_aplus.iter().any(|h| h.name == "aplus_rrc"));
    }

    #[test]
    fn streaming_decoder_recovers_generated_frame() {
        let frame = build_ui_frame(
            ("N0CALL", 1),
            ("APRS", 0),
            &[("WIDE1", 1, false), ("WIDE2", 1, false)],
            b">live audio test",
        );
        let params = AfskParams {
            sample_rate: 48_000.0,
            amplitude: 0.6,
            ..Default::default()
        };
        let timing = TxTiming {
            tx_delay: Duration::from_millis(50),
            tx_tail: Duration::from_millis(20),
        };
        let audio = build_transmission(&frame, &params, &timing);
        let mut dec = LiveDecoder::new(48_000.0, 0, false);
        let mut frames = Vec::new();
        // Deliberately irregular block sizes: the streaming demods carry
        // state across calls, including partial bit periods.
        for chunk in audio.chunks(333) {
            frames.extend(dec.process(chunk));
        }
        assert!(
            frames.iter().any(|f| {
                f.ax25.src.display() == "N0CALL-1"
                    && f.ax25.dest.display() == "APRS"
                    && f.ax25.info == b">live audio test"
            }),
            "decoded {} frames: {:?}",
            frames.len(),
            frames
                .iter()
                .map(|f| f.ax25.to_monitor_string())
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn live_decoder_decodes_hf300() {
        let raw = build_ui_frame(
            ("N0CALL", 1),
            ("APRS", 0),
            &[("WIDE2", 1, false)],
            b">hf 300 baud test",
        );
        let params = AfskParams {
            sample_rate: 48_000.0,
            baud: 300.0,
            mark_hz: 1600.0,
            space_hz: 1800.0,
            amplitude: 0.6,
            ..Default::default()
        };
        let timing = TxTiming {
            tx_delay: Duration::from_millis(100),
            tx_tail: Duration::from_millis(50),
        };
        let mut audio = vec![0.0f32; 2400];
        audio.extend(build_transmission(&raw, &params, &timing));
        audio.extend(std::iter::repeat(0.0).take(2400));
        let mut dec = LiveDecoder::with_baud(48_000.0, 0, false, 300.0);
        assert!(dec.hypotheses().all(|n| n.starts_with("hf300_")));
        let mut frames = Vec::new();
        for chunk in audio.chunks(333) {
            frames.extend(dec.process(chunk));
        }
        frames.extend(dec.flush());
        assert!(
            frames
                .iter()
                .any(|f| f.ax25.info == b">hf 300 baud test" && f.hypothesis.starts_with("hf300_")),
            "decoded {} frames: {:?}",
            frames.len(),
            frames
                .iter()
                .map(|f| (f.hypothesis.clone(), f.ax25.to_monitor_string()))
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn live_decoder_decodes_g3ruh() {
        let raw = build_ui_frame(("N0CALL", 0), ("APRS", 0), &[], b">live g3ruh");
        let audio = g3ruh::modulate(&with_fcs(&raw), 48_000.0, 1.0);
        let mut dec = LiveDecoder::with_baud(48_000.0, 0, false, 9600.0);
        assert_eq!(dec.hypotheses().count(), 1);
        let mut frames = Vec::new();
        for chunk in audio.chunks(333) {
            frames.extend(dec.process(chunk));
        }
        frames.extend(dec.flush());
        assert!(
            frames
                .iter()
                .any(|f| f.data == raw && f.hypothesis == "g3ruh"),
            "decoded {} frames",
            frames.len()
        );
    }

    fn candidate(
        info: &[u8],
        corrected: bool,
        flips: usize,
        hypothesis: &str,
        start_sample: u64,
    ) -> LiveCandidate {
        let data = build_ui_frame(("MB7UTX", 0), ("APRS", 0), &[], info);
        let ax25 = Ax25Frame::parse(&data).expect("frame parses");
        LiveCandidate {
            time_s: start_sample as f64 / 48_000.0,
            start_sample,
            hypothesis: hypothesis.to_owned(),
            ax25,
            data,
            corrected,
            flips,
            flip_energy: if corrected { 0.5 } else { 0.0 },
            mean_confidence: if corrected { 13.0 } else { 0.005 },
            min_confidence: 0.1,
        }
    }

    #[test]
    fn arbitration_prefers_clean_decode_over_repaired_variant() {
        let clean = candidate(b"!5200.00N/00100.00E>ok", false, 0, "disc4_c900", 1_000);
        let repaired = candidate(
            b"!5200.00N/00100,00E>ok",
            true,
            4,
            "rrc_shelf_dec2_c800",
            1_010,
        );
        let winner = select_burst_frame(vec![repaired, clean.clone()]).expect("winner");
        assert!(!winner.corrected);
        assert_eq!(winner.data, clean.data);
        assert_eq!(winner.hypothesis, "disc4_c900");
    }

    #[test]
    fn arbitration_prefers_fewest_flips_among_repairs() {
        let two = candidate(b"Miles East", true, 2, "disc3_c750", 2_000);
        let four = candidate(b"Miles,East", true, 4, "rrc_shelf_dec2_c800", 2_010);
        let winner = select_burst_frame(vec![four, two.clone()]).expect("winner");
        assert_eq!(winner.flips, 2);
        assert_eq!(winner.data, two.data);
    }

    #[test]
    fn arbitration_collapses_repairs_of_one_burst_but_not_neighbours() {
        let clusters = cluster_bursts(
            vec![
                candidate(b"first", false, 0, "disc4_c900", 1_000),
                candidate(b"first variant", true, 4, "rrc_shelf_dec2_c800", 1_005),
                candidate(b"second", false, 0, "disc4_c900", 20_000),
            ],
            4_800,
        );
        assert_eq!(clusters.len(), 2);
        assert_eq!(clusters[0].len(), 2);
        assert_eq!(clusters[1].len(), 1);
    }

    #[test]
    fn g3ruh_back_to_back_frames_are_not_merged_as_one_burst() {
        use crate::hdlc::DecodedFrame as HdlcFrame;
        let clean_frame = |info: &[u8], start: u64| {
            let raw = build_ui_frame(("N0CALL", 0), ("APRS", 0), &[], info);
            let full = with_fcs(&raw);
            HdlcFrame {
                bytes: full,
                data: raw,
                crc_ok: true,
                bits: Vec::new(),
                start_sample: start,
                end_sample: start + 100,
            }
        };
        let mut dec = LiveDecoder::with_baud(48_000.0, 0, false, 9600.0);
        assert!(dec.burst_tolerance < 100, "{}", dec.burst_tolerance);
        let f1 = clean_frame(b">first", 1_000);
        let f2 = clean_frame(b">second", 1_800);
        let out = dec.finish(vec![
            (1_000.0 / 48_000.0, f1, "g3ruh".into()),
            (1_800.0 / 48_000.0, f2, "g3ruh".into()),
        ]);
        assert_eq!(out.len(), 2, "distinct 9600 frames were merged");
    }

    #[test]
    fn identical_back_to_back_frames_are_not_dropped_as_duplicates() {
        use crate::hdlc::DecodedFrame as HdlcFrame;
        let raw = build_ui_frame(("N0CALL", 0), ("APRS", 0), &[], b">repeat");
        let make = |start: u64| {
            let full = with_fcs(&raw);
            HdlcFrame {
                bytes: full,
                data: raw.clone(),
                crc_ok: true,
                bits: Vec::new(),
                start_sample: start,
                end_sample: start + 100,
            }
        };
        let mut dec = LiveDecoder::with_baud(48_000.0, 0, false, 1200.0);
        let out = dec.finish(vec![
            (1_000.0 / 48_000.0, make(1_000), "disc".into()),
            (2_000.0 / 48_000.0, make(2_000), "disc".into()),
        ]);
        assert_eq!(out.len(), 2, "identical repeated frames were merged");
    }

    #[test]
    fn live_decoder_uses_the_aplus_branch_when_enabled() {
        let raw = build_ui_frame(
            ("N0CALL", 1),
            ("APRS", 0),
            &[("WIDE2", 1, false)],
            b">aplus live test",
        );
        let params = AfskParams {
            sample_rate: 48_000.0,
            amplitude: 0.6,
            ..Default::default()
        };
        let timing = TxTiming {
            tx_delay: Duration::from_millis(50),
            tx_tail: Duration::from_millis(20),
        };
        let audio = build_transmission(&raw, &params, &timing);
        let mut dec = LiveDecoder::new(48_000.0, 0, true);
        assert!(dec.hypotheses().any(|name| name == "aplus_rrc"));
        // Drive the A+ streaming branch directly: burst arbitration deliberately
        // collapses its clean duplicate of the other branches into one row.
        let (_, demod) = dec
            .demods
            .iter_mut()
            .find(|(name, _)| name == "aplus_rrc")
            .expect("A+ branch registered");
        let mut hits = Vec::new();
        for chunk in audio.chunks(1_200) {
            hits.extend(demod.process(chunk, 48_000.0, &[]));
        }
        assert!(
            hits.iter()
                .any(|(frame, _)| frame.crc_ok && frame.data == raw),
            "A+ streaming branch decoded {} frames, none matching",
            hits.len()
        );
    }

    #[test]
    fn branches_with_filter_delay_are_merged_as_one_frame() {
        // disc4_c900 and shelf_deep_c800 see the same frame ~550 samples
        // apart at 48 kHz/1200 baud because their filters have different
        // group delays.  That must collapse to one LiveFrame; otherwise the
        // duplicate UA resets a connected-mode link.
        use crate::hdlc::DecodedFrame as HdlcFrame;
        let raw = build_ui_frame(("N0CALL", 1), ("APRS", 0), &[], b">branch delay");
        let full = with_fcs(&raw);
        let make = |start: u64| HdlcFrame {
            bytes: full.clone(),
            data: raw.clone(),
            crc_ok: true,
            bits: Vec::new(),
            start_sample: start,
            end_sample: start + 9_600,
        };
        let mut dec = LiveDecoder::new(48_000.0, 0, false);
        assert!(
            dec.burst_tolerance >= 550,
            "tolerance {}",
            dec.burst_tolerance
        );
        let out = dec.finish(vec![
            (2_932.0 / 48_000.0, make(2_932), "disc4_c900".into()),
            (3_484.0 / 48_000.0, make(3_484), "shelf_deep_c800".into()),
        ]);
        assert_eq!(out.len(), 1, "duplicate branch decodes were not merged");
        // The 9600-baud/G3RUH tolerance stays symbol-scaled.
        assert!(burst_tolerance_for(48_000.0, 9_600.0) < 100);
    }

    #[test]
    fn live_repair_rejects_payload_changing_four_bit_candidates() {
        use crate::hdlc::{DecodedFrame, SoftBit};
        // A valid frame B with one information character changed from the
        // true text; corrupt B with one adjacent info bit-pair error and one
        // adjacent FCS bit-pair error so a four-flip search can "repair" it.
        let raw_a = build_ui_frame(("N0CALL", 1), ("APRS", 0), &[], b"!4903.50N/07201.75W-Test");
        let mut raw_b = raw_a.clone();
        let info_start = raw_b.len() - b"!4903.50N/07201.75W-Test".len();
        // 'T' (0x54) -> 'R' (0x52): flips adjacent bits 1 and 2.
        raw_b[info_start + b"!4903.50N/07201.75W-".len()] ^= 0x06;
        let full_b = with_fcs(&raw_b);
        let mut full_c = full_b.clone();
        let info_byte = info_start + b"!4903.50N/07201.75W-".len();
        let bit0 = info_byte * 8 + 1;
        full_c[info_byte] ^= 0x06;
        let nbits = full_c.len() * 8;
        // Flip the last two FCS bits (adjacent pair).
        full_c[(nbits - 2) / 8] ^= 1 << ((nbits - 2) % 8);
        full_c[(nbits - 1) / 8] ^= 1 << ((nbits - 1) % 8);
        let bytes = full_c.clone();
        let n = bytes.len();
        let mut bits = Vec::new();
        for (i, &byte) in bytes.iter().enumerate() {
            for k in 0..8 {
                let pos = i * 8 + k;
                bits.push(SoftBit {
                    value: (byte >> k) & 1 != 0,
                    confidence: if pos == bit0 || pos == bit0 + 1 || pos >= nbits - 2 {
                        0.01
                    } else {
                        1.0
                    },
                    sample_index: pos as u64,
                });
            }
        }
        let corrupted = DecodedFrame {
            bytes,
            data: full_c[..n - 2].to_vec(),
            crc_ok: false,
            bits,
            start_sample: 1_000,
            end_sample: 2_000,
        };
        // Sanity: the corrector alone does find the payload-changing repair.
        let repaired = syndrome_correct_ax25(&corrupted, 4);
        assert!(
            repaired.is_some(),
            "fixture should be repairable by the raw syndrome search"
        );
        let mut decoder = LiveDecoder::new(48_000.0, 4, false);
        let out = decoder.finish(vec![(0.0, corrupted, "test".into())]);
        assert!(
            out.is_empty(),
            "live decoder accepted a payload-changing multi-bit repair: {:?}",
            out.iter()
                .map(|f| String::from_utf8_lossy(&f.data))
                .collect::<Vec<_>>()
        );
    }
}
