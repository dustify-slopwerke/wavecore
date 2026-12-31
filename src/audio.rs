//! Audio file input (WAV and FLAC) and simple channel handling.
//!
//! Samples are converted to `f32` in the range [-1, 1].  The sample rate is
//! preserved; the demodulator is rate-independent.

use std::fs::File;
use std::path::Path;

use anyhow::{Context, Result, bail};

#[derive(Clone, Debug)]
pub struct Audio {
    pub sample_rate: u32,
    pub channels: u16,
    /// Interleaved samples, [-1, 1].
    pub samples: Vec<f32>,
}

impl Audio {
    pub fn frames(&self) -> usize {
        self.samples.len() / self.channels as usize
    }

    pub fn duration_secs(&self) -> f64 {
        self.frames() as f64 / self.sample_rate as f64
    }

    /// Produce a mono signal.  `channel = None` averages all channels (dual
    /// mono is common on test recordings; averaging is harmless when the
    /// channels are identical and helps when they are not).
    pub fn to_mono(&self, channel: Option<usize>) -> Result<Vec<f32>> {
        let ch = self.channels as usize;
        if let Some(c) = channel {
            if c >= ch {
                bail!("channel {c} requested but file has {ch} channels");
            }
            return Ok(self.samples.iter().skip(c).step_by(ch).copied().collect());
        }
        if ch == 1 {
            return Ok(self.samples.clone());
        }
        let mut out = Vec::with_capacity(self.frames());
        for frame in self.samples.chunks_exact(ch) {
            let sum: f32 = frame.iter().sum();
            out.push(sum / ch as f32);
        }
        Ok(out)
    }

    pub fn channel_count(&self) -> usize {
        self.channels as usize
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SampleFormat {
    Wav,
    Flac,
}

/// Guess the container from the file header, falling back to the extension.
pub fn detect_format(path: &Path) -> Result<SampleFormat> {
    let mut f = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mut magic = [0u8; 4];
    use std::io::Read;
    let n = f.read(&mut magic).unwrap_or(0);
    if n == 4 {
        if &magic == b"fLaC" {
            return Ok(SampleFormat::Flac);
        }
        if &magic == b"RIFF" {
            return Ok(SampleFormat::Wav);
        }
    }
    match path.extension().and_then(|e| e.to_str()) {
        Some(e) if e.eq_ignore_ascii_case("flac") => Ok(SampleFormat::Flac),
        Some(e) if e.eq_ignore_ascii_case("wav") => Ok(SampleFormat::Wav),
        _ => bail!("unrecognised audio container for {}", path.display()),
    }
}

pub fn read_audio(path: &Path) -> Result<Audio> {
    match detect_format(path)? {
        SampleFormat::Wav => read_wav(path),
        SampleFormat::Flac => read_flac(path),
    }
}

fn read_wav(path: &Path) -> Result<Audio> {
    let mut reader =
        hound::WavReader::open(path).with_context(|| format!("opening WAV {}", path.display()))?;
    let spec = reader.spec();
    if spec.channels == 0 {
        bail!("WAV has zero channels");
    }
    let samples: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader
            .samples::<f32>()
            .map(|s| s.map(|v| v.clamp(-1.0, 1.0)))
            .collect::<std::result::Result<_, _>>()?,
        hound::SampleFormat::Int => match spec.bits_per_sample {
            8 => reader
                .samples::<i16>()
                .map(|s| s.map(|v| v as f32 / 128.0))
                .collect::<std::result::Result<_, _>>()?,
            9..=16 => reader
                .samples::<i16>()
                .map(|s| s.map(|v| v as f32 / 32768.0))
                .collect::<std::result::Result<_, _>>()?,
            17..=32 => {
                let scale = 1.0f32 / (1u64 << (spec.bits_per_sample - 1)) as f32;
                reader
                    .samples::<i32>()
                    .map(|s| s.map(|v| v as f32 * scale))
                    .collect::<std::result::Result<_, _>>()?
            }
            n => bail!("unsupported WAV bit depth {n}"),
        },
    };
    Ok(Audio {
        sample_rate: spec.sample_rate,
        channels: spec.channels,
        samples,
    })
}

fn read_flac(path: &Path) -> Result<Audio> {
    let mut reader = claxon::FlacReader::open(path)
        .with_context(|| format!("opening FLAC {}", path.display()))?;
    let info = reader.streaminfo();
    if info.channels == 0 {
        bail!("FLAC has zero channels");
    }
    let channels = u16::try_from(info.channels).context("too many FLAC channels")?;
    let scale = 1.0f32 / (1u64 << (info.bits_per_sample - 1)) as f32;
    let mut samples = Vec::with_capacity(
        info.samples
            .unwrap_or(0)
            .saturating_mul(info.channels as u64) as usize,
    );
    for s in reader.samples() {
        let v = s.context("decoding FLAC sample")?;
        samples.push(v as f32 * scale);
    }
    Ok(Audio {
        sample_rate: info.sample_rate,
        channels,
        samples,
    })
}

/// Write a mono WAV, used by tests and the signal generator.
pub fn write_wav_mono(path: &Path, sample_rate: u32, samples: &[f32]) -> Result<()> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(path, spec)?;
    for &s in samples {
        let v = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        writer.write_sample(v)?;
    }
    writer.finalize()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_path(name: &str) -> std::path::PathBuf {
        let mut p = std::env::temp_dir();
        p.push(format!("wavecore-test-{}-{}.wav", std::process::id(), name));
        p
    }

    #[test]
    fn wav_roundtrip_mono() {
        let path = temp_path("mono");
        let samples: Vec<f32> = (0..1000).map(|i| (i as f32 * 0.01).sin() * 0.5).collect();
        write_wav_mono(&path, 44100, &samples).unwrap();
        let a = read_audio(&path).unwrap();
        assert_eq!(a.sample_rate, 44100);
        assert_eq!(a.channels, 1);
        assert_eq!(a.frames(), 1000);
        for (x, y) in a.samples.iter().zip(samples.iter()) {
            assert!((x - y).abs() < 1.0 / 16000.0);
        }
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn reads_8bit_pcm_with_full_scale_normalisation() {
        let path = temp_path("8bit");
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: 8000,
            bits_per_sample: 8,
            sample_format: hound::SampleFormat::Int,
        };
        {
            let mut writer = hound::WavWriter::create(&path, spec).unwrap();
            for v in [-128i16, -64, 0, 64, 127] {
                writer.write_sample(v).unwrap();
            }
            writer.finalize().unwrap();
        }
        let a = read_audio(&path).unwrap();
        std::fs::remove_file(&path).ok();
        assert_eq!(a.sample_rate, 8000);
        let expected = [-1.0f32, -0.5, 0.0, 0.5, 127.0 / 128.0];
        for (got, want) in a.samples.iter().zip(expected) {
            assert!((*got - want).abs() < 1e-6, "got {got}, want {want}");
        }
    }

    #[test]
    fn detects_formats_by_magic() {
        let path = temp_path("magic");
        write_wav_mono(&path, 8000, &[0.0; 10]).unwrap();
        assert_eq!(detect_format(&path).unwrap(), SampleFormat::Wav);
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn mono_conversion() {
        let a = Audio {
            sample_rate: 8000,
            channels: 2,
            samples: vec![0.5, -0.5, 0.25, 0.75],
        };
        assert_eq!(a.to_mono(None).unwrap(), vec![0.0, 0.5]);
        assert_eq!(a.to_mono(Some(0)).unwrap(), vec![0.5, 0.25]);
        assert_eq!(a.to_mono(Some(1)).unwrap(), vec![-0.5, 0.75]);
        assert!(a.to_mono(Some(2)).is_err());
    }
}
