#!/usr/bin/env python3
"""Verify the Track 1 -> Track 2 transfer function of the WA8LMF TNC Test CD.

Background: John Langner (WB2OSZ), "A Closer Look at the WA8LMF TNC Test CD"
(2016, epilogue 2018), reports that Track 2 of the CD is not a real
de-emphasized recording.  It was generated from Track 1 with Adobe Audition's
Graphic EQ, whose bug produced a ~-12 dB/octave roll-off instead of the
nominal -6 dB/octave, plus a sharp notch around 3.1 kHz.  The notch damages
the 2200 Hz tone and its upper sidebands.

This script measures that response directly from the two audio tracks.  The
tracks carry the same traffic with Track 2 offset by about +1.24 s, so a
Welch periodogram ratio of aligned segments estimates the EQ curve.

Requires numpy.  Reads 16-bit PCM WAV (use e.g. ffmpeg to convert the FLAC).

    python3 scripts/check_track2_eq.py target/benchmark/track1/01.wav \
        target/benchmark/track2/02.wav
"""

import argparse
import wave

import numpy as np


def read_wav(path):
    with wave.open(path, "rb") as w:
        if w.getsampwidth() != 2:
            raise SystemExit(f"{path}: expected 16-bit PCM")
        sr = w.getframerate()
        channels = w.getnchannels()
        raw = w.readframes(w.getnframes())
    x = np.frombuffer(raw, dtype="<i2").astype(np.float64)
    if channels > 1:
        x = x.reshape(-1, channels).mean(axis=1)
    return sr, x


def welch(x, sr, nperseg=16384):
    step = nperseg // 2
    if len(x) < nperseg:
        raise SystemExit("segment shorter than one FFT window")
    win = np.hanning(nperseg)
    acc = np.zeros(nperseg // 2 + 1)
    count = 0
    for start in range(0, len(x) - nperseg + 1, step):
        seg = (x[start : start + nperseg] - x[start : start + nperseg].mean()) * win
        spec = np.fft.rfft(seg)
        acc += spec.real**2 + spec.imag**2
        count += 1
    psd = acc / (count * sr * np.sum(win**2))
    freqs = np.fft.rfftfreq(nperseg, 1.0 / sr)
    return freqs, psd


def smooth_log(freqs, values, frac=1 / 12):
    lf = np.log2(np.maximum(freqs, 1e-12))
    out = np.empty_like(values)
    for i in range(len(freqs)):
        band = (lf >= lf[i] - frac / 2) & (lf <= lf[i] + frac / 2)
        out[i] = np.median(values[band])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("track1", help="flat Track 1 WAV")
    ap.add_argument("track2", help="Track 2 WAV (the EQ'd twin)")
    ap.add_argument("--lag", type=float, default=1.24,
                    help="Track 2 lead in seconds (default 1.24)")
    ap.add_argument("--start", type=float, default=300.0)
    ap.add_argument("--duration", type=float, default=120.0)
    args = ap.parse_args()

    sr, x1 = read_wav(args.track1)
    sr2, x2 = read_wav(args.track2)
    if sr != sr2:
        raise SystemExit(f"sample rates differ: {sr} vs {sr2}")

    a = x1[int(args.start * sr) : int((args.start + args.duration) * sr)]
    b = x2[int((args.start + args.lag) * sr)
           : int((args.start + args.duration + args.lag) * sr)]
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]

    f, p1 = welch(a, sr)
    _, p2 = welch(b, sr)
    ratio = smooth_log(f, 10 * np.log10(p2 / p1))
    # Work above the DC/leakage region.
    valid = f >= 100

    fit = (f >= 300) & (f <= 2000) & valid
    slope = np.polyfit(np.log2(f[fit]), ratio[fit], 1)[0]

    notch = (f >= 2800) & (f <= 3400) & valid
    notch_hz = f[notch][np.argmin(ratio[notch])]
    notch_db = ratio[notch].min()

    def at(hz):
        return ratio[np.argmin(np.abs(f - hz))]

    print(f"aligned {args.duration:.0f} s from t={args.start:.0f}s, "
          f"Track 2 lag {args.lag:.2f}s")
    print(f"Track2/Track1 slope 300-2000 Hz: {slope:.1f} dB/octave "
          f"(article: -12, not the nominal -6)")
    print(f"notch minimum: {notch_hz:.0f} Hz at {notch_db:.1f} dB "
          f"relative to Track 1 (article: ~3.1 kHz)")
    print("response at key frequencies:")
    for hz in (300, 600, 1200, 1600, 2000, 2200, 2400, 2800, 3100, 3400):
        print(f"  {hz:5d} Hz: {at(hz):7.1f} dB")
    note = ("Track 2 is a synthetic -12 dB/oct EQ twin with a ~3.1 kHz notch, "
            "not a real -6 dB/oct de-emphasis recording.")
    print(note)


if __name__ == "__main__":
    main()
