#!/usr/bin/env python3
"""Generate synthetic SSTV IQ recordings for SDR Studio / wavecore tests.

Pipeline:
  1. Draw a colourful test card PNG sized for the chosen SSTV mode.
  2. Encode it to SSTV audio with the wavecore `sstv encode` binary.
  3. Build the analytic (single-sideband, USB) complex baseband signal and
     write staged copies with progressively more additive white Gaussian
     noise, in SDR Studio's `sdrstudio-iq` i16le format (IQ interleaved) with
     JSON sidecars.  Each file is padded with `--pad-s` seconds (default 5) of
     zero IQ before and after the transmission.

The noise level is specified as the complex SNR in a 3 kHz reference
bandwidth (the SSTV channel width), using the same deterministic Gaussian
noise realisation for every stage so the stages are directly comparable.

Requirements: numpy, wavecore `sstv` binary (release or debug build).
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import struct
import subprocess
import sys
import wave
import zlib

import numpy as np

DEFAULT_SNRS = "30,24,20,16,15,14,13,10,8,6,4,2,0"
REF_BANDWIDTH_HZ = 3000.0
DEFAULT_AMPLITUDE = 0.07
DEFAULT_LEAD_MS = 0.0
DEFAULT_TRAIL_MS = 0.0
DEFAULT_PAD_S = 5.0


def find_sstv_binary(explicit: str | None) -> pathlib.Path:
    if explicit:
        path = pathlib.Path(explicit)
        if not path.is_file():
            raise SystemExit(f"sstv binary not found: {path}")
        return path
    here = pathlib.Path(__file__).resolve()
    root = here.parent.parent  # wavecore/
    candidates = [
        root.parent / "wavecore" / "target" / "release" / "sstv",
        root.parent / "wavecore" / "target" / "debug" / "sstv",
        root / "target" / "release" / "sstv",
        root / "target" / "debug" / "sstv",
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise SystemExit(
        "sstv binary not found; run `cargo build --release --bin sstv` in wavecore "
        "or pass --sstv-bin"
    )


def mode_info(sstv_bin: pathlib.Path) -> dict[str, dict]:
    text = subprocess.check_output([str(sstv_bin), "modes", "--json"], text=True)
    return {entry["name"]: entry for entry in json.loads(text)}


# 5x7 bitmap glyphs for the test-card text (rows top to bottom, bits left to right).
GLYPHS: dict[str, list[str]] = {
    "S": [
        "01111",
        "10000",
        "10000",
        "01110",
        "00001",
        "00001",
        "11110",
    ],
    "T": [
        "11111",
        "00100",
        "00100",
        "00100",
        "00100",
        "00100",
        "00100",
    ],
    "V": [
        "10001",
        "10001",
        "10001",
        "10001",
        "10001",
        "01010",
        "00100",
    ],
    " ": [
        "00000",
        "00000",
        "00000",
        "00000",
        "00000",
        "00000",
        "00000",
    ],
    "I": [
        "01110",
        "00100",
        "00100",
        "00100",
        "00100",
        "00100",
        "01110",
    ],
    "Q": [
        "01110",
        "10001",
        "10001",
        "10001",
        "10101",
        "10010",
        "01101",
    ],
}


def make_test_card(width: int, height: int) -> np.ndarray:
    """Return an (height, width, 3) uint8 test card."""
    yy, xx = np.mgrid[0:height, 0:width]
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[:, :] = (18, 22, 30)

    margin = max(2, min(width, height) // 30)
    # Outer white frame.
    frame = (xx < margin) | (xx >= width - margin) | (yy < margin) | (yy >= height - margin)
    img[frame] = (235, 235, 235)

    inner_top = margin
    inner_bottom = height - margin
    inner_left = margin
    inner_right = width - margin
    inner_h = inner_bottom - inner_top
    inner_w = inner_right - inner_left

    # Top band: 8 colour bars.
    bar_bottom = inner_top + int(inner_h * 0.34)
    colours = [
        (240, 240, 240),
        (240, 230, 40),
        (40, 225, 230),
        (40, 210, 70),
        (225, 60, 215),
        (235, 45, 45),
        (45, 70, 230),
        (20, 20, 20),
    ]
    for index, colour in enumerate(colours):
        x0 = inner_left + index * inner_w // len(colours)
        x1 = inner_left + (index + 1) * inner_w // len(colours)
        region = (yy >= inner_top) & (yy < bar_bottom) & (xx >= x0) & (xx < x1)
        img[region] = colour

    # Middle band: 8-step grayscale wedge.
    wedge_top = bar_bottom
    wedge_bottom = inner_top + int(inner_h * 0.56)
    for index in range(8):
        value = round(255 * index / 7)
        x0 = inner_left + index * inner_w // 8
        x1 = inner_left + (index + 1) * inner_w // 8
        region = (yy >= wedge_top) & (yy < wedge_bottom) & (xx >= x0) & (xx < x1)
        img[region] = (value, value, value)

    # Bottom band: colour circle on dark background plus SSTV lettering.
    bottom_top = wedge_bottom
    region = (yy >= bottom_top) & (yy < inner_bottom) & (xx >= inner_left) & (xx < inner_right)
    img[region] = (26, 34, 48)
    cx = width * 0.30
    cy = bottom_top + (inner_bottom - bottom_top) * 0.48
    radius = max(4.0, min(inner_w * 0.18, (inner_bottom - bottom_top) * 0.40))
    d2 = (xx - cx) ** 2 + (yy - cy) ** 2
    circle = (yy >= bottom_top) & (yy < inner_bottom) & (d2 <= radius * radius)
    # Rainbow rings inside the circle.
    angle = np.arctan2(yy - cy, xx - cx)
    band = ((angle + math.pi) / (2.0 * math.pi) * 6.0).astype(int) % 6
    palette = [
        (235, 60, 60),
        (240, 170, 40),
        (235, 225, 50),
        (60, 205, 80),
        (50, 170, 235),
        (170, 80, 230),
    ]
    for index, colour in enumerate(palette):
        img[circle & (band == index)] = colour
    ring = (yy >= bottom_top) & (yy < inner_bottom) & (np.abs(d2 - (radius * 0.42) ** 2) < radius * 0.9)
    img[ring] = (20, 20, 20)

    # Lettering to the right of the circle.
    text = "SSTV"
    scale = max(1, inner_h // 42)
    glyph_w = 5 * scale
    glyph_h = 7 * scale
    gap = scale
    total_w = len(text) * glyph_w + (len(text) - 1) * gap
    start_x = int(width * 0.60)
    start_y = int(bottom_top + ((inner_bottom - bottom_top) - glyph_h) / 2)
    for char_index, ch in enumerate(text):
        glyph = GLYPHS.get(ch, GLYPHS[" "])
        gx = start_x + char_index * (glyph_w + gap)
        for row, bits in enumerate(glyph):
            for col, bit in enumerate(bits):
                if bit != "1":
                    continue
                x0 = gx + col * scale
                y0 = start_y + row * scale
                if 0 <= x0 and x0 + scale <= width and 0 <= y0 and y0 + scale <= height:
                    img[y0 : y0 + scale, x0 : x0 + scale] = (240, 240, 240)
    return img


def write_png(path: pathlib.Path, img: np.ndarray) -> None:
    height, width, channels = img.shape
    assert channels == 3
    raw = bytearray()
    for row in range(height):
        raw.append(0)  # PNG filter: none
        raw.extend(img[row].tobytes())

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(bytes(raw), 9))
        + chunk(b"IEND", b"")
    )
    path.write_bytes(png)


def read_wav(path: pathlib.Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as reader:
        sample_rate = reader.getframerate()
        channels = reader.getnchannels()
        width = reader.getsampwidth()
        frames = reader.getnframes()
        data = reader.readframes(frames)
    if width != 2:
        raise SystemExit(f"expected 16-bit WAV, got {width * 8}-bit")
    samples = np.frombuffer(data, dtype="<i2").astype(np.float64) / 32767.0
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    return samples, sample_rate


def analytic_signal(x: np.ndarray) -> np.ndarray:
    """USB single-sideband (analytic) signal via FFT: positive frequencies kept."""
    n = x.size
    spectrum = np.fft.fft(x)
    h = np.zeros(n, dtype=np.float64)
    if n % 2 == 0:
        h[0] = 1.0
        h[1 : n // 2] = 2.0
        h[n // 2] = 1.0
    else:
        h[0] = 1.0
        h[1 : (n + 1) // 2] = 2.0
    return np.fft.ifft(spectrum * h)


def stage_label(snr: float | None) -> tuple[str, str]:
    if snr is None:
        return "clean", "clean"
    text = f"{snr:g}".replace(".", "p")
    sign = "m" if snr < 0 else ""
    label = f"snr{sign}{text.replace('-', '')}"
    return label, label


def write_iq(
    path: pathlib.Path,
    samples: np.ndarray,
    sample_rate: int,
    center_hz: float,
    sidecar_extra: dict,
) -> dict:
    real = samples.real
    imag = samples.imag
    peak = float(max(np.max(np.abs(real)), np.max(np.abs(imag)), 1e-9))
    applied_gain = 1.0
    if peak > 0.98:
        applied_gain = 0.98 / peak
        real = real * applied_gain
        imag = imag * applied_gain
    interleaved = np.empty(samples.size * 2, dtype="<i2")
    interleaved[0::2] = np.clip(np.rint(real * 32767.0), -32768, 32767).astype(np.int16)
    interleaved[1::2] = np.clip(np.rint(imag * 32767.0), -32768, 32767).astype(np.int16)
    iq = interleaved.tobytes()
    path.write_bytes(iq)
    data_name = path.name
    sidecar = {
        "format": "sdrstudio-iq",
        "sample_format": "i16le",
        "iq_order": "IQ",
        "data_file": data_name,
        "sample_rate_hz": float(sample_rate),
        "center_frequency_hz": float(center_hz),
        "started_utc": "20261227T000000.000Z",
    }
    sidecar.update(sidecar_extra)
    path.with_suffix(".json").write_text(json.dumps(sidecar, indent=2) + "\n")
    return {
        "data_file": data_name,
        "pairs": int(samples.size),
        "duration_s": samples.size / sample_rate,
        "bytes": len(iq),
        "peak_before_gain": peak,
        "applied_gain": applied_gain,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=pathlib.Path, default=None,
                        help="output directory (default: <repo>/captures/sstv_iq)")
    parser.add_argument("--mode", default="Robot 24", help="SSTV mode (default: Robot 24)")
    parser.add_argument("--sample-rate", type=int, default=48_000,
                        help="IQ sample rate in Hz (default: 48000)")
    parser.add_argument("--center-hz", type=float, default=14_230_000.0,
                        help="centre frequency in the sidecar (default: 14.230 MHz 20m SSTV)")
    parser.add_argument("--callsign", default="N0CALL", help="trailing FSK ID callsign")
    parser.add_argument("--amplitude", type=float, default=DEFAULT_AMPLITUDE,
                        help=f"tone amplitude in the WAV/IQ (default: {DEFAULT_AMPLITUDE})")
    parser.add_argument("--lead-ms", type=float, default=DEFAULT_LEAD_MS,
                        help="extra silence inside the transmission, ms (default: 0)")
    parser.add_argument("--trail-ms", type=float, default=DEFAULT_TRAIL_MS,
                        help="extra silence inside the transmission, ms (default: 0)")
    parser.add_argument("--pad-s", type=float, default=DEFAULT_PAD_S,
                        help="zero IQ padding before and after the transmission, seconds (default: 5)")
    parser.add_argument("--snrs", default=DEFAULT_SNRS,
                        help="comma-separated in-band SNR values in dB after 'clean'")
    parser.add_argument("--bandwidth-hz", type=float, default=REF_BANDWIDTH_HZ,
                        help="reference noise bandwidth in Hz (default: 3000)")
    parser.add_argument("--seed", type=int, default=20261227, help="Gaussian noise seed")
    parser.add_argument("--sstv-bin", default=None, help="path to the wavecore sstv binary")
    parser.add_argument("--image", type=pathlib.Path, default=None,
                        help="RGB PNG to encode instead of the built-in test card")
    args = parser.parse_args()

    script_dir = pathlib.Path(__file__).resolve().parent
    repo_root = script_dir.parent.parent
    out_dir = args.out or (repo_root / "captures" / "sstv_iq")
    out_dir.mkdir(parents=True, exist_ok=True)

    sstv_bin = find_sstv_binary(args.sstv_bin)
    modes = mode_info(sstv_bin)
    if args.mode not in modes:
        matches = [name for name in modes if name.lower() == args.mode.lower()]
        if not matches:
            raise SystemExit(f"unknown SSTV mode '{args.mode}' (see `sstv modes`)")
        args.mode = matches[0]
    info = modes[args.mode]
    width, height = int(info["width"]), int(info["height"])
    slug = "".join(ch.lower() if ch.isalnum() else "-" for ch in args.mode).strip("-")
    while "--" in slug:
        slug = slug.replace("--", "-")

    if args.image is not None:
        image_path = args.image.resolve()
    else:
        image_path = out_dir / f"reference-{slug}.png"
        if not image_path.exists():
            write_png(image_path, make_test_card(width, height))

    wav_path = out_dir / f"reference-{slug}.wav"
    subprocess.run(
        [
            str(sstv_bin),
            "encode",
            str(image_path),
            str(wav_path),
            "--mode",
            args.mode,
            "--sample-rate",
            str(args.sample_rate),
            "--callsign",
            args.callsign,
            "--amplitude",
            str(args.amplitude),
            "--lead-silence-ms",
            str(args.lead_ms),
            "--trail-silence-ms",
            str(args.trail_ms),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )

    audio, sample_rate = read_wav(wav_path)
    if sample_rate != args.sample_rate:
        raise SystemExit(f"WAV sample rate {sample_rate} != requested {args.sample_rate}")
    signal = analytic_signal(audio)
    signal_power = float(np.mean(np.abs(signal) ** 2))
    rng = np.random.default_rng(args.seed)
    raw_noise = rng.standard_normal(signal.size) + 1j * rng.standard_normal(signal.size)

    snrs: list[float | None] = [None]
    for item in args.snrs.replace(" ", "").split(","):
        if not item:
            continue
        snrs.append(float(item))

    transmission_pairs = signal.size
    pad_samples = max(0, round(args.pad_s * sample_rate))
    total_pairs = transmission_pairs + 2 * pad_samples
    transmission_start_s = pad_samples / sample_rate
    transmission_end_s = (pad_samples + transmission_pairs) / sample_rate
    manifest_stages = []
    for index, snr in enumerate(snrs):
        if snr is None:
            label, order = stage_label(None)
            y = signal.copy()
            noise_power = 0.0
        else:
            label, order = stage_label(snr)
            snr_linear = 10.0 ** (snr / 10.0)
            # Complex white noise uniform over [-fs/2, fs/2]; in-band noise
            # power = noise_power * bandwidth / sample_rate.
            noise_power = signal_power * sample_rate / (args.bandwidth_hz * snr_linear)
            sigma = math.sqrt(noise_power / 2.0)
            y = signal + sigma * raw_noise
        if pad_samples > 0:
            padded = np.zeros(total_pairs, dtype=np.complex128)
            padded[pad_samples : pad_samples + transmission_pairs] = y
            y = padded
        stem = f"sstv-{slug}-{index:02d}-{order}"
        path = out_dir / f"{stem}.iq"
        sidecar_extra = {
            "description": "Synthetic SSTV audio on a USB subcarrier (analytic IQ)",
            "source": "wavecore sstv encode",
            "sstv_mode": args.mode,
            "sstv_callsign": args.callsign,
            "stage": index,
            "stage_label": label,
            "reference_bandwidth_hz": args.bandwidth_hz,
            "snr_db_3khz": None if snr is None else snr,
            "noise_seed": args.seed,
            "pad_s": args.pad_s,
            "transmission_start_sample": pad_samples,
            "transmission_end_sample": pad_samples + transmission_pairs,
        }
        written = write_iq(path, y, sample_rate, args.center_hz, sidecar_extra)
        manifest_stages.append(
            {
                "stage": index,
                "label": label,
                "snr_db_3khz": snr,
                "data_file": written["data_file"],
                "sidecar_file": path.with_suffix(".json").name,
                "pairs": written["pairs"],
                "duration_s": round(written["duration_s"], 4),
                "bytes": written["bytes"],
                "pad_s": args.pad_s,
                "transmission_start_s": round(transmission_start_s, 6),
                "transmission_end_s": round(transmission_end_s, 6),
                "transmission_duration_s": round(transmission_pairs / sample_rate, 4),
                "noise_power": noise_power,
                "signal_power": signal_power,
                "peak_before_gain": round(written["peak_before_gain"], 4),
                "applied_gain": round(written["applied_gain"], 6),
            }
        )
        print(
            f"{written['data_file']}: {written['duration_s']:.2f} s "
            f"(pad {args.pad_s:g} s each side), {written['bytes'] / 1e6:.2f} MB, "
            f"{'clean' if snr is None else f'SNR {snr:g} dB/3kHz'}"
            + (f" (gain {written['applied_gain']:.3f})" if written["applied_gain"] < 1.0 else "")
        )

    manifest = {
        "generator": "wavecore/scripts/gen_sstv_iq.py",
        "sstv_mode": args.mode,
        "width": width,
        "height": height,
        "callsign": args.callsign,
        "sample_rate_hz": sample_rate,
        "center_frequency_hz": args.center_hz,
        "amplitude": args.amplitude,
        "reference_image": image_path.name,
        "reference_wav": wav_path.name,
        "noise_seed": args.seed,
        "reference_bandwidth_hz": args.bandwidth_hz,
        "noise_model": "complex AWGN, same realisation scaled per stage; SNR in reference bandwidth",
        "signal_power": signal_power,
        "pad_s": args.pad_s,
        "pad_samples_each_side": pad_samples,
        "transmission_start_s": round(transmission_start_s, 6),
        "transmission_end_s": round(transmission_end_s, 6),
        "transmission_duration_s": round(transmission_pairs / sample_rate, 4),
        "stages": manifest_stages,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote manifest: {out_dir / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
