#!/usr/bin/env python3
"""Off-air regression check for the multimode decoders.

Downloads a pinned, small set of cu8 IQ fixtures from dsd-neo, converts them
to discriminator audio, and runs the `multimode` binary over them.  The
fixtures are *not* redistributed with this project; they are fetched at run
time into `target/offair/`.  dsd-neo is GPL-3.0-or-later; see its repository
for licence and provenance details.

DMR, dPMR, M17, NXDN, P25 Phase 1, P25 Phase 2 and System Fusion all have
fixtures that this decoder locks on.  NXDN is covered at both rates: the 9600 bit/s
(4800 symbols/s) control channel and the 4800 bit/s (2400 symbols/s)
voice channel.  Both frame bodies are PN95-scrambled on air, so they also
exercise the descrambler and the two symbol-rate slicers.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import struct
import subprocess
import sys
import urllib.request
import wave
from pathlib import Path

DSD_NEO_COMMIT = "5b26e70cc10118971b7bd59e0a1f711a6d21f8c0"
BASE_URL = "https://raw.githubusercontent.com/arancormonk/dsd-neo/" + DSD_NEO_COMMIT

# name: (sha256, expected decoder notes)
FIXTURES = {
    "dmr_voice.iq": (
        "87c8caa3e10ee69217faa3c3c1da8b9ad75be411db56da650241b09c6b58a39a",
        "DMR Tier II voice bursts",
    ),
    "m17_lsf_offair.iq": (
        "d905e3f4842157ecc0f257e880950a276b0fafc0b6db10e45ccc67d102c41bfc",
        "M17 LSF + voice stream",
    ),
    "ysf.iq": (
        "a30210f5327e7a8ecf1ac5accd9cff02a1476089ecfd8cf6b3f5133b5048beba",
        "System Fusion communications frames",
    ),
    "p25p1_c4fm_vc.iq": (
        "da78dfe929e6853648e1a2b44804334c22c4e37ce21fb93a89a5ccb2873880fb",
        "P25 Phase 1 HDU/LDU1/LDU2 frames",
    ),
    "nxdn96.iq": (
        "643af5c8ca02de881d93882b75a629bc97569ec3950d4c33fdae32208e486c80",
        "NXDN 9600 bit/s control channel (PN95-scrambled)",
    ),
    "nxdn48.iq": (
        "a60443fd210a6f4414e31b04ee145c0a01bc21ca13d4b1f792913138e76530c0",
        "NXDN 4800 bit/s voice channel (2400 symbols/s, PN95-scrambled)",
    ),
    "dpmr.iq": (
        "0219a4c4e464837bd4dba7cf9b84405a1f4e8ac8c770bdd74c5e252f34a78dc9",
        "dPMR Communications_Start headers (inverted polarity)",
    ),
    "p25p2_cc.iq": (
        "5bac3a99616cc22095ce79c5144038da884a1f7a374237ed4763ac1e7fd1e6a2",
        "P25 Phase 2 control channel (6000 symbols/s TDMA)",
    ),
    "p25p2_cc_noisy.iq": (
        "60963b6a1d3b793614c2515e1a5ffdf3613c5b1b153d9b851680a2efcf77403d",
        "P25 Phase 2 control channel, noisy (soft S-ISCH sync)",
    ),
}

# cu8 IQ samples this close to the centre carry no usable phase; treating
# them as silence keeps atan2 quantisation noise out of the level fitting.
MIN_IQ_MAGNITUDE = 2.0


def fetch(name: str, dest: Path, sha256: str | None) -> Path:
    path = dest / name
    if not path.exists():
        url = f"{BASE_URL}/tests/fixtures/iq/{name}"
        print(f"fetching {url}")
        with urllib.request.urlopen(url, timeout=60) as response:
            data = response.read()
        path.write_bytes(data)
    if sha256 is not None:
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != sha256:
            raise SystemExit(f"{name}: sha256 {actual} != pinned {sha256}")
    return path


def iq_to_wav(iq_path: Path, wav_path: Path) -> int:
    """Convert cu8 IQ to a 48 kHz discriminator WAV; return sample count."""
    raw = iq_path.read_bytes()
    discriminator: list[float] = []
    prev_i = prev_q = 0.0
    first = True
    peak = 0.0
    for index in range(0, len(raw) - 1, 2):
        in_phase = raw[index] - 127.5
        quadrature = raw[index + 1] - 127.5
        if not first:
            # Near-zero IQ magnitude is silence (or quantisation noise); its
            # atan2 is meaningless and would otherwise dominate the level
            # fit and the WAV peak used for scaling.
            silent = (
                in_phase * in_phase + quadrature * quadrature
                < MIN_IQ_MAGNITUDE * MIN_IQ_MAGNITUDE
                or prev_i * prev_i + prev_q * prev_q
                < MIN_IQ_MAGNITUDE * MIN_IQ_MAGNITUDE
            )
            if silent:
                value = 0.0
            else:
                dot = in_phase * prev_i + quadrature * prev_q
                cross = quadrature * prev_i - in_phase * prev_q
                value = math.atan2(cross, dot)
            discriminator.append(value)
            peak = max(peak, abs(value))
        prev_i, prev_q = in_phase, quadrature
        first = False
    if not discriminator:
        raise SystemExit(f"{iq_path}: no samples")
    scale = 30000.0 / peak if peak > 1e-9 else 30000.0
    with wave.open(str(wav_path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(48000)
        out.writeframes(
            b"".join(
                struct.pack("<h", int(max(-32767.0, min(32767.0, value * scale))))
                for value in discriminator
            )
        )
    return len(discriminator)


def decode(binary: list[str], mode: str, wav: Path) -> list[dict]:
    result = subprocess.run(
        binary + ["--mode", "dv", "--dv-mode", mode, "--format", "json", str(wav)],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise SystemExit(f"multimode failed for {mode}:\n{result.stderr}")
    events = []
    for line in result.stdout.splitlines():
        line = line.strip()
        if line.startswith("{"):
            events.append(json.loads(line))
    return events


def check_voice(
    binary: list[str], mode: str, wav: Path, out_wav: Path, env: dict | None
) -> str | None:
    result = subprocess.run(
        binary
        + ["--mode", "dv", "--dv-mode", mode, "--quiet", "--voice-out", str(out_wav), str(wav)],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    if result.returncode != 0:
        return f"{mode} voice-out failed: {result.stderr.strip()}"
    if not out_wav.exists():
        return f"{mode} voice-out produced no WAV"
    with wave.open(str(out_wav), "rb") as wav_file:
        frames = wav_file.getnframes()
        rate = wav_file.getframerate()
    out_wav.unlink()
    if rate != 8000 or frames == 0:
        return f"{mode} voice-out WAV: {rate} Hz, {frames} frames"
    print(f"voice: {mode} -> {frames} samples at {rate} Hz")
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=Path("target/offair"))
    parser.add_argument(
        "--multimode",
        default="target/debug/multimode",
        help="path to the multimode binary (default: target/debug/multimode)",
    )
    parser.add_argument(
        "--voice",
        action="store_true",
        help="also synthesize voice (needs mbelib and libcodec2) and check the WAV",
    )
    parser.add_argument(
        "--codec2",
        default=None,
        help="path to libcodec2; sets WAVECORE_CODEC2 for the child process",
    )
    args = parser.parse_args()

    if not Path(args.multimode).exists():
        raise SystemExit(
            f"{args.multimode} not found; run `cargo build --bin multimode` first"
        )
    binary = [args.multimode]
    args.dir.mkdir(parents=True, exist_ok=True)

    failures: list[str] = []
    wavs: dict[str, Path] = {}
    for name, (sha, _description) in FIXTURES.items():
        wav = args.dir / (Path(name).stem + ".wav")
        iq_to_wav(fetch(name, args.dir, sha), wav)
        wavs[Path(name).stem] = wav

    dmr = decode(binary, "dmr", wavs["dmr_voice"])
    dmr_voice = [event for event in dmr if "voice" in event.get("frame_type", "")]
    slots = {
        event.get("metadata", {}).get("slot")
        for event in dmr
        if event.get("metadata", {}).get("slot") is not None
    }
    print(f"DMR: {len(dmr)} frames, {len(dmr_voice)} voice, slots {sorted(slots)}")
    if len(dmr) < 20:
        failures.append(f"DMR: only {len(dmr)} frames (expected >= 20)")
    if not dmr_voice:
        failures.append("DMR: no voice bursts decoded")
    if slots != {1, 2}:
        failures.append(f"DMR: expected both TDMA slots, saw {sorted(slots)}")

    m17 = decode(binary, "m17", wavs["m17_lsf_offair"])
    lsfs = [event for event in m17 if event.get("frame_type", "").startswith("LSF")]
    streams = [
        event for event in m17 if event.get("frame_type", "").startswith("stream voice")
    ]
    calls = {
        (event.get("metadata", {}).get("source"), event.get("metadata", {}).get("destination"))
        for event in lsfs
    }
    print(f"M17: {len(m17)} frames, {len(lsfs)} LSF, {len(streams)} voice stream")
    if not lsfs:
        failures.append("M17: no LSF decoded")
    if ("LLAC0N", "@ALL") not in calls:
        failures.append(f"M17: expected LLAC0N>@ALL, saw {sorted(calls)}")
    if not streams:
        failures.append("M17: no voice stream frames decoded")

    fusion = decode(binary, "fusion", wavs["ysf"])
    communications = [
        event
        for event in fusion
        if event.get("frame_type", "").startswith("communications")
    ]
    print(f"Fusion: {len(fusion)} frames, {len(communications)} communications")
    if len(fusion) < 5:
        failures.append(f"Fusion: only {len(fusion)} frames (expected >= 5)")
    if not communications:
        failures.append("Fusion: no communications frames decoded")

    p25 = decode(binary, "p25", wavs["p25p1_c4fm_vc"])
    headers = [e for e in p25 if e.get("frame_type", "").startswith("header")]
    ldu1 = [e for e in p25 if e.get("frame_type", "").startswith("LDU1")]
    ldu2 = [e for e in p25 if e.get("frame_type", "").startswith("LDU2")]
    nacs = {
        e.get("metadata", {}).get("nac") for e in p25 if e.get("metadata", {}).get("nac")
    }
    print(
        f"P25: {len(p25)} frames, {len(headers)} HDU, "
        f"{len(ldu1)} LDU1, {len(ldu2)} LDU2, NACs {sorted(nacs)}"
    )
    if not headers:
        failures.append("P25: no HDU decoded")
    if not ldu1:
        failures.append("P25: no LDU1 decoded")
    if not ldu2:
        failures.append("P25: no LDU2 decoded")
    if 0x293 not in nacs:
        failures.append(f"P25: expected NAC 0x293, saw {sorted(nacs)}")
    for frame in ldu1:
        metadata = frame.get("metadata", {})
        if metadata.get("source_id") != 1 or metadata.get("talkgroup") != 1:
            failures.append(
                "P25: expected source/talkgroup 1, got "
                f"{metadata.get('source_id')}/{metadata.get('talkgroup')}"
            )
            break

    nxdn = decode(binary, "nxdn", wavs["nxdn96"])
    vcalls = [e for e in nxdn if e.get("frame_type", "").startswith("VCALL")]
    sacch = [e for e in nxdn if "RAN=" in e.get("frame_type", "")]
    rans = {
        e.get("metadata", {}).get("ran")
        for e in sacch
        if e.get("metadata", {}).get("ran") is not None
    }
    print(f"NXDN: {len(nxdn)} frames, {len(vcalls)} VCALL, {len(sacch)} SACCH, RANs {sorted(rans)}")
    if not vcalls:
        failures.append("NXDN: no VCALL decoded")
    elif vcalls[0].get("metadata", {}).get("source_id") != 2:
        failures.append(
            f"NXDN: expected VCALL source 2, got {vcalls[0].get('metadata')}"
        )
    if not sacch:
        failures.append("NXDN: no SACCH decoded")
    if rans != {0}:
        failures.append(f"NXDN: expected RAN 0, saw {sorted(rans)}")

    nxdn48 = decode(binary, "nxdn", wavs["nxdn48"])
    times48 = sorted(e["time_s"] for e in nxdn48)
    rans48 = {
        e.get("metadata", {}).get("ran")
        for e in nxdn48
        if e.get("metadata", {}).get("ran") is not None
    }
    print(
        f"NXDN 4800: {len(nxdn48)} frames, first {times48[0] if times48 else None}s, "
        f"RANs {sorted(rans48)}"
    )
    if len(nxdn48) < 10:
        failures.append(f"NXDN 4800: only {len(nxdn48)} frames (expected >= 10)")
    if rans48 != {1}:
        failures.append(f"NXDN 4800: expected RAN 1, saw {sorted(rans48)}")
    # The fixture's signal starts at 0.8 s; frame times count bits, so the
    # first frame must land near 0.97 s, not its doubled 1.94 s.
    if not times48 or not 0.5 <= times48[0] <= 1.5:
        failures.append(f"NXDN 4800: first frame time {times48[0] if times48 else None}")

    dpmr = decode(binary, "dpmr", wavs["dpmr"])
    dpmr_headers = [
        e for e in dpmr if e.get("frame_type", "").startswith("header")
    ]
    called_ids = {
        e.get("metadata", {}).get("destination_id")
        for e in dpmr_headers
        if e.get("metadata", {}).get("destination_id") is not None
    }
    powersave = sum(
        1 for e in dpmr_headers if "powersave" in e.get("frame_type", "")
    )
    print(
        f"dPMR: {len(dpmr)} frames, {len(dpmr_headers)} headers "
        f"({powersave} powersave), called IDs {sorted(called_ids)}"
    )
    # The fixture's key-up is nine Communications_Start headers (eight
    # powersave wake-ups) from and to air interface ID 0x57FFFF.
    if len(dpmr_headers) < 9:
        failures.append(
            f"dPMR: only {len(dpmr_headers)} headers (expected >= 9)"
        )
    if 0x57FFFF not in called_ids:
        failures.append(f"dPMR: expected called ID 0x57FFFF, saw {sorted(called_ids)}")
    if powersave < 8:
        failures.append(f"dPMR: only {powersave} powersave headers (expected >= 8)")

    # dPMR and NXDN's 4800 bit/s variant share the 2400-symbol/s profile, so
    # a 4800-symbol/s DMR decode of this audio is a precision test: no voice
    # burst may be reported from it.
    dmr_on_dpmr = decode(binary, "dmr", wavs["dpmr"])
    print(f"dPMR cross-check: {len(dmr_on_dpmr)} DMR frames on dPMR audio")
    if dmr_on_dpmr:
        failures.append(
            f"dPMR: {len(dmr_on_dpmr)} DMR frames decoded from dPMR audio"
        )
    # NXDN's 4800 bit/s variant is the other 2400-symbol/s mode; repeating
    # symbols must not look like a DMR sync/EMB either.
    dmr_on_nxdn48 = decode(binary, "dmr", wavs["nxdn48"])
    print(f"NXDN 4800 cross-check: {len(dmr_on_nxdn48)} DMR frames")
    if dmr_on_nxdn48:
        failures.append(
            f"NXDN 4800: {len(dmr_on_nxdn48)} DMR frames decoded from NXDN audio"
        )

    p25p2 = decode(binary, "p25p2", wavs["p25p2_cc"])
    windows = [e for e in p25p2 if e.get("frame_type", "").startswith("window")]
    isch = set()
    superframe = []
    for event in windows:
        for channel, location in re.findall(r"ch(\d) loc(\d)", event["frame_type"]):
            isch.add((int(channel), int(location)))
        for offset in re.findall(r"sf=(\d+)", event["frame_type"]):
            superframe.append(int(offset))
    duids = {
        name
        for event in windows
        for name in ("SACCH", "DATCH", "FACCH", "LCCH", "4V voice", "2V voice")
        if name in event["frame_type"]
    }
    seeds = {
        seed
        for event in windows
        for seed in re.findall(r"seed=(\d+:\d+:\d+)", event["frame_type"])
    }
    print(
        f"P25 Phase 2: {len(windows)} windows, "
        f"ISCH {sorted(isch)}, DUIDs {sorted(duids)}, seeds {sorted(seeds)}"
    )
    if not seeds:
        failures.append("P25 Phase 2: no scrambler seed recovered from the ACCH parity")
    if len(seeds) > 1:
        failures.append(f"P25 Phase 2: conflicting recovered seeds: {sorted(seeds)}")
    if len(windows) < 10:
        failures.append(f"P25 Phase 2: only {len(windows)} windows (expected >= 10)")
    if {0, 1, 2} - {location for _, location in isch}:
        failures.append(f"P25 Phase 2: ISCH locations incomplete: {sorted(isch)}")
    if {0, 1} - {channel for channel, _ in isch}:
        failures.append(f"P25 Phase 2: both ISCH channels not seen: {sorted(isch)}")
    if not duids & {"SACCH", "DATCH"}:
        failures.append(f"P25 Phase 2: no control-channel DUIDs: {sorted(duids)}")
    mac_text = "\n".join(event.get("frame_type", "") for event in windows)
    for label, needle in (
        ("Motorola regroup command", "Motorola Group Regroup Add Command sg=401 wg=[401, 401, 401]"),
        (
            "group grant update",
            "Group Voice Channel Grant Update ch=0x80FE tg=20002 ch_b=0x3018 tg_b=20009",
        ),
        (
            "SNDCP data grant",
            "SNDCP Data Channel Grant Explicit dso=0x00 ch=0x4048 ch_r=0xFFFF target=203825",
        ),
    ):
        if needle not in mac_text:
            failures.append(f"P25 Phase 2: off-air {label} not decoded")
    if not any(
        event.get("metadata", {}).get("talkgroup") == 20002 for event in windows
    ):
        failures.append("P25 Phase 2: grant talkgroup not attached to window metadata")
    if not any(
        event.get("metadata", {}).get("channel") == 0x4048 for event in windows
    ):
        failures.append("P25 Phase 2: grant channel not attached to window metadata")
    # The ISCH channel/location pins each window's superframe position; on
    # this continuous carrier the position advances 2 -> 6 -> 10 -> 2.
    print(f"P25 Phase 2 superframe offsets: {sorted(set(superframe))}")
    if len(superframe) < 10:
        failures.append(
            f"P25 Phase 2: only {len(superframe)} windows report a superframe offset"
        )
    if len(set(superframe)) < 3:
        failures.append(
            f"P25 Phase 2: superframe offsets do not rotate: {sorted(set(superframe))}"
        )
    # The noisy capture's sync is too distorted for a hard symbol match; the
    # soft correlation detector must still find and decode some windows.
    p25p2_noisy = decode(binary, "p25p2", wavs["p25p2_cc_noisy"])
    noisy_windows = [
        e for e in p25p2_noisy if e.get("frame_type", "").startswith("window")
    ]
    print(f"P25 Phase 2 noisy: {len(noisy_windows)} windows")
    if len(noisy_windows) < 2:
        failures.append(
            f"P25 Phase 2 noisy: only {len(noisy_windows)} windows (expected >= 2)"
        )
    # The Phase 1 fixture is a different physical layer; Phase 2 must not
    # fabricate windows from it.
    p25p2_on_p1 = decode(binary, "p25p2", wavs["p25p1_c4fm_vc"])
    if p25p2_on_p1:
        failures.append(
            f"P25 Phase 2: {len(p25p2_on_p1)} windows decoded from Phase 1 audio"
        )

    if args.voice:
        env = dict(os.environ)
        if args.codec2:
            env["WAVECORE_CODEC2"] = args.codec2
        for mode, source in (
            ("dmr", "dmr_voice"),
            ("dpmr", "dpmr"),
            ("m17", "m17_lsf_offair"),
            ("fusion", "ysf"),
            ("p25", "p25p1_c4fm_vc"),
            ("nxdn", "nxdn96"),
            ("nxdn", "nxdn48"),
        ):
            error = check_voice(
                binary, mode, wavs[source], args.dir / f"{mode}-voice.wav", env
            )
            if error is not None:
                failures.append(error)

    if failures:
        print("\nFAILED:")
        for failure in failures:
            print(f"  - {failure}")
        return 1
    print(
        "\nOK: DMR, dPMR, M17, NXDN, P25 Phase 1/2 and System Fusion decoded from real off-air fixtures."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
