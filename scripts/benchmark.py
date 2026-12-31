#!/usr/bin/env python3
"""Reproducible WA8LMF Track 2 benchmark.

Runs the stable `decode` CLI on the 25.8-minute de-emphasized off-air track,
optionally regenerates the Dire Wolf `atest` references, and reports recall
and precision against them.  With ``--check`` it exits non-zero if the numbers
fall below the levels recorded in STATUS.md.

The reference track and Dire Wolf build are expected from the original
project layout, but every path can be overridden:

    python3 scripts/benchmark.py \
        --audio ../tnc_test_2/Audio-Tracks/02_100-Mic-E-Bursts-DE-emphasized.flac \
        --atest ../direwolf/build/src/atest

Typical runtime is about a minute: two decode passes plus two atest passes.
Reference logs and the converted WAV are cached under ``target/benchmark``.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_atest as C  # noqa: E402

REPO = Path(__file__).resolve().parent.parent

# Floors for --check.  Raise them deliberately when the decoder improves.
# Tracks 1 and 2 are the same 25.8-minute off-air traffic recording, flat and
# de-emphasized respectively; Track 3 is the controlled 100-identical-bursts
# test (flat); Track 4 is a 10-minute drive test.
TRACKS = {
    # Track 1 is the flat (non-deemphasized) twin of Track 2: the same
    # 25.8-minute off-air recording, offset by 1.24 s.  Its "40-Mins" filename
    # is wrong.
    1: {
        "file": "01_40-Mins-Traffic -on-144.39.flac",
        "min_clean_matched": 1014,
        "min_repair_matched": 1014,
        "max_unvalidated": 2,
        "twin": 2,
        # F3-only packets recovered by widened-gate repair.  The A+ floors
        # cannot see these, so require the exact packet.
        "required_packets": [
            (("W6OFR", 0), ("SSTXPX", 0), b"`./^lsVv>"),
            (("KF6KED", 0), ("GPSMV", 0),
             b"$GPRMC,014902,A,3347.6444,N,11805.4981,W,000.0,108.2,"
             b"231105,013.4,E*6B\r\n"),
            # Twin-differential packets: the flat track must decode all
            # three.  WA6LAW and N6EDL are still flat-only.
            (("KD6VLP", 2), ("SSUUVR", 0), b"',U\x1d!Tcj/]\"<I}\r"),
            (("WA6LAW", 14), ("SSPVVX", 0), b"'+NO!A%k/]\"44}\r"),
            (("N6EDL", 2), ("S3SUSU", 0),
             b"`-(\x1fl f>/>\"8L}ERNIE IN GMC ENVOY\r"),
        ],
    },
    2: {
        "file": "02_100-Mic-E-Bursts-DE-emphasized.flac",
        "min_clean_matched": 999,
        "min_repair_matched": 1000,
        "max_unvalidated": 4,
        "twin": 1,
        "required_packets": [
            (("W6OFR", 0), ("SSTXPX", 0), b"`./^lsVv>"),
            (("KF6KED", 0), ("GPSMV", 0),
             b"$GPRMC,014902,A,3347.6444,N,11805.4981,W,000.0,108.2,"
             b"231105,013.4,E*6B\r\n"),
            (("KD6VLP", 2), ("SSUUVR", 0), b"',U\x1d!Tcj/]\"<I}\r"),
            (("N6EDL", 2), ("S3SUSU", 0),
             b"`-(\x1fl f>/>\"8L}ERNIE IN GMC ENVOY\r"),
            (("WA6LAW", 14), ("SSPVVX", 0), b"'+NO!A%k/]\"44}\r"),
        ],
    },
    3: {
        "file": "03_100-Mic-E-Bursts-Flat.flac",
        "min_clean_matched": 100,
        "min_repair_matched": 100,
        "max_unvalidated": 0,
    },
    4: {
        "file": "04_25-MIns-Drive-Test.flac",
        "min_clean_matched": 107,
        "min_repair_matched": 107,
        "max_unvalidated": 0,
    },
}


def find_default_audio(track):
    name = TRACKS[track]["file"]
    candidates = [
        REPO.parent / "tnc_test_2/Audio-Tracks" / name,
        REPO.parent / "tnc_test_2/Audio-Tracks" / name.replace(".flac", ".wav"),
    ]
    return next((p for p in candidates if p.exists()), candidates[0])


def find_default_atest():
    candidates = [
        REPO.parent / "direwolf/build/src/atest",
        REPO.parent / "direwolf/build/atest",
        Path(shutil.which("atest") or ""),
    ]
    return next((p for p in candidates if p and Path(p).is_file()), None)


def run(cmd):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True)


def prepare_wav(audio, workdir):
    """Dire Wolf rejects FLAC and WAVs containing LIST chunks, so always
    produce a metadata-free 44.1 kHz mono PCM WAV."""
    wav = workdir / (Path(audio).stem.split("_")[0] + ".wav")
    if wav.exists() and wav.stat().st_mtime >= Path(audio).stat().st_mtime:
        return wav
    if shutil.which("ffmpeg") is None:
        sys.exit("ffmpeg is required to convert the reference audio")
    run(
        [
            "ffmpeg", "-y", "-v", "error", "-i", audio,
            "-map_metadata", "-1", "-fflags", "+bitexact",
            "-c:a", "pcm_s16le", "-ar", "44100", "-ac", "1", wav,
        ]
    )
    return wav


def make_reference_logs(atest, wav, workdir):
    """Run atest and save stdout, skipping logs that already exist."""
    logs = {}
    for name, args in {
        "aplus": ["-B", "1200", "-P", "A+"],
        "aplus_f3": ["-B", "1200", "-P", "A+", "-F", "3"],
    }.items():
        log = workdir / f"dw_{name}.log"
        if not log.exists():
            print("+", atest, *args, wav, ">", log, flush=True)
            with open(log, "w", encoding="latin-1") as out:
                subprocess.run([str(atest), *args, str(wav)], stdout=out, check=True)
        logs[name] = log
    return logs


def events_from_json(path):
    doc = json.load(open(path))
    out = []
    for f in doc["frames"]:
        flag = ("crc" if f["crc_ok"] else "fix") + ("C" if f["corrected"] else "")
        out.append(
            (
                f["time_s"],
                C.call_ssid(f["source"]),
                C.call_ssid(f["destination"]),
                bytes.fromhex(f["info_hex"]),
                flag,
            )
        )
    return out


def reference_events(path):
    return list(C.parse_atest(path))


def report(name, ours, ref):
    matched, extras = C.compare(ours, ref, window=0.4)
    print(
        f"{name:<22} events={len(ours):<5} matched={matched:<5} "
        f"missing={len(ref) - matched:<4} extras={len(extras)}"
    )
    return matched, extras


CAL_TONES = [
    "05_KPC3plus-CAL-tone-Flat.flac",
    "06_KPC3plus-CAL-tone-DE-emphasized.flac",
    "07_KPC3plus-CAL-tone-PRE-emphasized.flac",
]


def check_cal_tones(decode):
    """Calibration tones contain no packets.  With repair enabled, decoding
    them must still produce zero frames: a great end-to-end false-positive
    test using real (not synthetic) audio."""
    audio_dir = Path(find_default_audio(2)).parent
    failures = []
    checked = 0
    for name in CAL_TONES:
        path = audio_dir / name
        if not path.exists():
            print(f"{name}: not found, skipped")
            continue
        checked += 1
        result = subprocess.run(
            [str(decode), str(path), "--fix", "4", "--quiet"],
            capture_output=True, text=True,
        )
        frames = [line for line in result.stdout.splitlines() if line.strip()]
        print(f"{name}: {len(frames)} frames")
        for line in frames[:5]:
            print("  ", line)
        if frames:
            failures.append(name)
    if checked == 0:
        print("no calibration tracks found (reference CD not available)")
        return 0
    if failures:
        print("FALSE POSITIVES:", ", ".join(failures))
        return 1
    print("OK: zero frames on all calibration tones with repair enabled")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--track", type=int, choices=sorted(TRACKS), default=2,
                    help="WA8LMF test track: 2 = off-air traffic, 3 = 100 bursts")
    ap.add_argument("--audio", default=None)
    ap.add_argument("--atest", default=find_default_atest())
    ap.add_argument("--workdir", default=str(REPO / "target/benchmark"))
    ap.add_argument("--decode", default=str(REPO / "target/release/decode"))
    ap.add_argument("--bench", default=str(REPO / "target/release/bench"))
    ap.add_argument("--skip-reference", action="store_true")
    ap.add_argument("--run-bench", action="store_true",
                    help="also run the narrower bench ensemble for comparison")
    ap.add_argument("--check", action="store_true",
                    help="exit non-zero below the recorded recall floors")
    ap.add_argument("--cal-tones", action="store_true",
                    help="require zero decoded frames on the calibration tracks")
    args = ap.parse_args()

    if args.cal_tones:
        return check_cal_tones(Path(args.decode))

    audio = Path(args.audio) if args.audio else find_default_audio(args.track)
    if not audio.exists():
        sys.exit(f"reference audio not found: {audio}")
    workdir = Path(args.workdir) / f"track{args.track}"
    workdir.mkdir(parents=True, exist_ok=True)

    decode = Path(args.decode)
    if not decode.exists():
        sys.exit(f"{decode} not found; run cargo build --release first")

    wav = prepare_wav(audio, workdir)

    clean_json = workdir / "clean.json"
    repair_json = workdir / "repair.json"
    run([decode, audio, "--format", "json", "--quiet", "--output", clean_json])
    run([decode, audio, "--fix", "4", "--format", "json", "--quiet", "--output", repair_json])
    clean = events_from_json(clean_json)
    repair = events_from_json(repair_json)

    if args.skip_reference:
        print(f"clean events={len(clean)}  repair events={len(repair)}")
        return 0

    if args.atest:
        logs = make_reference_logs(Path(args.atest), wav, workdir)
    else:
        logs = {n: workdir / f"dw_{n}.log" for n in ("aplus", "aplus_f3")}
        missing = [str(p) for p in logs.values() if not p.exists()]
        if missing:
            sys.exit("atest not found and cached references missing: " + ", ".join(missing))

    aplus = reference_events(logs["aplus"])
    f3 = reference_events(logs["aplus_f3"])

    clean_matched, _ = report("decode clean", clean, aplus)
    repair_matched, repair_extras = report("decode repair", repair, aplus)
    # "Unvalidated" means a packet absent from the -F 3 reference entirely.
    # Event-level extras also include legitimate duplicate copies whose frame
    # end is more than the 0.4 s matching window away from the reference.
    f3_keys = {C.key(e) for e in f3}
    # Tracks 1 and 2 are the same recording (flat / de-emphasized).  A packet
    # that either representation's -F 3 reference recovers is validated; this
    # matters where Dire Wolf repairs one into a corrupted packet and the
    # other into the true one.
    twin = TRACKS[args.track].get("twin")
    twin_dir = workdir.parent / f"track{twin}" if twin else None
    twin_log = twin_dir / "dw_aplus_f3.log" if twin_dir else None
    if twin_log and twin_log.exists():
        twin_events = reference_events(twin_log)
        f3_keys |= {C.key(e) for e in twin_events}
        print(f"  (also validating against track {twin}'s -F 3: "
              f"{len(twin_events)} events)")
    # A packet decoded identically from both representations of the same
    # recording is real even if neither reference contains it.  This is the
    # twin-track cross-check: the two files differ only in de-emphasis, so a
    # matching (source, destination, information) is very strong evidence.
    twin_decoded = set()
    twin_repair = twin_dir / "repair.json" if twin_dir else None
    decode_mtime = Path(args.decode).stat().st_mtime
    if twin_repair and twin_repair.exists() and \
            twin_repair.stat().st_mtime >= decode_mtime:
        twin_decoded = {C.key(e) for e in events_from_json(twin_repair)}
        print(f"  (also validating against track {twin}'s decoded packets: "
              f"{len(twin_decoded)} keys)")
    elif twin_dir is not None:
        # Refresh the twin so cross-validation is self-contained and never
        # uses output from an older decode binary (which could mask a
        # regression in the twin's own check).
        twin_audio = find_default_audio(twin)
        if twin_audio.exists():
            print(f"  (refreshing track {twin}'s decode for cross-validation)")
            twin_dir.mkdir(parents=True, exist_ok=True)
            run([decode, twin_audio, "--format", "json", "--quiet",
                 "--output", twin_dir / "clean.json"])
            run([decode, twin_audio, "--fix", "4", "--format", "json", "--quiet",
                 "--output", twin_repair])
            twin_decoded = {C.key(e) for e in events_from_json(twin_repair)}
            print(f"  (also validating against track {twin}'s decoded packets: "
                  f"{len(twin_decoded)} keys)")
        else:
            print(f"  (track {twin} audio not found; decoded-packet "
                  f"validation skipped)")
    unvalidated = [
        e for e in repair
        if C.key(e) not in f3_keys and C.key(e) not in twin_decoded
    ]
    _, timed_extras = C.compare(repair, f3, window=0.4)
    print(
        f"{'':<22} extras not in -F 3: {len(timed_extras)} timed, "
        f"{len(unvalidated)} packets"
    )

    if args.run_bench:
        bench_dump = workdir / "bench_repair.tsv"
        run([args.bench, audio, "--fix", "4", "--quiet", "--dump", bench_dump])
        bench_events = list(C.parse_ours(bench_dump))
        bench_matched, bench_extras = report("bench repair", bench_events, aplus)
        bench_unvalidated = [e for e in bench_events if C.key(e) not in f3_keys]
        print(f"{'':<22} bench packets not in -F 3: {len(bench_unvalidated)}")

    if args.check:
        floors = TRACKS[args.track]
        problems = []
        if clean_matched < floors["min_clean_matched"]:
            problems.append(
                f"clean matched {clean_matched} < {floors['min_clean_matched']}"
            )
        if repair_matched < floors["min_repair_matched"]:
            problems.append(
                f"repair matched {repair_matched} < {floors['min_repair_matched']}"
            )
        if len(unvalidated) > floors["max_unvalidated"]:
            problems.append(
                f"unvalidated packets {len(unvalidated)} > {floors['max_unvalidated']}"
            )
        repair_keys = {C.key(e) for e in repair}
        for src, dst, info in floors.get("required_packets", []):
            if (src, dst, info) not in repair_keys:
                problems.append(
                    f"required packet {src[0]}-{src[1]}>{dst[0]}-{dst[1]} "
                    f"{info!r} not decoded"
                )
        if twin_decoded:
            missing_from_twin = repair_keys - twin_decoded
            twin_only = twin_decoded - repair_keys
            print(
                f"  twin packet symmetry: {len(missing_from_twin)} missing "
                f"from twin, {len(twin_only)} twin-only"
            )
            if missing_from_twin or twin_only:
                problems.append(
                    f"twin packet sets differ: {len(missing_from_twin)} "
                    f"missing, {len(twin_only)} twin-only"
                )
        if problems:
            print("REGRESSION:", "; ".join(problems))
            return 1
        print("OK: recall and repair precision at or above the recorded floors")
    return 0


if __name__ == "__main__":
    sys.exit(main())
