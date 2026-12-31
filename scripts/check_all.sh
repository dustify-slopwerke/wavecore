#!/usr/bin/env bash
# Reproduce every claim in one pass: unit/integration tests, a G3RUH
# 9600-baud file/stream round trip, the WA8LMF Track 2 recall/precision
# gate, calibration-tone false positives, and optionally the off-air
# multimode checks (network required).
#
# Usage: scripts/check_all.sh [--offair] [--skip-benchmark]
#   --offair           fetch/verify dsd-neo IQ fixtures and run the off-air
#                      DMR/M17/NXDN/P25/System Fusion checks (needs network on first run);
#                      set WAVECORE_OFFAIR_VOICE=1 to also synthesize speech
#   --skip-benchmark   skip the slower Track 2 and calibration-tone gates
set -euo pipefail

cd "$(dirname "$0")/.."

offair=0
skip_benchmark=0
for arg in "$@"; do
    case "$arg" in
        --offair) offair=1 ;;
        --skip-benchmark) skip_benchmark=1 ;;
        -h|--help)
            cat <<'EOF'
Usage: scripts/check_all.sh [--offair] [--skip-benchmark]
  --offair           fetch/verify dsd-neo IQ fixtures and run the off-air
                     DMR/M17/NXDN/P25/System Fusion checks (needs network on first run)
  --skip-benchmark   skip the slower Track 2 and calibration-tone gates
EOF
            exit 0
            ;;
        *)
            echo "unknown argument: $arg" >&2
            exit 2
            ;;
    esac
done

step() {
    printf '\n==> %s\n' "$*"
}

step "cargo test (unit, integration, doctests)"
cargo test

step "G3RUH 9600-baud modulate/decode round trip"
cargo build --bin decode --bin modulate --bin g3ruh --bin aprs
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
target/debug/modulate --mode g3ruh --source N0CALL --dest APRS \
    --info '>gate check' --output "$work/g3ruh.wav" --sample-rate 48000 --quiet
file_out=$(target/debug/decode "$work/g3ruh.wav" --baud 9600)
if ! grep -q 'N0CALL>APRS:>gate check' <<<"$file_out"; then
    echo "G3RUH file decode failed:" >&2
    echo "$file_out" >&2
    exit 1
fi
python3 -I -c 'import sys, wave
w = wave.open(sys.argv[1])
sys.stdout.buffer.write(w.readframes(w.getnframes()))' \
    "$work/g3ruh.wav" > "$work/g3ruh.pcm"
stdin_out=$(target/debug/g3ruh decode --stdin --sample-rate 48000 < "$work/g3ruh.pcm")
if ! grep -q 'N0CALL>APRS:>gate check' <<<"$stdin_out"; then
    echo "G3RUH stdin decode failed:" >&2
    echo "$stdin_out" >&2
    exit 1
fi
echo "G3RUH file and streaming decodes passed."

step "300-baud HF AFSK modulate/decode round trip"
target/debug/modulate --baud 300 --source N0CALL --dest APRS \
    --info '>hf gate check' --output "$work/hf300.wav" --sample-rate 44100 --quiet
hf_out=$(target/debug/decode "$work/hf300.wav" --baud 300)
if ! grep -q 'N0CALL>APRS:>hf gate check' <<<"$hf_out"; then
    echo "HF300 decode failed:" >&2
    echo "$hf_out" >&2
    exit 1
fi
echo "HF300 modulate/decode passed."

step "APRS text decoder"
aprs_out=$(target/debug/aprs 'N0CALL-9>APRS:!4903.50N/07201.75W>gate check' --format json)
if ! grep -q '"kind":"Position"' <<<"$aprs_out" || ! grep -q '"comment":"gate check"' <<<"$aprs_out"; then
    echo "APRS text decode failed:" >&2
    echo "$aprs_out" >&2
    exit 1
fi
echo "APRS text decoder passed."

if [[ "$skip_benchmark" -eq 0 ]]; then
    step "cargo build --release --bins"
    cargo build --release --bins

    step "WA8LMF Track 2 recall/precision gate (about 90 s)"
    python3 -I scripts/benchmark.py --track 2 --check

    step "calibration-tone false-positive gate"
    python3 -I scripts/benchmark.py --cal-tones
fi

if [[ "$offair" -eq 1 ]]; then
    step "build debug multimode"
    cargo build --bin multimode

    step "off-air DMR/M17/NXDN/P25/System Fusion check (downloads pinned fixtures)"
    offair_args=(--multimode target/debug/multimode)
    if [[ -n "${WAVECORE_CODEC2:-${AX25MODEM_CODEC2:-}}" ]]; then
        offair_args+=(--codec2 "${WAVECORE_CODEC2:-${AX25MODEM_CODEC2:-}}")
    fi
    if [[ "${WAVECORE_OFFAIR_VOICE:-${AX25MODEM_OFFAIR_VOICE:-0}}" == 1 ]]; then
        offair_args+=(--voice)
    fi
    python3 -I scripts/offair_check.py "${offair_args[@]}"

    step "off-air assertions through the library"
    cargo test --test offair -- --ignored
fi

printf '\nAll requested checks passed.\n'
