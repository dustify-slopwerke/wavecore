#!/usr/bin/env bash
# Cross-check the G3RUH 9600-baud modem against Dire Wolf in both directions.
#
# Usage: scripts/dw9600_check.sh [DIR]
#   DIR   Dire Wolf build directory containing gen_packets and atest
#         (default: $DIREWOLF_BUILD, else ../direwolf/build/src relative to wavecore)
#
# 1. Dire Wolf generates a 9600-baud scrambled-baseband WAV; `decode --baud
#    9600` must recover the frame.
# 2. `modulate --mode g3ruh` generates a WAV; Dire Wolf `atest -B 9600` must
#    recover the frame.
set -euo pipefail

cd "$(dirname "$0")/.."

dw_dir=${1:-${DIREWOLF_BUILD:-../direwolf/build/src}}
gen="$dw_dir/gen_packets"
atest="$dw_dir/atest"
for tool in "$gen" "$atest"; do
    if [[ ! -x "$tool" ]]; then
        echo "missing $tool (build Dire Wolf or pass its build directory)" >&2
        exit 2
    fi
done

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

cargo build --bin decode --bin modulate >/dev/null

printf 'N0CALL>APRS:>direwolf to our modem\n' > "$work/message.txt"
"$gen" -B 9600 -o "$work/dw.wav" "$work/message.txt" >/dev/null
out=$(target/debug/decode "$work/dw.wav" --baud 9600)
if ! grep -q 'N0CALL>APRS:>direwolf to our modem' <<<"$out"; then
    echo "Dire Wolf -> our decoder failed:" >&2
    echo "$out" >&2
    exit 1
fi
echo "Dire Wolf 9600 -> our decoder: OK"

target/debug/modulate --mode g3ruh --source N0CALL --dest APRS \
    --info '>our modem to direwolf' --output "$work/ours.wav" \
    --sample-rate 48000 --quiet
out=$("$atest" -B 9600 "$work/ours.wav" 2>&1)
if ! grep -q 'N0CALL>APRS:>our modem to direwolf' <<<"$out"; then
    echo "Our modulator -> Dire Wolf failed:" >&2
    echo "$out" >&2
    exit 1
fi
echo "Our G3RUH 9600 -> Dire Wolf: OK"
