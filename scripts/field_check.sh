#!/usr/bin/env bash
# Hardware field check for the live audio / PTT / network TNC paths.
#
# Nothing here needs to be modified: set the environment variables that match
# the station and run it once a radio and sound interface are attached.
#
#   AX25_PTT_PORT       serial port wired to the radio's PTT, e.g. /dev/ttyUSB0
#   AX25_PTT_LINE       rts or dtr (default rts)
#   AX25_PTT_INVERT     set to 1 for an active-low interface
#   AX25_INPUT_DEVICE   discriminator/speaker capture device (required)
#   AX25_SPEAKER_DEVICE optional second capture device (speaker audio)
#   AX25_OUTPUT_DEVICE  transmit device (default null; use pulse + sink for a radio)
#   AX25_SINK           PipeWire/PulseAudio sink wired to the radio
#                       (set AX25_OUTPUT_DEVICE=pulse when using this)
#   AX25_RECORD_DIR     where to write the validation WAVs (default /tmp/ax25-field)
#
# Never point AX25_OUTPUT_DEVICE/AX25_SINK at the user's headphones.

set -euo pipefail
cd "$(dirname "$0")/.."

INPUT_DEVICE="${AX25_INPUT_DEVICE:-}"
OUTPUT_DEVICE="${AX25_OUTPUT_DEVICE:-null}"
RECORD_DIR="${AX25_RECORD_DIR:-/tmp/ax25-field}"
PTT_PORT="${AX25_PTT_PORT:-}"
PTT_LINE="${AX25_PTT_LINE:-rts}"

say() { printf '\n== %s ==\n' "$*"; }
skip() { printf 'SKIP: %s\n' "$*"; }

say "Build"
cargo build --release

say "Audio devices"
./target/release/live devices

if [ -z "$INPUT_DEVICE" ]; then
  skip "AX25_INPUT_DEVICE is not set; capture/network checks skipped"
else
  say "Capture 5 s of discriminator${AX25_SPEAKER_DEVICE:+ + speaker} audio"
  mkdir -p "$RECORD_DIR"
  args=(capture --device "$INPUT_DEVICE" --duration 5 --record-dir "$RECORD_DIR")
  if [ -n "${AX25_SPEAKER_DEVICE:-}" ]; then
    args+=(--speaker-device "$AX25_SPEAKER_DEVICE")
  fi
  ./target/release/live "${args[@]}"
  ls -l "$RECORD_DIR"

  say "KISS TCP startup/shutdown (no client, silent output)"
  ./target/release/live kiss \
    --device "$INPUT_DEVICE" \
    --output-device "$OUTPUT_DEVICE" ${AX25_SINK:+--sink "$AX25_SINK"} \
    --listen 127.0.0.1:0 --duration 2 --no-csma --quiet

  say "AGWPE TCP startup/shutdown (no client, silent output)"
  ./target/release/live agw \
    --device "$INPUT_DEVICE" \
    --output-device "$OUTPUT_DEVICE" ${AX25_SINK:+--sink "$AX25_SINK"} \
    --listen 127.0.0.1:0 --duration 2 --no-csma --quiet

  say "NET/ROM node startup/shutdown (no neighbours, no broadcasts)"
  ./target/release/live netrom --node-call N0CALL-7 --alias TEST \
    --device "$INPUT_DEVICE" \
    --output-device "$OUTPUT_DEVICE" ${AX25_SINK:+--sink "$AX25_SINK"} \
    --nodes-interval 0 --duration 2 --no-csma --quiet
fi

if [ -z "$PTT_PORT" ]; then
  skip "AX25_PTT_PORT is not set; serial PTT checks skipped"
else
  say "Serial PTT read-back ($PTT_PORT, $PTT_LINE)"
  ./target/release/live ptt --port "$PTT_PORT" --line "$PTT_LINE" --check

  say "Serial PTT key/unkey (1 s)"
  ./target/release/live ptt --port "$PTT_PORT" --line "$PTT_LINE" ${AX25_PTT_INVERT:+--invert} --seconds 1

  say "Serial PTT keyed-state test"
  WAVECORE_PTT_TEST_PORT="$PTT_PORT" WAVECORE_PTT_TEST_LINE="$PTT_LINE" \
    cargo test --release --lib ptt::tests::serial_ptt_field_check -- --nocapture
fi

say "Done"
cat <<'EOF'
Remaining manual checks once a radio is attached:
  * Watch the rig's PTT indication and a wattmeter during the key/unkey test.
  * With a KISS client (Dire Wolf, APRX, Xastir via the AGW port), exchange a
    UI frame and, through the AGW port, a full connect/data/disconnect.
  * On a busy channel, confirm the transmitter defers (CSMA/DCD) rather than
    transmitting over an existing signal.
  * Compare the simultaneous disc/speaker recordings for receive de-emphasis:
    the discriminator recording should decode cleanly without the speaker
    recording's high-frequency roll-off.
EOF
