# wavecore

![CI](https://github.com/dustify-slopwerke/wavecore/actions/workflows/ci.yml/badge.svg)

A Rust AX.25 packet-radio softmodem, focused on 1200-baud
Bell 202 AFSK, with 300-baud HF AFSK and 9600-baud G3RUH support. It is
decode-first: several demodulator hypotheses run over the same audio, their
results are merged, and damaged frames can be recovered with CRC-aided
repair. It also includes an offline transmitter, streaming decode from raw
PCM, and live audio capture/playback with PTT keying and CSMA. The AX.25
modem is an original Rust implementation; several multimode decoders are
ports or derivatives of upstream projects — see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

The decoder is validated against the WA8LMF TNC Test CD v2.0 and compared with
Dire Wolf 1.8.2 (external test assets are not redistributed). See
[STATUS.md](STATUS.md) for engineering notes, design decisions and full
measurement details.

The same library also contains receive-only decoders for POCSAG, FLEX, ACARS,
AIS, ADS-B, VOR/ILS/marker beacons, DAB Mode I (ensemble/FIC plus DAB MP2
and DAB+ HE-AAC audio, with optional system `libmpg123`/`libfdk-aac`),
DVB-T (EN 300 744 2K/8K OFDM to MPEG-TS, including TPS, RS(204,188),
PAT/PMT/SDT service discovery, EIT/TDT/TOT electronic programme guide
(current-event names per service) and service audio extraction: MP2 via
libmpg123 and ADTS AAC via libfdk-aac; streaming 10 MS/s capture decodes at
~1.8x realtime), DVB-T2 (EN 302 755 T2-base SISO: P1 acquisition, L1-pre/
L1-post signalling, 32K/16K/8K/4K/2K/1K OFDM with all pilot patterns and
normal/extended carrier modes, 16K/64K LDPC + BCH, QPSK through 256-QAM with
rotated constellations, common/type-1 PLPs and per-frame time interleaving,
HEM/NM BBFRAME reconstruction, PAT/PMT/SDT, EIT/TDT/TOT programme guide
and MP2/AAC-LATM/ADTS audio),
433 MHz ISM sensors (CurrentCost, Fine Offset, LaCrosse TX, Nexus/TFA,
Cotech 36-7959, Inovalley kw9015b, Bresser 3CH, TPMS, channelised narrowband
OOK extraction, 4b6b-coded fixed-code OOK remotes and a generic OOK burst
reporter), 864.3 MHz 50 kbit/s FSK
beacons and 870–876 MHz
Silver Spring Networks mesh frames (PHR/LFSR descrambling, CRC-32 FCS,
EUI-64 and DLL/MPDU TLVs), TETRA, PACTOR, FreeDV, SSTV slow-scan television, a range of HF FSK/PSK text
modes,
and the common digital-voice modes (DMR, dPMR, P25
Phase 1, P25 Phase 2, NXDN, D-STAR, System Fusion and M17).  The
digital-voice decoders share baseband symbol-clock and FEC primitives under
`src/dv/`; the `multimode` binary exposes POCSAG, FLEX, ACARS and the
digital-voice decoders.

On the network side, the combined `live daemon` can run an AX.25/APRS
digipeater (`[digipeater]`), periodic position/status/object beacons
(`[beacon]`/`[[beacons]]`), and APRS-IS upload with optional IS-to-RF message
gating (`[aprs_is]`) alongside KISS, AGWPE and NET/ROM.  The `aprs` binary
decodes TNC2 monitor lines or raw APRS information fields without audio.

## Requirements and build

- Linux (ALSA; PulseAudio/PipeWire are reached through the ALSA `default`/
  `pulse` plugin; there is no native JACK backend).
- Rust with edition 2024 support (Rust 1.85 or newer; tested on current
  stable).
- Build tools, `pkg-config` and ALSA headers, for example on Debian/Ubuntu:
  `sudo apt install build-essential pkg-config libasound2-dev`
  (Fedora: `sudo dnf install gcc pkgconf-pkg-config alsa-lib-devel`).
- Optional runtime libraries, loaded dynamically and never required to build:
  `libmpg123` (DAB/DVB MP2 audio), `libfdk-aac` (DAB+/DVB HE-AAC audio),
  `libcodec2` (M17 voice synthesis) and `mbelib` (AMBE/IMBE/D-STAR voice
  synthesis). Set `WAVECORE_MBELIB` / `WAVECORE_CODEC2` if they are in
  non-standard locations.

```sh
cargo build --release
cargo test --release
```

`scripts/check_all.sh` additionally runs G3RUH/HF300/APRS round trips and the
WA8LMF Track 2/calibration gates; it requires the external TNC Test CD and a
Dire Wolf build (paths can be overridden). Off-air fixture checks are opt-in:
run `python3 scripts/offair_check.py` first, then
`cargo test --release --test offair -- --ignored`. Golden real-audio slices
are not redistributed; see `tests/data/README.md` and `WAVECORE_GOLDEN_DIR`.

Main binaries in `target/release/`:

| binary | purpose |
|---|---|
| `decode` | file or stdin decoder, text or JSON output |
| `aprs` | decode TNC2 monitor lines or raw APRS info text to summary/JSON |
| `modulate` | offline AFSK transmitter: frame in, WAV out |
| `live` | live capture/decode/record and PTT + CSMA transmission |
| `bench` | development benchmark with a narrower ensemble |
| `multimode` | POCSAG/FLEX/ACARS/DV decoder, text or JSON Lines, offline or live capture |
| `mbevoc` | optional voice synthesis from raw MBE frames via system mbelib |
| `dab` | decode DAB/DAB+ ensembles and audio from a 2.048 MS/s IQ recording to WAV |
| `dvbt` | decode a DVB-T IQ recording to MPEG-TS and optional service audio WAV (`--service`, `--wav`); prints EIT current programmes |
| `dvbt2` | decode a DVB-T2 IQ recording to MPEG-TS and optional service audio WAV (`--service`, `--wav`); prints EIT current programmes |
| `g3ruh` | 9600-baud G3RUH baseband modem: decode WAV/FLAC, modulate a UI frame to WAV |
| `sstv` | decode SSTV audio (WAV) to PNG with diagnostics, encode a PNG to SSTV WAV, list modes |

Other `src/bin/*` tools (`probe`, `magtrace`, `aplustrace`, `inspect`,
`genwav`) are development aids whose flags may change.

## Decoding

```sh
# Monitor-style output: time<TAB>SOURCE>DEST,PATH:info
./target/release/decode recording.wav

# JSON document, pretty-printed
./target/release/decode recording.flac --format json --pretty

# Enable CRC-aided repair (up to 4 bit flips) and a time range
./target/release/decode recording.wav --fix 4 --start 60 --duration 30
```

Useful options:

- `--format text|json` — text lines or a JSON document.
- `--fix 0..4` — CRC-aided repair level; 0 is clean-only.
- `--min-phases N` — repairs must be seen by N timing phases or two detector
  families (default 3).
- `--allow-bad-checksums` — keep CRC-valid frames whose explicit NMEA
  checksum is wrong. By default these are treated as CRC collisions.
- `--aprs` — append `\t# <summary>` with the decoded APRS fields to text
  monitor lines (JSON output already carries the structured `aprs` object).
- `--from CALL` / `--to CALL` / `--via CALL` — keep only frames whose
  source/destination matches the callsign or whose digipeater path contains
  it (SSID optional; bare calls match any SSID), in file and `--stdin` modes.
  Invalid or empty filters are rejected before decoding.
- `--output PATH` — write to a file instead of stdout.

JSON frames contain source, destination, path, control/PID, information as
text and hex, raw frame hex, CRC/repair status, the winning hypothesis and
soft-confidence statistics.  For APRS UI frames (PID 0xF0) whose information
field decodes, `aprs_kind` (e.g. `Position`, `Message`, `Weather`),
`aprs_summary` (source callsign plus decoded fields) and a structured `aprs`
object (kind, summary, payload and the applicable `position`, `symbol`,
`weather`, `message`, `object`, `status`, `telemetry`, `timestamp`,
`comment` and nested `third_party` fields) are included too.

### APRS text decoding

`aprs` decodes APRS packets without audio, accepting either a TNC2 monitor
line (`SRC>DEST[,PATH]:info`) or a raw information field (use `--info` to
force the latter, with optional `--source`/`--dest` callsigns); `--format
json` emits `AprsDetail` JSON Lines (`--pretty` indents each object) and
`--stdin` reads one packet per line:

```sh
./target/release/aprs 'N0CALL-9>APRS,WIDE1-1*:!4903.50N/07201.75W>test' --format json
./target/release/aprs '!4903.50N/07201.75W>raw info'
cat packets.txt | ./target/release/aprs --stdin --format json
```

### Streaming from a pipe

`--stdin` reads raw PCM, so the decoder can sit behind an SDR tool:

```sh
rtl_fm -f 144.39M -M fm -s 48000 -A fast - | \
    ./target/release/decode --stdin --sample-rate 48000 --format json
```

Formats are `s16le` (default), `s16be` and `f32le`; use `--channels` /
`--channel` for interleaved input. Streaming JSON is JSON Lines (one object
per frame). Streaming uses `LiveDecoder` with a reduced real-time ensemble
(discriminator branches including DPLL, plus the three inverse-de-emphasis
envelope branches). Hypotheses for one burst are arbitrated into a single
result (clean CRC preferred, then fewest repair flips), timestamps mark the
burst start, and repairs are one-shot without the file decoder's multi-phase
confirmation.

### 9600-baud G3RUH

Direct-FSK 9600-baud packet is handled by the `g3ruh` tool, the
`wavecore::g3ruh` library module, and the standard decode/modulate tools:

```sh
# Decode a 9600-baud recording (or piped PCM) with the standard decoder.
./target/release/decode recording.wav --baud 9600
rtl_fm -f 144.39M -M fm -s 48000 -A fast - | \
    ./target/release/decode --stdin --sample-rate 48000 --baud 9600

# Or with the dedicated tool, including raw PCM from a pipe.
./target/release/g3ruh decode recording.wav
rtl_fm -f 144.39M -M fm -s 48000 -A fast - | \
    ./target/release/g3ruh decode --stdin --sample-rate 48000

# Generate a test WAV carrying one UI frame.
./target/release/g3ruh modulate --source N0CALL --dest APRS \
    --info '>test' --output /tmp/g3ruh.wav
./target/release/modulate --mode g3ruh --source N0CALL --dest APRS \
    --info '>test' --output /tmp/g3ruh.wav
```

The transmitter NRZI-encodes the HDLC bits and then applies the
`1 + x^12 + x^17` scrambler; the receiver descrambles, NRZI-decodes, slices
over 12 timing phases at five nearby symbol rates (±0.5 % clock error) and
both polarities, and runs the shared HDLC deframer.  Only FCS-valid frames
are reported.  The frame helper includes an eight-flag preamble so the
descrambler settles; the live `--baud 9600` path derives its preamble from
TXDELAY instead.  `scripts/dw9600_check.sh` cross-checks interoperability
with Dire Wolf in both directions (when its build tree is available).  The transmitter uses raised-cosine pulse shaping
(roll-off 0.35) with peak normalisation, and frames survive a low-passed
channel and about +1 dB SNR in the loopback tests.  `--stdin` uses a streaming demodulator (one-second
windows with 50 % overlap) so piped audio decodes as it arrives.

### 300-baud HF AFSK

HF packet (300 baud, mark 1600 Hz, space 1800 Hz) uses a compact ensemble in
`modem::default_hf300_hypotheses`: three frequency-discriminator cutoffs
(150/220/300 Hz), a DPLL discriminator branch, and three narrow envelope
detectors with a five-gain bank.  The standard decoder selects it with
`--baud 300` in both file and `--stdin` modes, and `live capture --baud 300`
/ `LiveDecoder::with_baud(..., 300.0)` use it for live decode:

```sh
./target/release/decode hf300.wav --baud 300
./target/release/modulate --source N0CALL --dest APRS --baud 300 \
    --info '>hf test' --output /tmp/hf300.wav
./target/release/live capture --baud 300 --device ...
./target/release/live send --baud 300 ...
```

Mark/space tones are optional on `modulate`, `live` transmit and
`[transmit]`; they default to 1600/1800 Hz at 300 baud and 1200/2200 Hz
otherwise, and can still be overridden explicitly.

The 1200-baud ensemble and its benchmark behaviour are unchanged; the
300-baud choices are isolated in the new hypothesis builder.

## Pagers, ACARS and digital voice

`multimode` decodes the non-AX.25 modes from the same discriminator audio
(WAV/FLAC, raw PCM on stdin, or a live capture device with `--live`):

```sh
# Everything: POCSAG, FLEX, ACARS and all DV modes.
./target/release/multimode recording.wav

# One family, JSON Lines.
./target/release/multimode recording.wav --mode acars --format json
./target/release/multimode recording.wav --mode dv --dv-mode dmr,p25

# P25 Phase 2; the WACN:SYSID:NAC scrambler seed is recovered from the ACCH
# parity automatically, or can be supplied when known.
./target/release/multimode recording.wav --mode dv --dv-mode p25p2 \
    --p25-seed 0xBEE00:0x1A5:0x293

# Weak recording: run more symbol-timing phases (default 8, costs CPU).
./target/release/multimode recording.wav --phases 16

# Known pager bit rate: try only that rate (3x less CPU; default all three).
# Phase decoding is split across cores automatically.
./target/release/multimode recording.wav --mode pocsag --pocsag-baud 1200

# Raw PCM from a scanner/SDR pipe.
rtl_fm -f 453.4M -M fm -s 48000 -A fast - | \
    ./target/release/multimode --stdin --sample-rate 48000 --mode pocsag

# Live monitor: capture the default device, decode sliding windows as audio
# arrives, and suppress duplicates from overlapping windows.
./target/release/multimode --live --mode pocsag --phases 16

# Pick a device/rate and widen the window for FLEX/ACARS bursts.
./target/release/multimode --live --input-device hw:1,0 --capture-rate 48000 \
    --window 5 --hop 1 --mode auto
```

`--stream` applies the same sliding-window scheduler to a file or stdin
instead of a capture device, which is useful for unbounded SDR pipes and for
replaying recordings through the live path:

```sh
# Decode as audio arrives instead of buffering the pipe to EOF.
rtl_fm -f 453.4M -M fm -s 48000 -A fast - | \
    ./target/release/multimode --stream --stdin --sample-rate 48000 --mode pocsag

# Replay through the same window/dedupe/ACARS-hold logic.
./target/release/multimode --stream recording.wav --format json
```

Live ACARS fragments are held for `--acars-hold` seconds (default 8) so
multi-block messages split across decode windows print once, reassembled;
set it to 0 to print each block as soon as it decodes.  On a quiet channel,
`--squelch DBFS` skips decode windows below that RMS level (e.g.
`--squelch -40`) to save CPU; the summary reports how many were skipped.
`--squelch auto` tracks the recent signal peak and closes the gate up to
10 dB below it, re-opening as the peak decays, so a continuous carrier keeps
decoding.
DV decoder state is carried between windows, so a D-STAR header seen in an
earlier window still unlocks `DV data` frames in later windows; P25
IDEN_UP band tables and DMR MBC/LCN tables learned earlier resolve
frequencies for later grants; FLEX group enrolment plus grouped delivery
fragments survive window boundaries; and M17 keeps its active LSF, LICH
chunks, packet assembly and META text assembly across windows.
`--record FILE` writes the mono audio fed to the decoder as a 16-bit WAV
while events are printed, which is handy for saving an interesting capture
for offline analysis:

```sh
./target/release/multimode --live --mode dv --record capture.wav
```

`--utc` replaces the seconds-since-start column with an absolute UTC
timestamp (`YYYY-MM-DDTHH:MM:SS.mmmZ`, relative to process start) and adds
a `utc` field to JSON Lines.  `--stats` prints a per-protocol and per-DV-mode
event breakdown on shutdown (even with `--quiet`).

Supported decoders:

| mode | what is decoded |
|---|---|
| POCSAG | 512/1200/2400 baud, BCH repair, address/function, numeric, alphanumeric and tone-only pages |
| FLEX | 1600/3200 baud, 2- and 4-level, alphanumeric/numeric/binary/short-message/secure/tone-only pages, group calls, non-group + group multi-fragment reassembly, short and long (multi-word) addresses |
| ACARS | 2400 baud MSK, parity and CRC-16, header fields, downlink message number/flight ID, uplink/downlink direction, ETB continuation flag, multi-block reassembly, Q-label OOOI/ETA fields and text |
| DMR Tier II/III | tolerant sync (fixed middle 32 bits) with QR(16,7) embedded signalling for voice colour codes (before a colour code is learned a weak near-sync must also show independent 4800-symbol/s data, measured over a long window with silence/idle runs ignored, so neither dPMR nor NXDN 4800 audio produces DMR frames), voice-LC/CSBK/PI-header metadata (source/talkgroup/encryption), Tier III standard CSBK classification and channel grants (private/talkgroup voice and data, channel/timeslot/emergency; Aloha, announcement, clear, protect, move-TSCC and preamble fields; Motorola Connect Plus registration/affiliation and channel messages; Capacity Plus/Max Aloha, channel updates, data-window, site-status and preamble fields), MBC absolute channel parameters (LCN→downlink/uplink frequency used by later grants), multi-block control (MBC) header and CRC-checked payload, TDMA slot, AMBE+2 voice extraction |
| P25 Phase 2 | service-option flags (emergency/encrypted) from group/unit/telephone/regroup grants propagated into `metadata.emergency`/`encrypted`, stage 1: 6000-symbol/s S-ISCH frame sync by soft correlation (both polarities, weak/mis-sliced syncs included), four-timeslot windows, the 8-bit DUID per slot against the 16 canonical codewords, and each slot's 40-bit ISCH against the 128 I-ISCH codewords (channel, ISCH location, free bit, UF count; S-ISCH labelled), the window's superframe position (`sf=N`) derived from those channel/location pairs, the descrambled window bits as the payload (the WACN/SYSID/NAC seed is recovered automatically from a scrambled ACCH burst's linear RS parity, or supplied with `--p25-seed`) plus any FACCH/SACCH bursts that pass RS(63,35) decoding with the punctured-parity erasures and CRC-12 (reported as `FACCHn=<MAC bytes>`/`SACCHn=<MAC bytes>`), with the standard MAC messages summarized — group/unit/telephone voice user grants with talkgroup/target, source, service options and extended-form home SUID, plus the standard opcode length table.  LCCH bursts (DUID 4/13) use CRC-16 over 164 bits, report their 12-bit NAC (also into `metadata.nac`), and parse their 18-octet MAC message.  The MAC PDU header is reported (PTT / END / IDLE / ACTIVE / HANGTIME with its offset), and voice-grant talkgroup/target/source IDs fill `metadata.talkgroup`/`destination_id`/`source_id`.  4V and 2V bursts yield 72-bit AMBE+2 voice codewords (four and two per burst, TIA-102 BBAC's interleave) reported as `4V voice slotN`/`2V voice slotN` frames and synthesized by `--voice-out` (18 frames per slot per 360 ms superframe) |
| P25 Phase 1 | service-option flags (emergency bit 7, encrypted bit 6) propagated from grants/telephone/SNDCP/MFID90 grants into `metadata.emergency`/`encrypted`, frame sync (tolerant, gated by payload FEC), BCH NID, NAC, data-unit type, HDU encryption header (MI/ALGID/KID/talkgroup), LDU2 encryption sync (MI/ALGID/KID), LDU1/terminator LCW source/talkgroup, PDU trellis blocks with trunking header/payload CRC, TSDU TSBKs (CRC-16 blocks) with group/unit voice grants, grant updates, data grants/announcements, group-affiliation/unit- and location-registration responses, call alert, status update/query, message update, ack/queued/deny responses, unit-to-unit answer requests, telephone-interconnect voice grants and answer requests (digits), SNDCP data grants/pages/announcements, adjacent-site status and unit registration commands/de-registration acks, MBT group-affiliation and unit-registration responses, plus FDMA/VUHF/TDMA IDEN_UP channel-to-frequency resolution (downlink and uplink, also applied to MBT grants), MBT group/unit voice grants (opcode, traffic channel, talkgroup/target, source, service options), telephone interconnect grants/updates, individual/group data grants, unit answer requests, extended status/message/call-alert commands with source/target FQ, group-affiliation queries and responses (GA/GAV), roaming address commands/updates, protection parameter broadcasts, inbound (ISP) MBT metadata for unit-to-unit voice/telephone service requests, explicit dial, identifier updates, and MFID 0x90 regroup/extended-function requests (metadata-only, never grants/frequencies), foreign-system TDMA identifier updates (0x33) reported without changing the current IDEN table, Motorola MFID 0x90 MBT group-regroup channel grants (0x02) with IDEN frequency resolution and service flags, and network/site status broadcasts (WACN, system ID, RFSS/site, LRA, channels), IMBE voice extraction, plus vendor TSBK extensions for Motorola MFID 0x90 (group regroup add/delete/grant/update, extended function, traffic-channel ID, queued/deny/ack responses, scan marker, emergency alarm, base station ID with 6-bit CWID and IDEN channel, planned shutdown, TDMA data channel) and L3Harris MFID 0xA4 0x30 explicit-encryption regroup command; ISP-protected/inbound TSBKs (protect bit) summarized as metadata-only service/status/registration/auth requests without producing grants or frequencies; other vendor MFIDs are reported raw and never dispatched as standard TSBK opcodes; outbound PDU/MBT vendor MFIDs likewise emit raw `Vendor MFID 0x.. op=.. data=..` frames and cannot alias standard grants |
| NXDN | 9600 bit/s (4800 symbols/s) and 4800 bit/s (2400 symbols/s) variants, PN95 frame-body descrambling (seed 228), RAN, LICH direction, VCALL and TX_REL/DISC call type/emergency/inter-system/priority/duplex/cipher fields, all other layer-3 message types by name from FACCH, SCCH structure/ID/prefix/repeater fields with direction and reserved-value flags, Kenwood PROP_FORM talker-alias fragments (four-fragment assembly, 14-character text, bound to the active VCALL source and propagated to later VCALL/voice frames as `source_alias`), ARIB segmented aliases (0xE7 extended type, 1-4 segments, CRC-32 checked, Shift-JIS-like text), AMBE+2 voice extraction |
| dPMR | ETSI TS 102 658 4800 bit/s 4FSK (2400 symbols/s, both polarities): Message_Frame headers (message type, called/calling 24-bit air interface IDs as dialled strings, communications mode/version/format, emergency, powersave wake-up count, colour code, Hamming(12,8)/CRC-8 correction), voice-frame CCH halves (CRC-7, superframe frame numbers, identity halves, slow data, colour code), End_Frames (type/ARQ/Tx_WAIT/status), and eight 72-bit AMBE+2 voice codewords per voice frame |
| D-STAR | header callsigns (destination, source, access repeater RPT1 and destination repeater RPT2 as metadata), slow-data header recovery for late join, DV voice payloads, slow-data NMEA GPS sentences (lat/lon/speed/bearing/altitude into metadata) and 20-character text messages |
| System Fusion | FICH frame type, DG-ID, header callsigns, CSD1/CSD2 and V/D type-2 DCH callsigns, full-rate CSD3 text messages, V/D type-1 and type-2 AMBE+2 voice extraction |
| M17 | LSF callsigns/type (data type, encryption by scrambler 8/16/24-bit or AES-128/192/256, CAN, signature bit, reserved TYPE flagging)/META (multi-block text assembly, GNSS position/altitude/speed/bearing, extended callsigns CF1/REF), LSF recovery from LICH chunks (late join), stream frame numbers, packet reassembly with CRC, packet data-type specifier (RAW/AX.25/APRS/6LoWPAN/IPv4/SMS/Winlink), AX.25 frames parsed into source/destination/PID/info and APRS text, IPv4 endpoints and SMS text, Codec 2 3200 voice and 1600 voice+data stream extraction, and BERT frames with PRBS9 lock and per-frame/total bit-error counts |

All decoders are receive-only.  AMBE/IMBE/Codec 2 voice codewords are exposed as
payload bytes by default; an optional mbelib bridge can synthesize voice from
them (see below).  DMR colour codes come from the Golay(20,8) slot type and
TDMA slot numbers from the preceding CACH TACT field (reported only when its
Hamming(7,4) codeword is error-free).  Input
for the DV modes must be discriminator audio (instantaneous
frequency), sampled at 9600 Hz or more (12000 Hz or more for P25 Phase 2's
6000-symbol/s stream).

## Voice synthesis (optional mbelib / Codec 2)

Voice codecs are not built into the crate.  `mbevoc` and the `vocoder` module
load the system **mbelib** shared library at runtime, and M17 voice uses the
system **libcodec2**; nothing is bundled and a build without either library is
unaffected:

```sh
# Install or build mbelib first (libmbe-shared.so / libmbe.so / mbe.dll).
# If it is in a non-standard place:
export WAVECORE_MBELIB=/path/to/libmbe-shared.so   # AX25MODEM_MBELIB still accepted

# Synthesize from packed 49-bit AMBE frames (7 bytes each, MSB first).
./target/release/mbevoc --codec ambe2450 --input frames.bin --output out.wav

# Or from ASCII 0/1 information bits, whitespace ignored.
./target/release/mbevoc --codec imbe4400 --format bits     --input frames.bits --output out.wav

# M17 voice: install libcodec2 (libcodec2.so) and point at it if non-standard.
export WAVECORE_CODEC2=/path/to/libcodec2.so       # AX25MODEM_CODEC2 still accepted

# Decode a recording and synthesize its voice to an 8 kHz WAV.
./target/release/multimode --mode dv --dv-mode dmr,dpmr,nxdn,fusion,p25,dstar,m17 \
    --voice-out voice.wav capture.wav
```

Supported variants: AMBE 3600×2400 (D-STAR), AMBE 3600×2450
(DMR/dPMR/NXDN/Fusion), IMBE 4400 (P25 Phase 1), IMBE 7100×4400 (ProVoice) and
Codec 2 3200 (M17, separate runtime library).
The output is 8 kHz mono 16-bit WAV, 160 samples per 20 ms frame.  D-STAR DV
payloads are synthesized by `MbelibVocoder::decode_dstar_payload`; a D-STAR
header must be decoded first, then each `DV data` frame contributes 20 ms.
DMR voice bursts are unpacked into three 72-bit AMBE+2 codewords
(`dmr::voice_codewords`); NXDN voice frames into four, after descrambling
(`nxdn::voice_codewords`); dPMR voice frames into eight, four per traffic-
channel group (`dpmr::voice_codewords`); Fusion V/D type-1 frames into five
(`fusion::voice_codewords`).  `MbelibVocoder::decode_{dmr,dpmr,nxdn,fusion}_voice`
synthesize them, and `multimode --voice-out` does this for a whole recording or,
with `--live`, incrementally as deduped voice frames arrive.
P25 LDU1/LDU2 frames carry nine 144-bit IMBE codewords
(`p25::voice_codewords`), synthesized by `MbelibVocoder::decode_p25_voice`
through mbelib's 7200×4400 frame entry point (encrypted LCWs are skipped).
M17 stream frames carry two 8-byte Codec 2 3200 frames
(`m17::voice_codewords`), decoded by `codec2::Codec2Vocoder`; `--voice-out`
loads libcodec2 lazily only when M17 voice frames are present.

**Patent notice.**  mbelib's README states that it is provided for
educational purposes and that compiled objects “may be covered by one or more
patents”; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for the full
notice and licence.  This project does not ship mbelib and makes no
representation about patent or other IP rights.  Check the requirements that
apply where you build or use it.

## Transmitting

`modulate` builds a UI frame, appends the FCS, adds HDLC bit stuffing and
flags, and writes a mono 16-bit AFSK WAV:

```sh
./target/release/modulate \
    --source N0CALL-1 --dest APRS --path N6EX-5 \
    --info '>hello from wavecore' --output out.wav

./target/release/decode out.wav
```

You can also pass `--info-hex HEX`, a complete frame without FCS with
`--raw-hex HEX`, or a TNC2 monitor line with `--tnc2 'SRC>DEST[,DIGI*]:info'`
(UI PID 0xF0, `*` sets the digipeater H bit; also accepted by `live send`).
`--baud`, `--mark`, `--space` (the latter two optional, with 300-baud HF
defaults), `--sample-rate`, `--amplitude`, `--txdelay-ms` and `--txtail-ms`
are configurable.

## SSTV images

`sstv` decodes and encodes slow-scan television audio.  It shares the
streaming decoder with SDR Studio: VIS auto-detection (standard, extended
16-bit and narrow 24-bit VIS), Martin/Scottie/Wraase/Robot/Pasokon/PD/AVT/
FAX480/B-W and the extended MP/MR/ML plus narrow MP/MC families, 45.45-baud
FSK callsign ID tags and AVT digital headers.  The decoder auto-calibrates the
passband offset from the VIS leader, corrects measured slant/clock skew from
the sync period, and emits a partial picture after missed syncs.

```sh
# Decode SSTV audio and save the picture plus JSON diagnostics
./target/release/sstv decode recording.wav --png out.png --json

# Decode using a manual mode/offset (skips VIS)
./target/release/sstv decode recording.wav --mode "Martin M1" --offset-hz 25

# Encode a PNG (exact mode dimensions) with a trailing FSK callsign ID
./target/release/sstv encode picture.png out.wav --mode PD120 --callsign N0CALL \
    --sample-rate 48000

# List supported modes, VIS codes, geometry and nominal durations
./target/release/sstv modes
```

Library entry points: `wavecore::sstv::SstvEncoder` / `SstvEncodeOptions` /
`encode_rgb`, `SstvDecoder::with_options` (`SstvOptions`: mode override,
auto-calibration, manual offset, slant correction, sync timeout),
`SstvDecoder::snapshot()` / `progress()` for live previews, and
`SstvImage::{complete, diagnostics}` (`SstvDiagnostics` carries leader
frequency, offset, line period/slant, jitter and per-line timing/quality).
`scripts/gen_sstv_iq.py` builds staged clean→noisy synthetic SSTV IQ
recordings for SDR Studio playback.

## Live audio

`live` uses cpal, which on Linux talks to ALSA; the ALSA `default` PCM reaches
PipeWire/PulseAudio when a sound server is running.

```sh
# Enumerate devices, native rates/channels and defaults.
./target/release/live devices
./target/release/live devices --json

# Check the station setup: default audio devices, serial/CM108 PTT nodes,
# mbelib, libcodec2, the test CD and the off-air fixtures.
./target/release/live doctor
./target/release/live doctor --json

# Decode live discriminator audio and record it (plus speaker audio) to WAV.
./target/release/live capture \
    --device 'sysdefault:CARD=YOURDEVICE' \
    --speaker-device 'sysdefault:CARD=YOURDEVICE' \
    --record-dir recordings --format text

# Transmit one frame, waiting for carrier sense to clear.
./target/release/live send --device 'sysdefault:CARD=YOURDEVICE' \
    --output-device pulse --sink alsa_output.usb-...analog-stereo \
    --ptt-port /dev/ttyUSB0 --ptt-line rts \
    --source N0CALL-1 --dest APRS --path WIDE1-1,WIDE2-1 \
    --info '>hello from the air'

# Decode continuously and transmit each stdin line as a UI frame.
./target/release/live serve --device 'sysdefault:CARD=YOURDEVICE' \
    --output-device pulse --sink alsa_output.usb-...analog-stereo \
    --ptt-port /dev/ttyUSB0 --source N0CALL-1 --dest APRS
```

Capture options: `--rate`/`--channels` request a configuration (the device's
default is used when it cannot honour them), `--channel` selects one channel
of multi-channel discriminator audio, and `--duration` bounds the run.
`--baud 9600` switches capture to G3RUH receive; the transmit commands
(`send`, `serve`, `kiss`, `agw`, `netrom`) accept the same flag for G3RUH
transmit, including the CSMA/PTT path.  `--baud 300` selects the 300-baud HF
AFSK receiver and, for transmit, selects the 1600/1800 Hz HF tones
automatically (override with `--mark`/`--space`).
The service commands also decode at the selected rate, and the daemon's
`[transmit] baud` drives both directions.  `--aprs` (or `[decode].aprs` in the
daemon) appends a decoded APRS summary to text monitor lines for APRS frames,
e.g. `N0CALL-9>APRS:!4903.50N/07201.75W>hi  # N0CALL-9: ...`; JSON output
already contains the structured `aprs` object.  `--from CALL`, `--to CALL`
and `--via CALL` (or `[decode].from`/`.to`/`.via`) restrict printed frames to
the given source/destination callsign or digipeater path member (SSID
optional; bare calls match any SSID); other interfaces still receive every
decoded frame.
Recordings are written as `disc-<UTC>.wav` and `speaker-<UTC>.wav` in
`--record-dir`, together with a `session-<UTC>.json` describing devices,
rates, frame counts and dropped blocks. Ctrl-C finalises the WAV headers.

`live serve` reads stdin lines: a valid TNC2 monitor line
(`SRC>DEST[,PATH]:info`) is transmitted as that complete UI frame, while any
other line becomes the information field of a frame built from
`--source`/`--dest`/`--path`.

Transmit options: `--tx-delay-ms` (key-up lead), `--tx-tail-ms`, `--slot-ms`
and `--persist` implement KISS TXDELAY/SLOTTIME/PERSIST p-persistent CSMA;
`--csma-timeout` bounds the wait (0 waits forever), and `--no-csma` transmits
immediately. Carrier sense is audio-energy DCD from the discriminator input:
an absolute threshold with `--dcd-threshold-db`, or (default) an adaptive
noise floor that seeds from the first block and tracks slowly upward and
quickly downward.

PTT is selected with exactly one of:

- `--ptt-port /dev/ttyUSB0 --ptt-line rts|dtr` (default RTS; `--ptt-invert`
  for active-low interfaces),
- `--ptt-hidraw /dev/hidraw0 --ptt-gpio 3` for a CM108/CM119 USB sound fob
  (GPIO 3 is the common PTT pin; `--ptt-invert` for active-low), or
- `--ptt-on-command CMD --ptt-off-command CMD` for `rigctl` or other GPIO
  helpers.

With none, PTT is a no-op (VOX or a self-keying interface). The serial
back-end runs raw with `CLOCAL` and without `HUPCL`, and unkeys on exit.
Both hardware back-ends unkey on drop.  `live ptt --hidraw /dev/hidraw0
--gpio 3` exercises the CM108 output path without transmitting.

**Audio routing:** `--output-device null` discards transmit audio, which is
the safe choice while no radio is connected. Use `--output-device pulse
--sink <sink-name>` to send transmit audio to a specific PipeWire/PulseAudio
sink instead of the desktop default; substitute the sink wired to your radio,
**not** your headphone/speaker sink. `pactl list short sinks` shows the names.
When transmit is left on `default`, `live` prints a warning because the audio
will be audible on whatever the desktop is using. Prefer `--output-device
null` for silent/offline tests or a specific sink wired to your radio; never
route transmit audio to headphones or desktop speakers.

`live ptt --port /dev/ttyUSB0 --line rts --check` reads the current line
state; without `--check` it keys for `--seconds` and releases.

### TCP TNC interfaces (KISS and AGWPE)

Two network interfaces let existing packet applications use the modem; they
can run separately or together:

```sh
# Transparent KISS TNC on TCP port 8001.  The host application runs AX.25.
./target/release/live kiss --listen 0.0.0.0:8001 \
    --device 'sysdefault:CARD=YOURDEVICE' \
    --output-device pulse --sink alsa_output.usb-...analog-stereo \
    --ptt-port /dev/ttyUSB0

# AGWPE TNC on TCP port 8000.  The TNC owns the connected-mode AX.25 link.
./target/release/live agw --listen 0.0.0.0:8000 \
    --device 'sysdefault:CARD=YOURDEVICE' \
    --output-device pulse --sink alsa_output.usb-...analog-stereo \
    --ptt-port /dev/ttyUSB0 --maxframe 4 --paclen 256
```

**KISS** is transparent: every received AX.25 frame (without FCS) is sent to
each client as a KISS data frame, and every data frame a client sends is
transmitted.  The host may set TXDELAY, PERSIST, SLOTTIME and TXTAIL with
KISS commands while running.

**AGWPE** implements the terminal-node-controller half: clients register a
callsign (`X`), connect (`C`/`v`/`c`), send and receive connected data
(`D`), disconnect (`d`), and use the raw/unproto (`K`, `M`, `V`) and
monitor (`k`, `m`) interfaces.  The server runs an AX.25 v2.2 data-link state
machine per connection: SABME connect with automatic v2.0 SABM fallback on
FRMR/DM, modulo-8 or modulo-128 sequence numbers, windowing (MAXFRAME),
delayed acknowledgements, RR/RNR/REJ, DM/FRMR handling, T1/T2/T3 timers and
N2 retries.  Tuning flags: `--maxframe`, `--paclen`, `--retry` (N2),
`--frack` (T1 seconds), `--resp-time` (T2) and `--check-time` (T3);
`--v20` starts connections with SABM/modulo 8, `--xid` negotiates window/N1/
N2/T1/modulo/SREJ using AX.25 v2.2 XID, and `--multi-srej` uses selective
reject frames whose information field lists multiple missing sequence
numbers.  The `H` heard-list request answers with one text + two-SYSTEMTIME
record per station; monitor output is classified U (unnumbered), I
(information), S (supervisory) or T (own transmission) and names the control
type (`[SABM]`, `[UA]`, `[REJ]`, ...).

Both commands share the capture, DCD/CSMA, PTT, recording and session
options of `capture`/`serve`.  Decoded frames are still printed to stdout so
the channel can be monitored while a client is attached.

#### One daemon for both interfaces

`live daemon` serves KISS and AGWPE — and optionally a NET/ROM node and
pager/ACARS/DV monitoring — from one process, one capture stream and one
transmitter, configured by a TOML file instead of a long command line:

```sh
./target/release/live daemon --config wavecore.toml
./target/release/live daemon --config wavecore.toml --check  # validate only
./target/release/live daemon --example    # print a complete example
```

```toml
[audio]
input_device = "sysdefault:CARD=YOURDEVICE"

[transmit]
output_device = "pulse"
sink = "alsa_output.usb-...analog-stereo"
ptt_port = "/dev/ttyUSB0"
tx_delay_ms = 300

[kiss]
enabled = true
listen = "127.0.0.1:8001"

[agw]
enabled = true
listen = "127.0.0.1:8000"
maxframe = 4
paclen = 256
frack = 3.0

[netrom]
enabled = true
node_call = "N0CALL-7"
alias = "NODE"
neighbours = ["W1AW:192"]
routes = ["GB7AAA:W1AW:200"]

[digipeater]
enabled = true
callsign = "N0CALL-1"
aliases = ["WIDE1-1"]
wide_prefixes = ["WIDE"]

[beacon]
enabled = true
source = "N0CALL-9"
path = ["WIDE1-1", "WIDE2-1"]
latitude = 43.0771
longitude = -79.0757
symbol = "/>"
comment = "station"
every_s = 600.0

[aprs_is]
enabled = true
server = "rotate.aprs2.net:14580"
callsign = "N0CALL-9"
passcode = 12345
filter = "t/m/100"
dedupe_s = 30.0

[multimode]
enabled = true
mode = "auto"          # auto | pocsag | flex | acars | dv
pocsag_bauds = [1200]  # one known rate saves CPU
squelch_auto = true
stats = true
```

Every section and field has a default, so only the hardware-specific values
need to be set.  Unknown keys and out-of-range values are rejected at
startup, before any audio device is opened; at least one interface (or
`[multimode]`) must be enabled, and KISS and AGWPE must not share an address.  Received frames go to
every enabled interface: KISS clients get every frame as KISS data, the
AGWPE service feeds it into the connected-mode link layer, and UI frames with
PID 0xCF go to the NET/ROM node.  Frames queued by any interface are
transmitted through the shared CSMA/PTT path, one at a time, and the
daemon's own transmissions are not echoed back to KISS clients.  With
`[multimode].enabled` the same capture is also fed to the sliding-window
pager/ACARS/DV decoder; events are printed to stdout (text or JSON Lines,
optionally UTC-stamped) and counted at shutdown with `stats = true`;
`output` appends them to a file instead of stdout (keeping the AX.25 monitor
stream separate), and `voice_out` synthesizes decoded DV speech into an
8 kHz WAV.  A
multimode-only configuration skips AX.25 decoding entirely, so the pager/DV
monitor does not pay for the TNC decoder.
With `[digipeater].enabled` the daemon also acts as an AX.25/APRS digipeater:
frames whose first unrepeated path slot matches `callsign`, an entry in
`aliases`, or a `WIDEn-N` address (`wide_prefixes`, e.g. `WIDE2-2`) are
rewritten and queued for immediate transmission (ahead of other outbound
traffic).  A consumed slot becomes the station callsign with the H bit set;
`WIDEn-N` with N > 1 is decremented and the station callsign is inserted
ahead of it (unless the eight-address AX.25 limit is reached).  Duplicates
with the same source/destination/control/PID/information (path ignored) are
suppressed for `dedupe_s` seconds (default 30; 0 disables), frames sourced
from the digipeater's own callsign are ignored, and the receiver's echo of a
repeated frame is not processed again.  With `preempt = true` (or
`live digipeat --preempt`), if the first unrepeated slot does not match, later
unused slots are scanned for the station callsign or an exact alias; a match
is marked repeated and unused earlier slots are removed (Dire Wolf's
preempt-trace behaviour).  A digipeater-only daemon (with KISS,
AGWPE and NET/ROM disabled) enables AX.25 decoding automatically.  The same
digipeater can be run without a TOML file:
`live digipeat --callsign N0CALL-1 [--alias WIDE1-1,RELAY] [--wide WIDE]
[--dedupe 30] [--check]` plus the usual capture/transmit flags (use
`--output-device null` for silent tests).
Additional beacons may be declared as an array of tables (`[[beacons]]`, same
fields as `[beacon]`); all enabled beacons run independently with their own
kind, source, path and interval.  With `[beacon].enabled` the daemon transmits
an uncompressed APRS position
report (`!DDMM.hhN/DDDMM.hhW>comment`, PID 0xF0 UI frame to `destination`,
default `APRS`, with the configured `path`), with `kind = "status"` an APRS
status report (`>comment`; the comment is the status text), or with
`kind = "object"` an APRS object report (`;NAME9 *DDHHMMz` + position;
`object_name` is the 1-9 character object name, `object_live = false` sends a
killed `_` object) through the same CSMA/PTT path
immediately at startup and then every `every_s` seconds.  `symbol` is two
characters: the APRS symbol table (`/` or `\`) followed by the symbol code
(`/>` is a car).  Latitude/longitude are decimal degrees with north/east
positive; coordinates, symbol, path length and interval are validated at
startup, and a beacon-only daemon is valid.
With `[aprs_is].enabled` the daemon uploads APRS frames heard on the radio to
an APRS-IS server: it logs in with `user CALL pass PASS [filter ...]`,
formats uploadable APRS UI frames as TNC2 lines (`SRC>DEST,DIGI*:info`),
skips frames sourced from the login callsign and its own transmit echo,
suppresses repeats of the same packet body within `dedupe_s` seconds (default
30; 0 disables), and reconnects in the background after network failures (a
bounded 256-line queue drops new frames rather than blocking the decoder
loop).  Reconnect attempts back off exponentially from 2 s to a 60 s cap and
reset after a successful login.  The daemon also submits its own configured beacon through a separate
own-source path, so the station's position/status appears on APRS-IS even
when no other IGate hears the RF transmission.  Frames whose path already
carries `TCPIP` are never uploaded back to APRS-IS (loop prevention).
With `gate_messages = true` the daemon also relays APRS-IS text messages
addressed to stations heard on RF within `gate_heard_s` seconds (default
1800): bulletins, expired/unknown addressees, own-source packets and
duplicate bodies within the dedupe window are skipped, while internet-origin
messages whose IS path already carries `TCPIP*` are still eligible; frames
just heard on RF are remembered by body so their APRS-IS copies are not
gated back onto RF (loop prevention); gated
frames are transmitted with path `TCPIP*` through the normal CSMA/PTT queue
(and the uploader refuses TCPIP-path frames, preventing loops).  Incoming
server lines are queued for callers (capped at 256; `incoming_received()`,
`incoming_pending()` and `incoming_dropped()` expose received, queued and
overflow counts).
`live aprs-passcode N0CALL-9` prints the standard APRS-IS passcode for
a callsign (SSID ignored; `N0CALL` is `13023`).  The client tracks whether
the background connection is up and stores the server's last `# logresp ...`
line; the daemon logs connect/disconnect transitions and that response and
prints an uploaded/duplicate/dropped/gated summary on shutdown, and SDR Studio
displays the connection state, last connection error and login response in its
APRS-IS status line.  Server hostnames that resolve to multiple addresses are
tried in order.  Only APRS frames
that decode beyond raw/invalid are uploaded; non-UTF-8 or control-character
information fields are refused so a packet cannot break the line protocol.
`--check` prints the APRS-IS summary; an APRS-IS-only daemon enables AX.25
decoding.  The same uploader runs without a TOML file:
`live aprs-is --callsign N0CALL-9 --server rotate.aprs2.net:14580
--passcode 13023 [--filter t/m] [--dedupe 30] [--gate-messages
--gate-heard 1800] [--check]` plus the usual capture flags.  When no enabled
daemon feature can transmit (APRS-IS upload without message gating, or
multimode monitoring alone), the daemon does not open a transmit audio device
or PTT backend at all.
The library also exposes `wavecore::pskreporter`, a reusable PSK Reporter
reception-report uploader (simplified IPFIX encoder plus a background UDP
sender) used by SDR Studio.  It validates receiver/report fields, pads and
sizes datagrams below the Ethernet MTU, sends record descriptors in the first
three datagrams and hourly, paces sends to one datagram per five minutes
unless full with randomized jitter, deduplicates callsigns (five-minute hard
limit, unchanged callsign/mode/band suppressed for an hour, band/mode changes
allowed), keeps one UDP source port and random stream ID per session, and
exposes counters through `Reporter::status()`.
The position beacon can also run without a TOML file:
`live beacon --source N0CALL-9 --latitude 43.0771 --longitude -79.0757
[--kind position|status|object] [--object-name NAME] [--object-killed]
[--destination APRS] [--path WIDE1-1,WIDE2-1] [--symbol "/>"] [--comment ...]
[--every 600] [--check]` plus the usual capture/transmit flags.
See [`wavecore.example.toml`](wavecore.example.toml) for every field.

### NET/ROM node and router

`live netrom` runs a NET/ROM layer-3 node over the same audio path.  It sends
periodic NODES broadcasts, learns routes from broadcasts heard from other
nodes, forwards packets for remote nodes (decrementing the TTL), and accepts
or originates transport circuits with a small line console:

```sh
./target/release/live netrom \
    --node-call N0CALL-7 --alias MYNODE \
    --neighbour N6EX-5:192 --neighbour W6SCE-10:160 \
    --route K6LNK-7:N6EX-5:180 \
    --nodes-interval 30 \
    --device 'sysdefault:CARD=YOURDEVICE' \
    --output-device pulse --sink alsa_output.usb-...analog-stereo \
    --ptt-port /dev/ttyUSB0
```

Console commands (one per stdin line):

- `connect CALL` — start a NET/ROM circuit to `CALL`;
- `ip NODE HEX` — queue a raw IP packet (hex bytes) to `NODE` in an
  IP-over-NET/ROM frame;
- `disconnect` — release the current circuit;
- `routes` — print neighbours, learned routes and circuits;
- `quit` — stop;
- any other line is sent to the current circuit as data plus CR.

Options: `--neighbour CALL[:QUALITY]` configures a direct AX.25 neighbour and
its link quality; `--digipeater PATH` applies an AX.25 digipeater path
(`CALL[:SSID][,...]`, repeatable) to every transmitted NET/ROM frame and
NODES broadcast, and `--neighbour-path CALL=PATH` overrides it for unicast
traffic to one neighbour (and causes a separate NODES copy to be sent via
that path); `--route NODE:NEXT_HOP[:QUALITY]` installs a static route
(static routes are never aged out by NODES broadcasts).  `--nodes-interval`
is in minutes (0 disables broadcasts), `--ttl` sets the originated TTL,
`--no-accept` refuses incoming circuits, `--spy` requests a BPQ "spy"
connection when originating, `--compress` offers/accepts BPQ L4 compression,
and `--window`, `--paclen`, `--retry`, `--t1`, `--t2`, `--t4` tune the
transport circuit.

The node also implements IP-over-NET/ROM (protocol extension 0x0C):
`NetRomNode::send_ip` encapsulates a raw IP packet, the `live netrom`
console injects one with `ip NODE HEX`, and an incoming packet with circuit
index/id 0x0C and opcode 0 surfaces as `NetRomNodeEvent::IpPacket` (or is
forwarded like any other NET/ROM packet).
A transport circuit that times out through a neighbour counts as a link
failure; each of the first two consecutive failures lowers every route
through that neighbour by 64 quality points so a standby route can take
over, the third removes those routes, and a successful circuit (or a fresh
NODES broadcast from the neighbour) clears the failure count and restores
the advertised quality.  `note_link_failure`/`note_link_success` are public
so an external link manager can report AX.25 failures directly, and the
`routes` console command shows a penalized route as `qN (base M)`.

The BPQ parameter extension to the connect handshake is implemented.
`NetRomFrame::conn_bpq_params` reads the 12-bit T1 from a CONNREQ (bits
12-15 are reserved), the bit-14 L4-compression request and the optional
18th `Z` spy byte; `connack_bpq_params` reads the extended CONNACK TTL and
compression-accepted bit.  `Circuit::from_connreq` adopts a peer T1 of
1-300 s, and a BPQ peer gets an extended CONNACK carrying this node's TTL.
`NetRomFrame::connreq_ext` and `set_connack_bpq` build the extended form.

BPQ L4 compression is implemented in `src/netrom_compress.rs`.  When both
ends negotiate it, each INFO frame with the `NR_COMP_FLAG` bit (`0x10`)
carries a fragment of a standard zlib stream (the same format LinBPQ's
`L2Compressit` produces); `MORE` separates fragments of one block.  Blocks
that do not shrink are sent uncompressed, and expansion is capped at 8192
bytes per block as in BPQ.  `NetRomNode` enables it with
`CircuitConfig::compress`, and `live netrom --compress` turns it on.

### Hardware-free audio loopback

`src/loopback.rs` wires two complete stations together through the real
transmit and receive DSP, so the whole stack can be tested without a radio:

```
AgwService A -> AX.25 link -> HDLC/AFSK modulator -> audio
                                                        |
AgwService B <- AX.25 link <- streaming demodulator ---/
```

Frames queued by either service are rendered with the same
`tx::build_transmission_baud` path as `live agw`, decoded by the production
`LiveDecoder` (the `live capture` receiver), and delivered to the peer's link
layer and AGW service.  Setting `LoopbackConfig::params.baud = 9600.0`
switches the whole session to G3RUH; flushing the receiver after each
transmission keeps the simulated handshake prompt.  The simulated channel is half duplex and serialises
transmissions in round-robin order, so no sound card, PTT line, socket or
radio is involved.  It supports configurable sample rate, TXDELAY/TXTAIL,
gain, deterministic noise, dropped transmissions (for T1 retry tests) and
optional self-echo (to check that a station suppresses its own
transmissions).  Simulated time advances by the exact number of samples
processed, so results are deterministic.

The integration tests in `tests/audio_agw_loopback.rs` run a full v2.2
connected session (connect, data both ways, disconnect), a v2.0/modulo-8
session, a raw UI with monitor and self-echo suppression, a connect that
recovers after a lost SABME, and a session over a quiet noisy channel:

```sh
cargo test --release --test audio_agw_loopback
```

## How it works

```
audio -> AFSK detector -> NRZI -> HDLC deframer -> CRC/repair
      -> AX.25 parse -> multi-hypothesis merge -> output
```

- **Discriminator detector** (`afsk.rs`): mixes to complex baseband and uses
  the phase difference as instantaneous frequency, so it is immune to
  mark/space amplitude imbalance. Multiple timing phases run in parallel, and
  an optional Dire Wolf-style DPLL tracks baud offsets and drift.
- **Envelope detector** (`afsk_mag.rs`): per-tone envelopes with a nine-value
  space-gain bank, adaptive gain, per-bit gain combining, inverse high-shelf
  de-emphasis compensation, RRC and frequency-offset variants.
- **A+ detector** (`afsk_aplus.rs`): a port of Dire Wolf's A+ front-end —
  real band-pass prefilter, mark/space mixers, RRC envelopes, nine space
  gains and a DPLL per stream.  Included as `aplus_rrc` with RRC alpha 0.1,
  span 2.5 and decimation 2; it is the most sensitive branch on weak,
  de-emphasized audio.
- **Ensemble** (`modem.rs`): about 23 branches including a 1192–1195 baud
  bank; duplicates are merged with a sliding time window.
- **Repair** (`fec.rs`): exhaustive 1–2-bit CRC search using CRC linearity,
  adjacent-pair (4-bit) search matching the NRZI error model, and FCS-only
  repair, including a combined data-pair + FCS fix. Repairs must parse as
  strict AX.25, be reproducible across timing phases, have known digipeaters
  (standard APRS aliases are always accepted), and satisfy protocol checks
  (including NMEA checksums, the NMEA character set, and a per-application
  APRS data-type whitelist) before they are reported. A widened soft-
  reliability search is used only for candidates reproduced by many timing
  phases and two detector families, and only for header bits, so it cannot
  invent payload text; this recovers the weakest W6OFR Mic-E frames. NMEA
  sentences additionally permit a non-adjacent two-bit repair (their sentence
  checksum independently validates it) and need only two confirming phases,
  which recovers KF6KED's GGA frame on de-emphasized audio. Header-only
  one- and four-bit repairs may also be accepted from fewer phases because
  they cannot alter the payload; repaired I-frames and truncated-body
  variants are rejected.
- **Indel repair** (`hdlc.rs`): when de-stuffed content is one bit off a byte
  boundary (an HDLC slip), try deleting the extra bit or inserting the missing
  one at a low-confidence position.  A repair must pass the FCS and strict
  AX.25 plausibility; it is on by default and recovers one more Track 2
  `-F 3` event without false positives.
- **Link layer** (`link.rs`, `station.rs`): AX.25 v2.2 connected mode —
  SABM/SABME/UA/DM/FRMR, I frames with modulo-8 or modulo-128 numbering,
  RR/RNR/REJ/SREJ, sliding window, delayed acks, T1/T2/T3 and N2 retries,
  and the v2.2→v2.0 fallback when a peer rejects extended mode.  The station
  router accepts incoming connects for registered callsigns, answers stray
  connected-mode frames with DM, and exposes UI traffic to the raw/monitor
  interfaces.
- **Network TNCs** (`kiss.rs`, `agw.rs`, `agw_service.rs`, `net.rs`): KISS
  framing and parameters, AGWPE message framing and the server-side protocol
  mapping, plus threaded TCP accept/read/write plumbing shared by both.
- **NET/ROM** (`netrom.rs`, `netrom_circuit.rs`, `netrom_node.rs`): the
  NET/ROM layer-3 packet header and NODES broadcast codec, route table with
  quality scaling, obsolescence and static routes, a transport circuit state
  machine (CONNREQ/CONNACK, INFO/INFOACK, MORE fragmentation, choke, T1/T2/T4,
  N2), and a node that accepts, originates, forwards and advertises circuits.
  The wire format follows Linux's NET/ROM implementation and `ax25-tools`.
- **Loopback harness** (`loopback.rs`): an in-process, deterministic audio
  channel between two AGW services.  It uses the production modulator and
  streaming receiver, so connected-mode link and AGW behaviour can be tested
  end-to-end without hardware.

## Benchmark versus Dire Wolf

Measured on the WA8LMF TNC Test CD v2.0 against Dire Wolf 1.8.2 `atest`,
matching exact (source, destination, information) within 0.4 s. “Events”
count every transmission/digipeated copy; “unique packets” is the useful
recall number.

| Track | Dire Wolf A+ | Dire Wolf A+ `-F 3` | Ours clean | Ours repair | Unique A+ packets decoded |
|---|---:|---:|---:|---:|---:|
| 1 — flat off-air, 25.8 min | 1014 | 1035 | 1026 | **1040** | **1014/1014** |
| 2 — de-emphasized off-air, 25.8 min | 1000 | 1020 | **1019** | **1034** | **1000/1000** |
| 3 — 100 identical bursts | 100 | 100 | 100 | 100 | 100/100 (byte-identical) |
| 4 — drive test, 10 min | 107 | 111 | 109 | **111** | **107/107** |

- Every Dire Wolf A+ event is matched on every track in repair mode, and
  every A+ packet is decoded somewhere in each recording.
- The only A+ event not matched in clean mode on Track 2 is
  `AE6MP-0>SS5URV-2` at t≈809.4 (clean decodes the same packet 0.63 s later,
  outside the 0.4 s match window; repair mode decodes it at t≈809.41 and
  matches all 1000 A+ events).
- Against A+ `-F 3`, every *valid* reference packet is now decoded.  The
  former `KE6KED` gap was a Dire Wolf reference error: the station is
  **KF6KED**, and its true `$GPRMC,014902,…,013.4,E*6B` sentence is now
  decoded on both twin tracks; Dire Wolf's Track 2 `-F 3` had corrupted the
  callsign, coordinates and information field.  The one remaining
  `-F 3`-only frame (WD6V on Track 1) is also a Dire Wolf false repair — it
  corrupts the destination to `WB6IAR` and garbles the position/information
  bytes.
- **Track 2 is not a real de-emphasis recording.**  The CD generated it from
  Track 1 with Adobe Audition's buggy Graphic EQ: about -12 dB/octave (not the
  nominal -6) plus a -50 dB notch at 3.1 kHz.  We measured this from the audio
  with `scripts/check_track2_eq.py`.  Track 2 is therefore a robustness stress
  test for that EQ artifact; the deep inverse-shelf branches are tuned to it,
  and Track 1 is the more faithful demodulator benchmark.  See "Benchmarks and reference methodology" in `STATUS.md`.
- The flat and de-emphasized tracks are the same recording, so the benchmark
  cross-checks them.  Both tracks now decode the **identical packet set**
  (474 unique packets each), and `--check` enforces that symmetry.  The last
  gap, WA6LAW-14, closed with a header-only four-bit repair (its errors are
  confined to the digipeater path and PID).
- Packets beyond the combined `-F 3` references (including the twin's):
  three on each of Tracks 1 and 2 — two A+-only frames (`AE6MP` at t≈306
  and `N6EDL-2` at t≈950) plus a `KD6VLP` Mic-E at t≈446 — and none on
  Tracks 3 and 4.  All are plausible APRS frames, decoded on both twins.
- Track 2 decodes in roughly 25 s (≈60× realtime); `atest` takes about 15 s on
  the same file.

Reproduce (requires the test CD, `ffmpeg` and a Dire Wolf build):

```sh
python3 scripts/benchmark.py --track 1 --check
python3 scripts/benchmark.py --track 2 --check --run-bench
python3 scripts/benchmark.py --track 3 --check
python3 scripts/benchmark.py --track 4 --check
python3 scripts/benchmark.py --cal-tones   # zero false frames on tracks 05-07
```

The script converts the FLAC, caches `atest` A+ and A+ `-F 3` references under
`target/benchmark/`, decodes both modes, and fails below the recorded recall
floors. Paths can be overridden with `--audio`, `--atest` and `--workdir`;
`--skip-reference` skips Dire Wolf entirely.

One command reproduces every claim:

```sh
scripts/check_all.sh              # tests + G3RUH round trip + Track 2 gate + cal tones
scripts/check_all.sh --offair     # also fetch and check the off-air DV fixtures
scripts/dw9600_check.sh [DIR]     # G3RUH interoperability with Dire Wolf (gen_packets/atest)
```

## Tests

Run `cargo test --release`. The suite covers:

- unit tests for CRC, HDLC, AX.25 parsing, FEC, both demodulators and
  soft-combining alignment;
- CSMA p-persistence/carrier-sense, PTT back-ends, DCD (fixed and adaptive),
  WAV recording, TX timing and streaming live decode of generated audio;
- AX.25 connected-mode link state machine, KISS and AGWPE framing, AGW
  service mapping, and a full connected session between two AGW servers over
  real TCP sockets;
- AX.25 v2.2 XID parameter negotiation, multi-SREJ, AGWPE heard-list and
  monitor descriptors, IP-over-NET/ROM encapsulation, the BPQ extended
  connect parameters and zlib L4 compression (including a full compressed
  session through the audio chain), and route removal after repeated link
  failures;
- full AGW connected-mode sessions over the **real audio DSP** via the
  loopback harness (v2.2 and v2.0, both data directions, raw UI/monitor with
  self-echo suppression, and T1 recovery after a dropped transmission);
- combined-daemon TOML parsing and validation, including the shipped example
  config, defaults, unknown-key rejection and the `--example` / `--check`
  CLI;
- NET/ROM packet/NODES codec, route learning/aging/forwarding, circuit setup,
  fragmentation, retries, choke and an audio-level NET/ROM connect/data/ack
  loopback through the real modulator and decoder;
- end-to-end synthetic decode with noise and de-emphasis;
- an opt-in **off-air** multimode check: `scripts/offair_check.py` fetches
  pinned dsd-neo IQ fixtures (never vendored), converts them to
  discriminator audio, and validates DMR (both TDMA slots), M17 (LSF and
  voice stream), NXDN at both rates (VCALL and SACCH/RAN from a
  PN95-scrambled 9600 bit/s control channel, and 4800 bit/s voice with
  correct frame times), P25 Phase 1 (HDU/LDU1/LDU2 with source/talkgroup),
  P25 Phase 2 (S-ISCH sync, DUID and ISCH rotation from a TDMA control
  channel), dPMR (Communications_Start headers and voice CCHs) and
  System Fusion (communications frames) against real air; `--voice`
  additionally synthesizes the DMR, M17, NXDN, P25 and Fusion speech and
  checks the resulting 8 kHz WAVs; `cargo test --test offair -- --ignored`
  runs the same assertions through the library;
- optional real-audio golden slices for Tracks 1, 2 and 4 (not
  redistributed; see `tests/data/README.md`);
- noise-only tests that require zero frames even with repair enabled;
- transmit→decode loopbacks at nominal and 1185/1191 baud;
- stdin streaming tests.

## Limitations

- `decode --baud 9600` (file or `--stdin`), `modulate --mode g3ruh`,
  `g3ruh decode --stdin` and `--baud 9600` on every live command (`capture`,
  `send`, `serve`, `kiss`, `agw`, `netrom`, daemon `[transmit] baud`)
  handle 9600-baud G3RUH for both receive and transmit, as does the library
  module.  The 1200-baud file-decoder multi-hypothesis ensemble remains
  AFSK-only; other protocols are handled by the receive-only `multimode`
  decoders rather than the AX.25 ensemble.
- Live audio supports ALSA devices (including the ALSA `pulse`/`pipewire`
  PCMs); there is no native JACK back-end. Carrier sense is audio-energy DCD,
  not a hardware squelch/CTS line.
- The connected-mode link implements AX.25 v2.0/v2.2 link setup, I/S/U
  frames, windowing and timers, opt-in XID parameter negotiation
  (window/N1/N2/T1/modulo/SREJ), multi-SREJ, and AGWPE heard-list (`H`) and
  monitor-descriptor replies.
- NET/ROM implements the standard L3/L4 circuit protocol, NODES routing,
  IP-over-NET/ROM (protocol extension 0x0C), the BPQ extended connect
  parameters and BPQ L4 zlib compression.  Routes are aged by NODES
  broadcasts; link-layer failures are
  not currently fed back automatically from AX.25.  NET/ROM traffic uses a
  global AX.25 digipeater path (`live netrom --digipeater`), with optional
  per-neighbour overrides (`--neighbour-path`).  One NODES copy is sent per
  distinct neighbour path, so neighbours behind different digis each hear
  the broadcast.
- P25 Phase 2 decodes S-ISCH sync, per-slot DUID and ISCH, derives the
  superframe offset, and decodes FACCH/SACCH/LCCH MAC PDUs.  The
  WACN/SYSID/NAC scrambler seed is recovered automatically from the ACCH
  parity (or supplied with `--p25-seed`), and 4V/2V AMBE+2 voice bursts are
  deinterleaved and synthesized (18 frames per slot per superframe).
- Serial PTT is validated by unit tests and an opt-in real-port test; Linux
  pseudo-terminals do not implement `TIOCMBIS`, so a real USB-serial adapter
  or radio is required for the final field check.
- PTT support is serial RTS/DTR, CM108/CM119 hidraw GPIO, or a user command;
  CAT PTT is not built in (use `--ptt-on-command` with `rigctl`).  The CM108
  report format is unit-tested but has not been exercised on real hardware.
- Repair is heuristic. The validation gates make false positives rare on the
  tested recordings, but they are not a proof.  The general parser accepts
  address SSID octets whose reserved bits 5–6 are clear (seen on some older
  off-air TNCs); repaired frames still require the canonical `0x60` bits.
- The only packet still absent versus Dire Wolf A+ `-F 3` is that mode's own
  false repair (Track 1's WD6V frame with destination corrupted to `WB6IAR`),
  not a genuine reference packet.  The former KF6KED miss is decoded.
- Benchmark numbers are specific to these recordings and this matching
  methodology, not a general claim against Dire Wolf.

## License and attribution

`wavecore` is free software licensed under the **GNU General Public License,
version 3 or later** (`GPL-3.0-or-later`); see [`LICENSE`](LICENSE). Files
explicitly marked `LGPL-2.1-or-later` (notably the Codec 2/FreeDV COHPSK and
700D ports) remain under the GNU Lesser General Public License v2.1 or later
([`LICENSE.LGPL-2.1`](LICENSE.LGPL-2.1)). Upstream projects, ports, generated
tables, optional runtime libraries, test references and their licences are
credited in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md). If you
redistribute modified sources, retain those notices and the applicable
licence texts.

## Legal and regulatory notice

Amateur-radio transmission and reception are subject to local regulations and
licensing; users are responsible for compliance. Digital-voice codecs and
trunked-radio protocols may be subject to patents or other rights in some
jurisdictions; this project grants no patent rights and provides no legal
advice. Optional codec libraries (mbelib, libfdk-aac, etc.) are not bundled;
review their licences and patent terms before use. Encrypted traffic is not
decrypted by these decoders. This software is provided **as is**, without
warranty; see the licence for details.
