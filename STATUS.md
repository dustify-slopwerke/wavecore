# wavecore — engineering notes

`README.md` is the user-facing guide and command reference. This file records
the durable engineering contracts, measurements, design decisions and
limitations behind the implementation: information useful when changing or
verifying the library, not a changelog. For build prerequisites, usage and
licence/attribution details see [`README.md`](README.md) and
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

## Architecture and module contracts

### AX.25 receive chain

```
audio -> detector ensemble -> NRZI -> HDLC deframer -> CRC/repair
      -> AX.25 parse -> hypothesis merge -> text/JSON output
```

- **Detector families** (`afsk.rs`, `afsk_mag.rs`, `afsk_aplus.rs`):
  discriminator (phase-difference, amplitude-imbalance immune), envelope
  (per-tone envelopes, space-gain bank, adaptive gain, inverse-shelf
  variants, RRC/frequency-offset variants) and A+ (`aplus_rrc`: real
  band-pass prefilter, mark/space mixers, RRC envelopes, nine space gains,
  per-stream DPLL; RRC alpha 0.1, span 2.5, decimation 2).
- **Ensemble** (`modem.rs`): about 23 branches including a 1192–1195 baud
  bank. Branches are assigned round-robin to worker threads and merged in
  deterministic order. Pruning must be evaluated against the **repair-mode**
  packet set, not clean-only: `foff*` branches have no exclusive clean
  payloads but supply candidates for WA6LAW's flat-track four-bit repair.
- **FEC and repair** (`fec.rs`): exhaustive 1–2-bit CRC search using CRC
  linearity, adjacent-pair (4-bit) search matching the NRZI error model,
  FCS-only repair, and a combined data-pair + FCS fix.
- **HDLC deframer** (`hdlc.rs`): bit de-stuffing, FCS check, and one-bit
  indel repair. A slip candidate is considered only when de-stuffed length
  is 1 or 7 mod 8; at most 32 deletions and 128 insertions are tried, and
  the edited position must be at most 75% of the frame's median confidence.
  Repairs must still pass FCS and strict AX.25 plausibility.
- **Parser** (`ax25.rs`): general parsing accepts address SSID octets whose
  reserved bits 5–6 are clear (present in real off-air K6TZ/N6EX and
  Dire Wolf traffic). Repaired frames still require canonical `0x60` SSID
  bits through `is_plausible_corrected`.
- **Output contract**: `decode` reports source, destination, path,
  control/PID, information text/hex, raw frame, CRC/repair status, winning
  hypothesis and confidence statistics. APRS UI frames also carry
  `aprs_kind`, `aprs_summary` and a structured `aprs` object.

### Link layer, TNCs and network routing

- **Clock-free link state machine** (`link.rs`, `station.rs`): every entry
  point takes a monotonic `now: Duration` and returns outgoing frames as
  events. Defaults are AX.25 v2.2: modulo 128, window 32, paclen 256, N2 10,
  T1 3 s, T2 1 s, T3 300 s. A v2.2 connect sends SABME; FRMR, DM or three
  unanswered attempts fall back to SABM/modulo 8. FRMR in a connected state
  resets and re-establishes in v2.0.
- **Modulus ambiguity**: the wire format cannot distinguish a modulo-128 I/S
  frame from a modulo-8 one without link context. `ParsedFrame` interprets
  both; the station identifies the link first and re-parses with the
  negotiated modulus. The monitor parser keeps modulo-8 interpretation but
  never discards extended frames.
- **Link invariants**: DM reverses addresses; REJ only names outstanding
  frames; RR/RNR respect busy state; delayed ACK sets the response bit;
  in-order I frames do not extend T2; out-of-window frames are discarded;
  T1/T3 final responses are sent only with an outstanding enquiry; duplicate
  ACKs do not reset N2/T1. XID negotiation is opt-in
  (`LinkConfig::negotiate_xid` / `live agw --xid`) and only switches modulus
  when V(S), V(A) and V(R) are all zero.
- **KISS** (`kiss.rs`): transparent; the host runs AX.25. A dangling `FESC`
  is dropped, and `MAX_KISS_FRAME` is enforced on the escaped payload.
  Received copies of frames transmitted in the last 10 s are suppressed so a
  receiver hearing the station's own signal cannot create a host-side loop.
- **AGWPE** (`agw.rs`, `agw_service.rs`): server owns the AX.25 link.
  Clients register callsigns exclusively, connect/disconnect, send
  connected/unproto/raw data and request the heard list (`H`, text plus
  first/last SYSTEMTIME per station). Monitor payloads are textual: the
  binary port nibble appears only on raw `K` frames. U/I/S/T monitor
  classification labels the control type.
- **NET/ROM wire format** (`netrom.rs`, `netrom_circuit.rs`,
  `netrom_node.rs`): follows Linux's NET/ROM stack and `ax25-tools` NODES
  format in AX.25 UI PID `0xCF`.

```text
Packet:  src(7) dst(7,E) ttl(1) circuit(2) ns/nr-or-peer(2)
         opcode-low-nibble | CHOKE/NAK/MORE high nibble(1) payload
NODES:   0xFF, mnemonic(6), entries: node(7) mnemonic(6)
         best-neighbour(7) quality(1)             (21-byte entries)
```

  Opcodes: CONNREQ 1, CONNACK 2, DISCREQ 3, DISCACK 4, INFO 5, INFOACK 6,
  RESET 7. Circuit defaults: window 4, T1 120 s, T2 5 s, T4 180 s, N2 3;
  MORE fragments payloads above 236 bytes. Routes scale advertised quality
  by neighbour link quality, keep the best three routes per node, age routes
  absent from NODES by obsolescence count 6, and never age static routes.
  Forwarding decrements TTL and drops at 1; NODES broadcasts cap at 11
  entries to fit one AX.25 information field (default interval 30 min,
  0 disables). Split-horizon, circuit source/destination matching and
  NAK-only-for-unacked-data rules are enforced.
- **IP-over-NET/ROM**: extension `0x0C` is recognised only when both circuit
  index and id are `0x0C` and opcode is `NR_PROTOEXT`; local packets surface
  as `NetRomNodeEvent::IpPacket`, remote ones are forwarded by the route
  table.
- **BPQ extensions**: CONNREQ carries a 12-bit T1 (bits 12–15 reserved), a
  bit-14 L4-compression request and optional 18th `Z` spy byte; extended
  CONNACK carries TTL and compression-accepted bits. L4 compression uses
  standard zlib streams with `NR_COMP_FLAG` `0x10`, MORE-joined fragments,
  8192-byte expansion cap and fallback to uncompressed when a block does not
  shrink.
- **Route failure feedback**: each route keeps its advertised
  `base_quality`. Every circuit timeout lowers routes through that neighbour
  by 64 for the first two consecutive failures so a standby route wins; the
  third removes them. A success or fresh NODES broadcast clears the count and
  restores quality. `note_link_failure`/`note_link_success` expose this to
  external link managers.
- **APRS/daemon** (`aprs.rs`, `digipeater.rs`, `beacon.rs`, `aprs_is.rs`,
  `daemon.rs`): APRS-IS connects with 5 s timeout, 100 ms read timeout,
  60 s keepalive and exponential 2–60 s reconnect backoff; the queue is
  bounded (256 lines) and deduplication is bounded at 4096 entries.
  Uploader loop prevention: never re-upload TCPIP-path frames, skip own
  source/echo, and gate IS→RF messages only to recently heard stations while
  remembering RF-heard bodies. Digipeater matching checks the first unused
  slot, aliases and WIDEn-N (with 8-address limit and preempt-trace option);
  duplicate suppression keys on source/destination/control/PID/information.
  Beacon coordinate formatting rounds to hundredths of a minute before
  carrying into degrees. A daemon with no transmitting feature does not open
  a transmit device or PTT backend; a multimode-only daemon skips AX.25
  decoding.

### Multimode and digital voice

- Shared baseband helpers live in `bits.rs`, `dv/demod.rs` and `dv/fec.rs`
  (K=3/K=5 Viterbi with erasures, Golay(24,12), Hamming, BCH(31,21),
  CRC-16 variants). Baseband pager/DV decoders do **not** DC-block: a 2 Hz
  high-pass distorted long symbol runs and broke FLEX 4-level; percentile
  k-means level fitting already handles DC offset.
- Symbol-timing phase repeats merge when mode, frame type and start time
  agree within 5 ms (shorter than any real repeat, including D-STAR's 20 ms
  frames). The richest decode wins: valid first, then most populated
  metadata fields, then longest payload.
- Live/stream decoding carries state across sliding windows
  (`dv::DvState`, FLEX state): D-STAR headers unlock later DV data, P25
  IDEN_UP and DMR MBC/LCN tables resolve later grants, FLEX group enrolment
  and fragments persist, and M17 keeps LSF/LICH/packet/META state. Window
  defaults: 3 s / 1 s hop; ACARS hold default 8 s, and ACARS hold timeouts
  are evaluated even on squelch-skipped windows. DV overlap dedupe windows:
  8 ms D-STAR, 15 ms M17, 20 ms DMR, 35 ms NXDN, 40 ms Fusion, 50 ms P25
  (5 ms for voice frames), each shorter than that mode's frame spacing.
- POCSAG phase jobs are split across cores and merged deterministically in
  job order (about 6× faster on 16 cores); selecting a known POCSAG baud
  cuts live CPU about 3×.
- **4FSK/DV invariants**: inverted polarity flips the dibit's sign bit
  (`^2`), not its low bit. Frame timestamps divide bit position by the bit
  rate, not symbol rate. `fit_levels` initialises centres across the
  1st–99th percentile range, not min/max, so silence/transients cannot drag
  levels. P25 near-zero IQ silence is treated as zero below 2 counts to
  avoid `atan2` noise spikes dominating level fit.
- **Short-sync gating**: M17 stream/packet modes require a preceding valid
  LSF; NXDN requires LICH plus SACCH/FACCH CRC; D-STAR DV data requires a
  valid header. These gates keep ordinary AX.25 audio at zero DV frames.
- **P25 Phase 2**: S-ISCH soft correlation threshold 0.9, at least two
  ISCHs per window, superframe position derived from channel/location
  pairs, RS(63,35) acceptance radius `2*errors + erasures <= 28`, seed
  recovery accepted only after RS/CRC validation. Inbound/vendor/foreign
  messages are metadata-only: they never create grants or resolved
  frequencies.
- **NXDN**: PN95 scrambles the 182 dibits after frame sync (seed 228);
  decoder tries descended and raw bodies. 9600 bit/s (4800 symbols/s) and
  4800 bit/s (2400 symbols/s) both supported; 4800 uses a second slicer.
- **YSF/System Fusion**: FICH/header CCITT-16 CRC is transmitted MSB
  first; all DCH (including full-rate CSD3) is PN95-whitened before
  decoding.
- **FLEX**: data start is `(sync_pos + 112) * 1600-samples + 25 ms`,
  independent of slicer phase (symbol boundaries are transmitter-fixed).
  FLEX symbol polarity maps 0xA to a decimal point and interior 0xC to a
  space; page/capcode handling uses `u64` for long addresses. Complete
  alphanumeric pages reserve the low 7 bits of the first content word for
  the signature.
- **DMR**: burst extraction starts at `sync_pos - 108` bits; BPTC ignores
  the sync/status region. Before a colour code is learned, a near-sync voice
  burst needs a pristine middle sync, a genuine 4800-symbol/s stream or three
  middle errors plus error-free EMB (dPMR/NXDN 4800 audio produces zero DMR
  frames). MBC appends a 72-bit block; Q(R)(16,7) count covers 16 bits.
- **D-STAR**: header scrambler is LSB-first; slow-header recovery is kept
  separate from fast-header state; NMEA parsing requires finite values.
  Header CRC is CRC-16/X.25 (reflected `0x8408`, init/xorout `0xFFFF`, low
  byte transmitted first).
- **M17**: LSF TYPE reports data type, encryption subtype, CAN, signature
  and reserved combinations; `TextAssembler` resets between messages; GNSS
  bearing is valid only when its validity bit (`0x01`) is set; BERT uses
  PRBS9 lock/resync. M17 packet AX.25 payloads reuse the project AX.25
  parser.
- **SSTV**: shared encoder/decoder supports standard, extended 16-bit and
  narrow 24-bit VIS; manual mode/offset skips VIS; auto-calibration and
  slant correction; partial pictures after missed syncs. Robot24 uses 6 ms
  sync geometry; PD50 uses `lines_per_sync = 2`; FSK callsign ID start bit
  and checksum handling are validated. Weak-signal leader/sync debounce is
  required for reliable decode down to ~8 dB target SNR (5.9 dB measured
  in-channel).
- **TETRA / PACTOR / FreeDV**: TETRA has downlink and uplink
  (`new_uplink`/`set_uplink`/`set_cell`) NUB/SCH-F/SCH-HU bursts, SNDCP
  U-plane fields and D-SDS-DATA 11-bit length at bit 94. `PactorSession`
  (shared with SDR Studio) tracks control alternation, CS3/CS4, sequence
  numbers and link state; PACTOR constructor validates configuration rather
  than panicking. FreeDV 700C/700D include public modulators with
  round-trip tests.
- **Decoder conformance details worth keeping**: AIS FI groups 11/21/31 and
  exact-bit HDLC framing; ADS-B TC19/20–22/Type31 and 120 µs skip; DSC
  EOS/ECC lookahead and multi-phasing; SAME NaN rate guard, 268-character
  header cap and prefix dedupe; APT sync template/gap anchoring; same
  symbol-timing rules for APT/NAVTEX/SITOR/FMT/Hell/FSQ/IFKP; ACARS
  differential MSK phase recurrence and CRC over bytes after SOH.

### Live audio, streaming and loopback

- `live` uses cpal/ALSA. Capture starts with a bounded 64-block callback
  queue; overflowing blocks are counted as drops rather than blocking the
  audio callback. Device data is resampled from the actual negotiated rate.
- **DCD/CSMA**: carrier sense is an adaptive audio-energy tracker: 0.3 s
  downward / 15 s upward time constant, 6 dB threshold, 100 ms hang. It is
  asymmetric deliberately; a symmetric tracker chatters or misses bursts.
  CSMA is p-persistent with expected access delay 1/p and requires the
  channel to be idle between rounds.
- **PTT**: serial RTS/DTR termios opens raw with `CLOCAL`, no `HUPCL`, and
  unkeys on drop; CM108/CM119 hidraw GPIO and command PTT also unkey on drop;
  with no PTT backend the transmit path is VOX/no-op. Serial DTR/RTS cannot
  be field-tested on a Linux pseudo-terminal (`TIOCMBIS` unsupported).
- **Streaming** (`decode --stdin`, `multimode --stream`, `G3ruhStreamDemod`)
  uses real-time chunks (16 KB) with a reduced ensemble, one-shot software
  repair where applicable, and sliding-window dedupe. G3RUH streams use
  one-second windows with 50% overlap and five-second duplicate history.
- **Loopback harness** (`loopback.rs`, `tests/audio_agw_loopback.rs`)
  connects two AGW services through the real `tx::build_transmission_baud`
  modulator and `LiveDecoder` DSP. It deliberately does not model sound-card
  timing, CSMA, DCD or PTT; it supports deterministic gain/noise/drop/
  self-echo and simulated time by sample count. Setting baud 9600 switches
  the whole session to G3RUH.

## Timing recovery

- Fixed-grid timing runs multiple phases in parallel; the optional
  Dire Wolf-style DPLL tracks baud offset/drift. DPLL `nudge_pll` inertia is
  0.50/0.74 and the first 32 transitions are handled specially; sampling is
  instantaneous at mid-bit.
- A confirmed timing nudge must be applied **retroactively** at the crossing;
  nudging only at confirmation destroys lock.
- Fixed timing and DPLL branches are complementary. Per-gain DPLL with a
  debounced transition detector is opt-in (`MagConfig::dpll_per_gain`,
  `pll_debounce`, `bench --dpll-per-gain --pll-debounce N`): with other
  detector families disabled Track 2 yielded fixed 790 unique payloads,
  shared DPLL 790, per-gain 801, per-gain+debounce 812, six-cutoff sweep
  819, but the production ensemble did not improve (clean matched stayed
  999 and one variant disturbed repair/twin symmetry). Default hypotheses
  remain the fixed grid plus production DPLL.

## Repair and validation gates

Repairs are layered and must satisfy protocol plausibility before a frame is
reported:

- **Clean-copy/shadow check**: a repaired body matches a clean copy or has
  very low soft energy; shadow rejection includes indel/length-shift
  alignment up to 16 bytes. Truncated-body and repaired I-frame variants
  are rejected.
- **Address/path plausibility**: known digipeaters or standard APRS aliases
  (always accepted for standard aliases); repaired frames require canonical
  SSID reserved bits `0x60`; digit-leading repaired callsigns and plausible
  payload rules apply.
- **Protocol checks**: NMEA checksum and character set; printable first
  byte; per-application APRS data-type whitelist. CRC-valid frames with an
  explicitly wrong NMEA checksum are rejected unless
  `--allow-bad-checksums` is requested.
- **Multi-phase confirmation**: usually require repairs reproduced by three
  timing phases or two detector families. Two-phase exception is allowed for
  NMEA sentences because their checksum independently validates the repair.
- **Header-only exceptions**: one- and four-bit repairs confined to header
  bits may be accepted from fewer phases and wider reliability bounds because
  they cannot alter payload text. The 4-bit per-pair gate is
  1.2×/0.65× median; single-phase 4-bit repairs require every flipped bit in
  the header.
- **Widened reliability gate**: a 2.5× soft-reliability search is limited to
  header bits and requires four phases and two detector families (recovers
  W6OFR Mic-E frames; cannot invent payload text).
- **Indel repair**: see `hdlc.rs` bounds above; on by default, recovers one
  Track 2 `-F3` event (AE6MP at t=622.68) with zero losses/false positives on
  Tracks 1–4 and calibration tones.
- **Calibration gate**: tracks 05–07 produce zero frames even with `--fix 4`.

## Benchmarks and reference methodology

Measured on the WA8LMF TNC Test CD v2.0 against Dire Wolf 1.8.2 `atest`,
matching exact `(source, destination, information)` within 0.4 s. “Events”
count every transmission/digipeated copy; “unique packets” is the recall
measure.

| Track | DW A+ | DW A+ `-F3` | Ours clean | Ours repair | Unique A+ packets |
|---|---:|---:|---:|---:|---:|
| 1 — flat off-air, 25.8 min | 1014 | 1035 | 1026 | **1040** | **1014/1014** |
| 2 — de-emphasized off-air, 25.8 min | 1000 | 1020 | **1019** | **1034** | **1000/1000** |
| 3 — 100 identical bursts | 100 | 100 | 100 | 100 | 100/100 |
| 4 — drive test, 10 min | 107 | 111 | 109 | **111** | **107/107** |

- Track 2 repair: 1034 events, 1000 matched, 0 missing, 33 extras, 0
  unvalidated packets; twins decode the identical 474-unique-packet set
  (enforced by `--check`). Track 1 repair is 1040 events, 1014/1014.
- **Method notes**: `atest` cannot read FLAC or WAV files with a LIST chunk;
  benchmark scripts convert metadata-free audio to WAV with `ffmpeg`. `-F 2`
  and `-F 3` are independent validators; event matching is 0.4 s and distinct
  from unique-packet recall. The two twin tracks are the same recording
  processed differently and are **not** independent evidence. Calibration
  tracks 05–07 must yield zero frames.
- **Named reference details**: Track 2's famous KF6KED gap was a Dire Wolf
  reference error (`KE6KED` corruption); our decoder recovers the true KF6KED
  `$GPRMC,014902,…,013.4,E*6B`. The one remaining `-F3`-only Track 1 frame
  (WD6V, destination corrupted to `WB6IAR`) is also a Dire Wolf false repair.
  Tracks 1/2 additionally decode plausible A+-only/extra frames (AE6MP at
  t≈306, N6EDL-2 at t≈950, KD6VLP Mic-E at t≈446), all mirrored on both
  twins.
- **Track 2 is an artificial EQ stress test**: measured about −12.2 dB/octave
  from 300–2000 Hz, a −50 dB notch at 3130 Hz and −25.8 dB at 2200 Hz
  (Adobe Audition Graphic EQ artifact). Deep inverse-shelf branches are tuned
  to this artifact, not general de-emphasis; Track 1 is the more faithful
  demodulator benchmark.
- **Symbol rate**: 1190–1195 baud discovery matters because fixed grids drift;
  the production bank keeps 1192–1195 baud variants. Frequencies and levels
  should be measured from off-air recordings rather than inferred from
  nominal TNC settings. Round-robin assignment plus deterministic merging is
  required; HashMap iteration order caused jitter. Fuzzy flag detection
  destroyed recall and is not used. Discriminator branches need full FSK
  sidebands; N6EDL-2 needs deep shelf plus RRC at decimation 2.
- **Soft combining is closed as no-ship**: gate-faithful held-out testing
  (two windows, three seeds, production precision gates) gave zero new
  packets on Track 1 and at most +1 on Track 2, below threshold. Research
  tools `src/combine.rs` and `src/bin/combtrace.rs` remain for
  reproducibility; the production decoder option/CLI was removed.
- Runtime: Track 2 decodes in ~25 s (~60× realtime); `atest` takes about
  15 s. `scripts/check_all.sh` runs tests, G3RUH/HF300/APRS round trips,
  Track 2 gate and calibration tones; `--offair` adds pinned DV fixtures and
  checks. A twin `--check` re-decodes the other track automatically when its
  cached `repair.json` predates the current decode binary (up to ~2.5 min;
  cached runs ~40 s). Benchmark scripts expect the TNC Test CD audio at
  `../tnc_test_2/Audio-Tracks/` and Dire Wolf's `atest` at
  `../direwolf/build/src/atest` by default; both are external test assets
  and are not redistributed (override with `--audio`/`--atest` or the
  script's `DIREWOLF_BUILD` environment variable).

## Modulation and framing specifics

- **G3RUH 9600**: self-synchronising scrambler `1 + x^12 + x^17`; transmit
  HDLC/NRZI then scramble, raised-cosine shaping (roll-off 0.35, four-symbol
  span), peak-normalised. An eight-flag preamble lets the 17-bit descrambler
  settle (live TXDELAY supplies flags). Receiver removes DC, slices 12
  timing phases × 5 symbol rates (`9600 × 0.995…1.005`) × both polarities,
  descrambles, NRZI-decodes and deframes; only FCS-valid frames are emitted,
  bytewise duplicates collapsed. Stream windows: one second / 50% overlap,
  five-second duplicate history, pending-candidate replay for frames crossing
  windows. Tested through 3.6 kHz low-pass and at 0.25 amplitude with 0.15
  peak noise (~+1 dB SNR). `scripts/dw9600_check.sh` verifies both directions
  against Dire Wolf.
- **300-baud HF AFSK**: mark 1600 Hz / space 1800 Hz; compact ensemble of
  three discriminator cutoffs (150/220/300 Hz), one 220 Hz DPLL branch and
  three narrow envelope detectors with five-gain bank. The discriminator uses
  1700 Hz centre; envelope detection mixes at the two tones. Unsupported baud
  values still error rather than silently using the wrong detector.
- **AX.25 offline/live TX**: FCS + bit stuffing + flags; `modulate` supports
  UI frames, raw info hex, complete frame without FCS, and TNC2 lines. Live
  TX shares CSMA/PTT with DCD. `tx::build_transmission_baud` dispatches G3RUH
  for 9600 and AFSK otherwise; `--mark`/`--space` default to HF tones at 300
  baud and Bell 202 otherwise.

## Verification recipes

```sh
cargo test --release
python3 scripts/benchmark.py --track 1 --check
python3 scripts/benchmark.py --track 2 --check --run-bench
python3 scripts/benchmark.py --track 3 --check
python3 scripts/benchmark.py --track 4 --check
python3 scripts/benchmark.py --cal-tones
cargo test --release --test audio_agw_loopback
scripts/check_all.sh              # tests + G3RUH/HF300/APRS + Track 2 + cal tones
scripts/check_all.sh --offair     # fetch/check pinned dsd-neo DV fixtures
scripts/offair_check.py --multimode target/release/multimode
```

Useful smoke checks without hardware:

```sh
multimode <track1-slice.wav> --mode dv   # expect zero DV frames (see tests/data/README.md)
mbevoc --codec ambe2450 --input frames.bin --output out.wav # system mbelib
live devices
live send --device default --output-device null --no-csma --source N0CALL \
    --dest APRS --info test
live kiss --device default --output-device null --listen 127.0.0.1:0 \
    --duration 1 --no-csma --quiet
```

## Open work and parked validation

**Hardware field validation (parked indefinitely; no radio/serial PTT
attached, blocks no other work):**
- real serial RTS/DTR PTT — set `WAVECORE_PTT_TEST_PORT=/dev/ttyUSB0` and run
  `cargo test --release --lib ptt::tests::serial_ptt_field_check`, plus
  `live ptt --port ... --line rts --check`;
- receiver de-emphasis from simultaneous discriminator + speaker recordings
  (`live capture --speaker-device ... --record-dir ...`);
- CSMA/DCD timing against a busy channel;
- an on-air AGWPE/KISS session against a real TNC or station.

**Software follow-ups (consistency audit):**
- unify decoder result/quality schema across modes;
- share resampler/CRC/FFT helpers where duplicated;
- full DV `include_invalid` support for DMR/P25/NXDN/dPMR;
- ACARS/ERMES cross-window state;
- `modem::decode` bucket grouping and remaining mode-table duplication.

No other decoder conformance work is known open; the reference recall and
off-air DV gates pass on the current tree.
