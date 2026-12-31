# Third-party notices and attributions

`wavecore` is distributed under the **GNU General Public License,
version 3 or later** (`GPL-3.0-or-later`); see [`LICENSE`](LICENSE).
Files explicitly marked `LGPL-2.1-or-later` remain under the GNU Lesser
General Public License v2.1 or later (text in
[`LICENSE.LGPL-2.1`](LICENSE.LGPL-2.1)) and are combined here under
GPLv3-compatible terms. The project is provided **without warranty**; see
the licence for details.

This file records the upstream projects, standards and assets that
`wavecore` references, ports, or derives tables from. Several decoders are
clean-room Rust implementations of publicly documented protocols; where a
module contains a translation, port, or generated table from another
project, the source and licence are listed below. If you redistribute a
modified version, keep these notices and the applicable licence texts with
the source.

## Ported or derived source modules

### Dire Wolf — GPL-2.0-or-later

- Upstream: <https://github.com/wb2osz/direwolf> (Dire Wolf 1.8.2
  reference; Copyright (C) John Langner, WB2OSZ, and contributors).
- `src/afsk_aplus.rs` is a close port of Dire Wolf's A+ 1200-baud detector
  (band-pass prefilter, mark/space mixers, RRC envelopes, nine space gains,
  DPLL).
- `src/afsk.rs`, `src/afsk_mag.rs`, `src/modem.rs`, `src/link.rs`,
  `src/digipeater.rs`, `src/agw.rs`, `src/aprs.rs` and related tests
  implement Dire Wolf-compatible behaviour/APIs (DPLL timing, AX.25/AGWPE
  monitor conventions, APRS digipeater rules, benchmark comparison); those
  interfaces are documented in the source comments.
- `scripts/dw9600_check.sh` and benchmark scripts optionally compare against
  a local Dire Wolf build; Dire Wolf is not bundled.

### Codec 2 / FreeDV — LGPL-2.1-or-later

- Upstream: <https://github.com/drowe67/codec2> (David Rowe and
  contributors; LGPL-2.1-or-later; full text in
  [`LICENSE.LGPL-2.1`](LICENSE.LGPL-2.1)).
- `src/cohpsk.rs` — translation of the FreeDV 700C COHPSK modem
  (`cohpsk.c`, `pilots_coh.h`, `rn_coh.h`, `test_bits_coh.h`).
- `src/freedv700d.rs` — translation of the FreeDV 700D OFDM/LDPC receive
  path (`ofdm.c`, `ofdm_mode.c`, `freedv_700.c`, `interldpc.c`,
  `gp_interleaver.c`, `mpdecode_core.c`, `phi0.c`, `HRA_112_112` LDPC
  matrix). This file carries `SPDX-License-Identifier:
  LGPL-2.1-or-later`.
- `src/freedv.rs` — FreeDV 1600/FDMDV and 700C modem interoperability
  implementation referencing the Codec 2/FreeDV waveform definitions.
- `src/codec2.rs` optionally loads the system `libcodec2` at runtime; the
  library is not bundled.

### fldigi — GPL-3.0-or-later

- Upstream: <https://github.com/w1hkj/fldigi> (Dave Freese, W1HKJ, and
  contributors).
- Generated varicode/data tables:
  - `src/dominoex_tables.rs` (from `dominoex/dominovar.cxx`)
  - `src/ifkp_tables.rs` (from `ifkp/ifkp_varicode.cxx`)
  - `src/fsq_tables.rs` (from `fsq/fsq_varicode.cxx`)
  - `src/mfsk16_tables.rs` (IZ8BLY MFSK varicode via `mfsk/mfskvaricode.cxx`)
- `src/hell.rs`, `src/throb.rs`, `src/fmt.rs`, `src/psk31.rs` reference
  fldigi conventions/tables for mode interoperability (e.g. ThrobCharset,
  FM-Hell mapping, FMT/WWV monitoring).

### WSJT-X, wsprd, JS8Call — GPL-3.0-or-later

- WSJT-X: <https://wsjt.sourceforge.io/> (K1JT, K9AN, G4WJS and
  contributors); JS8Call: <https://github.com/js8call/js8call>.
- Weak-signal decoder implementations and tables:
  - `src/ft8.rs`, `src/ft8_tables.rs` — FT8 LDPC/CRC/Costas/77-bit pack
    conventions and WSJT-X `ihashcall`/`packjt77` hash compatibility.
  - `src/msk144.rs` — MSK144 LDPC/CRC and WSJT-X-compatible timing/hash
    handling.
  - `src/wspr.rs`, `src/wspr15.rs` — WSPR/wsprd signal chain, sync vector
    and Fano decoder behaviour.
  - `src/js8.rs`, `src/js8_tables.rs` and `src/js8_jsc_map.bin.gz` —
    JS8Call physical layer and the JSC text-compression dictionary
    (derived from JS8Call; GPL-3.0-or-later).
  - `src/q65.rs`, `src/q65_tables.rs`, `src/jt9.rs`, `src/jt9_msg.rs`,
    `src/jt65.rs`, `src/jt4.rs`, `src/fst4.rs`, `src/fst4_tables.rs`,
    `src/ft2.rs`, `src/fsk441.rs`, `src/msk144.rs` — WSJT-X-family
    protocols, message packing and tables.
- The original projects are not bundled; compatibility tables and
  algorithm translations are identified here and in source headers.

### OP25, dsd-neo, MMDVM, SDRTrunk — GPL-3.0/GPL-2.0/ISC mix

- OP25: <https://github.com/boatbod/op25> (GPL-family; verify exact
  upstream licence) — reference code/tables in `src/dv/p25.rs`
  (sync/deinterleave/trellis/PDU structures, Golay/RS/Hamming reference
  vectors), `src/dv/p25p2.rs` (I-ISCH/DUID tables and MAC layout),
  `src/dv/dmr.rs` (Golay(20,8)/MBC conventions).
- dsd-neo: <https://github.com/arancormonk/dsd-neo> (GPL-3.0-or-later) —
  reference tables/layouts in `src/dv/p25.rs`, `src/dv/p25p2.rs`,
  `src/dv/dmr.rs`, `src/dv/nxdn.rs`, `src/dv/m17.rs`, `src/dv/dpmr.rs`
  and `src/dv/fec.rs`. The APX talker-alias unscrambling table follows
  `src/core/util/dsd_alias.c` (Copyright (C) 2025 by arancormonk; ISC
  licence). The off-air test script downloads pinned fixtures from this
  project at test time (not vendored).
- MMDVM: <https://github.com/g4klx/MMDVM> (GPL-2.0) — reference tables in
  `src/dv/dmr.rs` (`ENCODING_TABLE_1676`) and `src/dv/nxdn.rs`
  (`setStructure`/`setRAN`).
- SDRTrunk: <https://github.com/DSheirer/sdrtrunk> (GPL-3.0) — APX
  talker-alias table and MAC message-length references in
  `src/dv/p25p2.rs`.

### Reference implementations / protocol documentation (attribution)

- **acarsdec** (<https://github.com/TLeconte/acarsdec>): `src/acars.rs`
  follows acarsdec's label table (`label.c`) and Q-label/OOOI conventions.
- **rtl_433** (<https://github.com/merbanan/rtl_433>, GPL-2.0): protocol
  behaviour/manchester/sync conventions in `src/ism.rs`.
- **aptdec** (<https://github.com/Xerbo/aptdec>, GPL-2.0): APT carrier
  envelope/sync conventions in `src/apt.rs`.
- **dump1090** (<https://github.com/flightaware/dump1090>): surface-CPR
  reference in `src/adsb.rs`.
- **tvheadend** (<https://github.com/tvheadend/tvheadend>, GPL-3.0):
  Freesat/Freeview Huffman tables in `src/dvb_huffman.rs` (originally
  `tv_grab_dvb_plus`).
- **pysstv / SSTV mode documentation**: SSTV mode geometry/timing in
  `src/sstv.rs` follows published SSTV mode specifications.
- **PACTOR-1 protocol notes**: `src/pactor.rs` is an original Rust
  implementation of PACTOR-1 monitor behaviour documented in the
  CC-BY-4.0 protocol notes of `sstjohn/hfmodem`
  (<https://github.com/sstjohn/hfmodem>). Attribution: sstjohn/hfmodem
  protocol documentation, CC-BY-4.0 (text in
  [`LICENSE.CC-BY-4.0`](LICENSE.CC-BY-4.0)); no AGPL implementation code
  was copied, and this implementation adapts the noted frame/control/
  Huffman/timing descriptions.
- **Standards**: ETSI EN 300 744 (DVB-T), EN 302 755 (DVB-T2), EN 300 401
  (DAB), TS 102 658 (dPMR), TIA-102 series (P25), ARIB STD-43A (FLEX),
  ITU/CCIR recommendations and related specifications are cited for
  protocol interoperability. Standards documents remain the property of
  their publishers; table data in `src/dvbt2_tables.rs`, `src/dvbt.rs`,
  `src/dab.rs`, etc. is generated from or follows those public
  specifications.

## Optional runtime dependencies (not bundled)

- **mbelib** (<https://github.com/szechyjs/mbelib>) — optional runtime
  shared library (`libmbe-shared.so` / `libmbe.so` / etc.) loaded via
  `libloading`; not distributed with this project. mbelib is provided for
  educational purposes and its README states that compiled objects may be
  covered by one or more patents. Its ISC-style permission notice is
  reproduced here:

  ```
  Copyright (C) 2010 mbelib Author
  GPG Key ID: 0xEA5EFE2C (9E7A 5527 9CDC EBF7 BF1B  D772 4F98 E863 EA5E FE2C)

  Permission to use, copy, modify, and/or distribute this software for any
  purpose with or without fee is hereby granted, provided that the above
  copyright notice and this permission notice appear in all copies.

  THE SOFTWARE IS PROVIDED "AS IS" AND ISC DISCLAIMS ALL WARRANTIES WITH
  REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF
  MERCHANTABILITY AND FITNESS. IN NO EVENT SHALL ISC BE LIABLE FOR ANY
  SPECIAL, DIRECT, INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES
  WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN
  ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF
  OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THIS SOFTWARE.
  ```

  The Rust FFI struct layout and D-STAR voice-bit interleave positions are
  interface facts required to call the library; `src/vocoder.rs` is
  original project code. Check patent, licence and export requirements in
  your jurisdiction before using mbelib. Clean-room reimplementations do
  not avoid patent rights; prefer the runtime mbelib dependency, Codec 2,
  or licensed hardware where appropriate.
- **libmpg123** (LGPL-2.1-or-later) — optional runtime library for DAB/DVB
  MP2 audio decode (`src/dab_audio.rs`).
- **libfdk-aac** (Fraunhofer FDK AAC licence; not GPL-compatible and may
  carry patent terms) — optional runtime library for DAB+/DVB HE-AAC audio
  decode (`src/dab_audio.rs`). Install it separately and review its terms;
  it is not bundled.
- **libcodec2** (LGPL-2.1-or-later) — optional runtime library for M17
  Codec 2 speech synthesis (`src/codec2.rs`).

Other Rust crate dependencies are listed in `Cargo.lock` and remain under
their respective upstream licences.

## Test data and external tools

- **WA8LMF TNC Test CD v2.0** (<https://www.wa8lmf.net/TNC_Test_CD/>):
  benchmark and golden-reference audio described in `STATUS.md` and
  `tests/data/README.md`. No CD audio is redistributed in this repository;
  the optional golden-slice tests require the user to extract slices from a
  legally obtained copy with `WAVECORE_GOLDEN_DIR`.
- **dsd-neo off-air fixtures**: `scripts/offair_check.py` downloads pinned
  IQ fixtures from the dsd-neo repository (GPL-3.0-or-later) at test time;
  they are not vendored.
- **Dire Wolf `atest`/`gen_packets`** and **ffmpeg** are optional external
  tools used by maintenance scripts and benchmark comparisons; they are
  not bundled.

## Patent and regulatory notice

Digital-voice codecs (AMBE/AMBE+2, IMBE) and various trunked-radio
protocols may be subject to patents or other rights in some jurisdictions.
This project provides protocol decoders and optional runtime codec
interfaces for interoperability and research; it does not grant patent
rights or legal advice. Amateur-radio transmission and reception are
subject to local regulations and licensing; users are responsible for
compliance. Encrypted traffic is not decrypted by these decoders.
