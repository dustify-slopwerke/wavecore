//! A from-scratch AX.25 packet-radio softmodem.
//!
//! The receive pipeline is:
//!
//! ```text
//! audio -> AFSK demodulator -> NRZI decoder -> HDLC deframer
//!       -> CRC check -> AX.25 parse -> de-duplication -> output
//! ```
//!
//! Each stage is independently testable.  The demodulator is deliberately
//! parameterised: the decoder runs a bank of hypotheses (tone equalisation,
//! slicer offsets, timing phases) over the same audio and merges the results,
//! because marginal recordings contain frames that any single hypothesis
//! misses.
//!
//! Receive-only decoders for other radio protocols live alongside the AX.25
//! pipeline: pagers ([`pocsag`], [`flex`], [`ermes`]), datalink and transport
//! ([`acars`], [`ais`], [`dsc`], [`same`], [`mpt1327`], [`mdc1200`],
//! [`vdl2`], [`lora`]), digital voice ([`dv`] — DMR, P25 Phase 1/2, NXDN,
//! D-STAR, System Fusion, M17, dPMR — and [`tetra`]), broadcast ([`dab`],
//! [`dvbt`], [`dvbt2`], with [`ts`] PAT/PMT/SDT service listing),
//! weak-signal modes (FT8/FT4/FT2/FST4/WSPR/Q65/JT/JS8/MSK144/FSK441), HF
//! text and image modes (CW, RTTY, PSK, MFSK, THOR, DominoEX, Olivia, MT63,
//! FSQ, IFKP, Hell, NAVTEX, SITOR, WEFAX, SSTV, APT), time and nav aids
//! (WWV/WWVB/MSF/JJY/BPC/DCF77, VOR/ILS/Marker) and [`ism`] (433/864/
//! 870–876 MHz sensors, TPMS and energy monitors).  They share the bit, FEC
//! and symbol-clock helpers in [`bits`] and [`dv::demod`].  Voice synthesis
//! is available through an optional runtime bridge to the system `mbelib`
//! library ([`vocoder`]); no codec is bundled.

pub mod acars;
pub mod adsb;
pub mod afsk;
pub mod afsk_aplus;
pub mod afsk_mag;
pub mod agw;
pub mod agw_service;
pub mod ais;
pub mod aprs;
pub mod aprs_is;
pub mod apt;
pub mod audio;
pub mod avt;
pub mod ax25;
pub mod beacon;
pub mod bits;
pub mod bpc;
pub mod codec2;
pub mod cohpsk;
pub mod combine;
pub mod crc;
pub mod csma;
pub mod cw;
pub mod dab;
mod dab_audio;
pub mod daemon;
pub mod dcf77;
pub mod digipeater;
pub mod dominoex;
pub mod dsc;
pub mod dv;
mod dvb_huffman;
pub mod dvbt;
pub mod dvbt2;
mod dvbt2_fec;
mod dvbt2_tables;
pub mod ermes;
pub mod fec;
mod fft;
pub mod flex;
pub mod fmt;
pub mod freedv;
pub mod freedv700d;
pub mod fsk441;
pub mod fsq;
pub mod fst4;
pub mod ft2;
pub mod ft8;
pub mod fx25;
pub mod g3ruh;
pub mod hdlc;
pub mod hell;
pub mod ifkp;
pub mod il2p;
pub mod ils;
pub mod ism;
pub mod jjy;
pub mod js8;
pub mod jt4;
pub mod jt65;
pub mod jt9;
pub mod jt9_msg;
pub mod kiss;
pub mod link;
pub mod live;
pub mod loopback;
pub mod lora;
pub mod marker;
pub mod mdc1200;
pub mod mfsk16;
pub mod modem;
pub mod mpt1327;
pub mod msf;
pub mod msk144;
pub mod mt63;
pub mod multimode;
pub mod nav_ident;
pub mod navtex;
pub mod net;
pub mod netrom;
pub mod netrom_circuit;
pub mod netrom_compress;
pub mod netrom_node;
pub mod olivia;
pub mod pactor;
pub mod pocsag;
pub mod psk31;
pub mod pskreporter;
pub mod ptt;
pub mod q65;
mod rs_gf;
pub mod rtty;
pub mod same;
pub mod signalling;
pub mod sitor;
pub mod sstv;
pub mod sstv_fskid;
pub mod station;
pub mod tetra;
pub mod thor16;
pub mod throb;
mod time_date;
pub mod ts;
pub mod tx;
pub mod vdl2;
pub mod vocoder;
pub mod vor;
pub mod wefax;
pub mod wspr;
pub mod wspr15;
pub mod wwv;
pub mod wwvb;

pub use ax25::{Ax25Frame, FrameKind};
pub use hdlc::{DecodedFrame, HdlcConfig, HdlcDeframer, SoftBit};
