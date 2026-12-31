//! Decode APRS packet text without audio.
//!
//! Accepts either a TNC2 monitor line (`SRC>DEST[,PATH]:info`) or a raw APRS
//! information field, and prints the decoded kind/summary or structured
//! `AprsDetail` JSON.

use std::io::{BufRead, BufWriter, Write};

use anyhow::{Context, Result};
use clap::{Parser, ValueEnum};
use wavecore::aprs::{decode_detail, parse_ax25};
use wavecore::ax25::{Ax25Frame, build_ui_frame, parse_tnc2};
use wavecore::tx::parse_call;

#[derive(Parser, Debug)]
#[command(version, about = "Decode APRS packet text or TNC2 monitor lines")]
struct Args {
    /// TNC2 monitor line (SRC>DEST[,PATH]:info) or raw APRS information field.
    #[arg(value_name = "PACKET")]
    packet: Option<String>,
    /// Read one packet per line from stdin instead of PACKET.
    #[arg(long, conflicts_with = "packet")]
    stdin: bool,
    /// Output format: text summary or JSON Lines (one object per packet).
    #[arg(long, value_enum, default_value_t = Format::Text)]
    format: Format,
    /// Treat the input as a raw information field even if it contains '>'.
    #[arg(long)]
    info: bool,
    /// Source callsign for raw information fields (default N0CALL).
    #[arg(long, default_value = "N0CALL")]
    source: String,
    /// Destination callsign for raw information fields (default APRS).
    #[arg(long, default_value = "APRS")]
    dest: String,
    /// Pretty-print JSON detail (useful for a single packet).
    #[arg(long)]
    pretty: bool,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum Format {
    Text,
    Json,
}

fn parse_packet(
    text: &str,
    force_info: bool,
    source: &str,
    dest: &str,
) -> std::result::Result<Ax25Frame, String> {
    let text = text.trim_end_matches(['\r', '\n']);
    let looks_tnc2 = !force_info
        && text
            .split_once(':')
            .is_some_and(|(header, _)| header.contains('>'));
    if looks_tnc2 {
        parse_tnc2(text)
    } else {
        let (src_call, src_ssid) = parse_call(source).map_err(|e| e.to_string())?;
        let (dst_call, dst_ssid) = parse_call(dest).map_err(|e| e.to_string())?;
        let raw = build_ui_frame(
            (&src_call, src_ssid),
            (&dst_call, dst_ssid),
            &[],
            text.as_bytes(),
        );
        Ax25Frame::parse(&raw).map_err(|error| format!("APRS information field: {error}"))
    }
}

fn emit(writer: &mut impl Write, frame: &Ax25Frame, format: Format, pretty: bool) -> Result<()> {
    let packet = parse_ax25(frame);
    match format {
        Format::Text => writeln!(writer, "{}\t{}", packet.kind.name(), packet.summary)?,
        Format::Json => {
            let value = match decode_detail(frame) {
                Some(detail) => serde_json::to_value(&detail)?,
                None => serde_json::json!({
                    "kind": packet.kind.name(),
                    "summary": packet.summary,
                    "payload": packet.payload,
                    "error": packet.error,
                }),
            };
            if pretty {
                serde_json::to_writer_pretty(&mut *writer, &value)?;
            } else {
                serde_json::to_writer(&mut *writer, &value)?;
            }
            writeln!(writer)?;
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    let mut out = BufWriter::new(std::io::stdout().lock());
    if let Some(packet) = &args.packet {
        let frame = parse_packet(packet, args.info, &args.source, &args.dest)
            .map_err(anyhow::Error::msg)?;
        emit(&mut out, &frame, args.format, args.pretty)?;
    } else if args.stdin {
        let stdin = std::io::stdin();
        for line in stdin.lock().lines() {
            let line = line.context("reading stdin")?;
            let line = line.trim_end_matches(['\r', '\n']);
            if line.trim().is_empty() {
                continue;
            }
            match parse_packet(line, args.info, &args.source, &args.dest) {
                Ok(frame) => emit(&mut out, &frame, args.format, args.pretty)?,
                Err(error) => eprintln!("aprs: {error}"),
            }
        }
    } else {
        anyhow::bail!("give a PACKET argument or --stdin");
    }
    out.flush()?;
    Ok(())
}
