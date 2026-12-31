#!/usr/bin/env python3
"""Compare wavecore decodes against a Dire Wolf `atest` log.

The modem side is the tab-separated file written by:

    bench FILE.wav --fix 4 --dump ours.tsv

Each line is ``time<TAB>payload-hex<TAB>flags...`` where ``payload-hex`` is
the AX.25 frame without the two FCS octets.

The reference side is the stdout of:

    atest -B 1200 -P A+ FILE.wav > dw_aplus.log

(`atest` cannot read FLAC and rejects WAV files that contain a LIST chunk;
convert with `ffmpeg -map_metadata -1 -fflags +bitexact ...` first.)

A reference event matches a decode when the destination, source and
information field are byte-identical and the timestamps are within
``--window`` seconds.  The digipeater path is deliberately ignored: whether a
frame was heard directly or through a digi does not change the packet, and a
repaired path can legitimately differ.

Usage:
    python3 scripts/compare_atest.py ours.tsv dw_aplus.log [more.log ...]
"""

import argparse
import re
import sys

ANSI = re.compile(r"\x1b\[[0-9;]*m")


def parse_atest(path):
    """Yield (time_s, source, destination, info_bytes) for every DECODED."""
    lines = [
        ANSI.sub("", line)
        for line in open(path, encoding="latin-1").read().splitlines()
    ]
    for i, line in enumerate(lines):
        if "DECODED[" not in line:
            continue
        m = re.search(r"(\d+):(\d+\.\d+)", line)
        if not m:
            continue
        t = int(m.group(1)) * 60 + float(m.group(2))
        j = i + 1
        while j < len(lines) and not lines[j].strip():
            j += 1
        if j >= len(lines) or not lines[j].startswith("["):
            continue
        text = re.sub(r"^\[[^\]]*\]\s*", "", lines[j])
        try:
            src, rest = text.split(">", 1)
            hdr, info = rest.split(":", 1)
        except ValueError:
            continue
        yield t, call_ssid(src), call_ssid(hdr.split(",")[0]), unescape(info)


def unescape(text):
    """Turn Dire Wolf's <0xNN> escapes back into bytes."""
    out = bytearray()
    i = 0
    while i < len(text):
        if text.startswith("<0x", i) and i + 5 < len(text) and text[i + 5] == ">":
            out.append(int(text[i + 3 : i + 5], 16))
            i += 6
        else:
            out.append(ord(text[i]))
            i += 1
    return bytes(out)


def call_ssid(text):
    text = text.rstrip("*")
    m = re.match(r"^([^-]*)(?:-(\d+))?$", text)
    return (m.group(1).rstrip(), int(m.group(2) or 0))


def parse_ours(path):
    """Yield (time_s, source, destination, info_bytes, flag) from a bench dump."""
    for line in open(path):
        fields = line.rstrip("\n").split("\t")
        if len(fields) < 2:
            continue
        t, payload = fields[0], fields[1]
        flag = fields[2] if len(fields) > 2 else ""
        try:
            raw = bytes.fromhex(payload)
        except ValueError:
            continue
        # Walk the address field until the extension bit is set.
        off = 0
        addrs = []
        try:
            while True:
                a = raw[off : off + 7]
                if len(a) < 7:
                    raise ValueError
                off += 7
                name = "".join(chr(b >> 1) for b in a[:6]).rstrip()
                addrs.append((name, (a[6] >> 1) & 0x0F))
                if a[6] & 1:
                    break
            control = raw[off]
            off += 1
            if control & 1 == 0 or control & 0xEF == 0x03:
                off += 1  # PID
            info = raw[off:]
        except (IndexError, ValueError):
            continue
        if len(addrs) < 2:
            continue
        yield float(t), addrs[1], addrs[0], info, flag


def key(event):
    return event[1], event[2], event[3]


def compare(ours, reference, window):
    by_key = {}
    for event in reference:
        by_key.setdefault(key(event), []).append(event[0])
    our_times = {}
    for event in ours:
        our_times.setdefault(key(event), []).append(event[0])

    matched = 0
    for event in reference:
        if any(abs(event[0] - t) <= window for t in our_times.get(key(event), [])):
            matched += 1

    extras = [
        event
        for event in ours
        if not any(
            abs(event[0] - t) <= window for t in by_key.get(key(event), [])
        )
    ]
    return matched, extras


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ours", help="bench --dump output")
    ap.add_argument("reference", nargs="+", help="atest log(s)")
    ap.add_argument("--window", type=float, default=0.4, help="match window, s")
    args = ap.parse_args()

    ours = list(parse_ours(args.ours))
    for path in args.reference:
        reference = list(parse_atest(path))
        matched, extras = compare(ours, reference, args.window)
        print(
            f"{path}: reference {len(reference)}, matched {matched}, "
            f"missing {len(reference) - matched} | ours {len(ours)}, "
            f"extras {len(extras)}"
        )
        for event in extras:
            print(
                f"  extra t={event[0]:.3f} {event[4]} "
                f"{event[1][0]}-{event[1][1]}>{event[2][0]}-{event[2][1]} "
                f"info={event[3][:80]!r}"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
