# Contributing

Bug reports, decoder captures/tests and focused pull requests are welcome.

## Development setup

```sh
sudo apt install build-essential pkg-config libasound2-dev
cargo build --release
cargo test --release
```

Optional runtime libraries (not required to build): `libmpg123`, `libfdk-aac`,
`libcodec2`, `mbelib`; see `README.md` and `THIRD_PARTY_NOTICES.md`.

## Before sending a change

- Run `cargo test --release` and keep it passing. CI runs the same suite.
- If you change decoder logic, add or update a synthetic test near the module.
- Do not add third-party audio or tables unless their licence is compatible
  with GPL-3.0-or-later and the source/attribution is recorded in
  `THIRD_PARTY_NOTICES.md` (or the file's SPDX header).
- Optional real-audio tests need the external WA8LMF TNC Test CD; see
  `tests/data/README.md`. Off-air fixtures are fetched by
  `scripts/offair_check.py` (not vendored).
- Keep hardware-specific device names and local paths out of committed docs
  and examples; use placeholders.
- By contributing, you agree your changes are licensed under
  GPL-3.0-or-later (and LGPL-2.1-or-later where a file already carries that
  SPDX identifier).

## Reporting hardware/off-air issues

Include the command, sample rate/mode, audio or IQ file (if legally
shareable), expected vs actual output, and whether `cargo test --release`
passes. Do not transmit on frequencies you are not licensed to use.
