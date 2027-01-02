# Changelog

All notable changes are recorded here. The project follows the versioning and
release policy in [`RELEASING.md`](RELEASING.md).

## [Unreleased]

## [0.1.3] - 2027-01-02

### Fixed
- Windows release checksum files (`*.zip.sha256`) are now written with LF
  line endings so `sha256sum -c` verifies the downloaded release assets on
  Unix systems.

## [0.1.2] - 2026-12-31

### Added
- Release automation: tag-driven Windows builds, versioned release asset
  filenames/checksums, GitHub Release attachment, and the versioning policy
  (`RELEASING.md`).

### Changed
- Windows zip assets are named `wavecore-<version>-x86_64-windows.zip` with a
  matching `.sha256` file.

## [0.1.1] - 2026-12-31

### Added
- Windows build support for the library and CLI binaries (CPAL/WASAPI audio,
  `cmd /C` command PTT) with a Windows CI build and artifact.
- Public README restructure, attribution/licence cleanup, CI, and release
  packaging preparation.

### Changed
- ALSA and Unix-only PTT/PulseAudio/signal paths are gated by target; serial
  and CM108 PTT remain Unix-only.

## [0.1.0] - 2026-12-31

### Added
- Initial public snapshot: AX.25 1200/300/9600 softmodem, multimode and
  digital-voice decoders, network TNCs (KISS/AGWPE/NET/ROM/APRS-IS), signal
  decoders, SDR DSP primitives, benchmarks, tests and documentation.
