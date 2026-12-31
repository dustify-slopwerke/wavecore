# Releasing wavecore

## Versioning

wavecore follows **Semantic Versioning** (`MAJOR.MINOR.PATCH`) and uses
annotated git tags prefixed with `v` (`vX.Y.Z`). The version in `Cargo.toml`
must equal the tag without the `v` prefix; release workflows enforce this.

While the project is pre-1.0:

- **Patch** (`0.1.x` → `0.1.y`): bug fixes, CI/packaging/documentation
  changes, and other backwards-compatible internal changes.
- **Minor** (`0.1.x` → `0.2.0`): new decoders/features, changed defaults or
  configuration formats, or any library API/behaviour change that users
  should notice.
- **Major** (`1.0.0` onward): incompatible public API or behaviour changes,
  following normal SemVer rules.

wavecore and SDR Studio are versioned independently. SDR Studio pins an exact
compatible wavecore tag in `Cargo.toml`/`Cargo.lock` and records it in its
release notes.

## Release checklist

1. Ensure `cargo test --release` and the GitHub CI matrix (Linux + Windows)
   pass.
2. Update `CHANGELOG.md` (move entries from Unreleased to the new version with
   the date) and set `version` in `Cargo.toml`.
3. Commit and push `main` to both remotes (`origin` and `github`); wait for CI
   to pass.
4. Create and push an annotated tag:
   ```sh
   git tag -a vX.Y.Z -m "wavecore X.Y.Z"
   git push origin vX.Y.Z
   git push github vX.Y.Z
   ```
5. The tag triggers the release jobs:
   - Linux test suite and `windows-latest` build;
   - `wavecore-<version>-x86_64-windows.zip` plus
     `wavecore-<version>-x86_64-windows.zip.sha256` are attached to the
     GitHub Release (created with generated notes if it does not exist);
   - GitHub's source archives are added automatically.
6. Check the GitHub Release page, asset names/checksums, and notes. Mention
   Windows limitations (serial/CM108 PTT and PulseAudio `--sink` unavailable;
   command PTT uses `cmd /C`; audio behaviour not field-tested on Windows).
7. If this wavecore release is needed by SDR Studio, update SDR Studio's
   pinned dependency/tag, bump its version/changelog, retest, commit and
   release it.

## Asset naming

- Windows bundle: `wavecore-<version>-x86_64-windows.zip`
- Checksum: `wavecore-<version>-x86_64-windows.zip.sha256`
- GitHub source archives use the tag (`vX.Y.Z`).
