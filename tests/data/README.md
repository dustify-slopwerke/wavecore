# Optional golden real-audio slices

The real-audio regression tests (`tests/golden_track1.rs`,
`golden_track2.rs`, `golden_track4.rs`) use short slices from the
[WA8LMF TNC Test CD v2.0](https://www.wa8lmf.net/TNC_Test_CD/). Those audio
slices are not redistributed in this repository; the tests are marked
`#[ignore]` and skip when no slices are present.

If you have the test CD, extract the slices with `ffmpeg` (44.1 kHz mono
16-bit PCM WAV) and either place them in this directory or point
`WAVECORE_GOLDEN_DIR` at them:

```sh
ffmpeg -ss 8   -t 6.5 -i 01_40-Mins-Traffic\ -on-144.39.flac -ac 1 -ar 44100 -c:a pcm_s16le track1_8-14.5s.wav
ffmpeg -ss 8   -t 6.5 -i 02_100-Mic-E-Bursts-DE-emphasized.flac -ac 1 -ar 44100 -c:a pcm_s16le track2_8-14.5s.wav
ffmpeg -ss 4   -t 9   -i 04_25-MIns-Drive-Test.flac -ac 1 -ar 44100 -c:a pcm_s16le track4_4-13s.wav
WAVECORE_GOLDEN_DIR="$PWD" cargo test --release --test golden_track1 --test golden_track2 --test golden_track4 -- --ignored
```
