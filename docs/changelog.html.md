# Changelog

## 0.10.1

- **Spectral fix:** `istft` accepts an optional `n_fft` so STFT/ISTFT round-trips reconstruct odd FFT sizes exactly, preserving the last bin's imaginary part when `n_fft` is odd. Without `n_fft`, it still infers `2 * (freq_bins - 1)`.

## 0.10.0

- **Multi-format lossless writing (zero new deps):** `write()` and `write_bytes(..., format=)` now encode pure-Rust RFC 9639 **FLAC** (16/24-bit, 1–8 ch, fixed predictors 0..4, mid-side stereo, Rice/Rice2, CRC-8/16) and **AIFF / AIFF-C** (PCM16, PCM24, float32) alongside WAV.

- **Mixing, channel tools & silence:** added `mix`, `overlay`, `crossfade`, `reverse`, `to_mono`, `to_stereo`, `pan`, `resample`, `change_speed`, `detect_silence`, `trim_silence` and `split_on_silence`.

- **Broadcast loudness, DSP filters, dynamics & synthesis:** added ITU-R BS.1770-4 `lufs` & `normalize_lufs`, RBJ biquad filters (`lowpass`, `highpass`, `bandpass`, `notch`, `eq_band`, `low_shelf`, `high_shelf`, `dc_remove`), `compress`, lookahead `limit`, `delay`, and pure-Rust generators (`sine`, `noise`, `silence`, `chirp`).

- **High-speed spectral analysis:** added `stft` (`complex64`), `istft`, `spectrogram`, Slaney `mel_spectrogram` and Type-II DCT `mfcc` using the existing `realfft` dependency (zero new crates in `Cargo.lock`).

- **CLI & MCP:** `soundrs convert`, `soundrs edit` (plus `--normalize-lufs`) and MCP tools now write `.wav`, `.flac` and `.aiff`; `soundrs levels` / MCP `audio_levels` report `lufs`; added `soundrs mix` and MCP `mix_audio`.

## 0.9.7

- **Decoder hardening & speed:** filter packets by selected audio `track_id` (fixes containers with video/cover/extra tracks), reject mid-stream rate/channel changes and invalid zero-rate/zero-channel headers in `probe()`/`get_audio_info()`, enforce an explicit decoded sample cap with `try_reserve`, preallocate directly from source-size bounds, decode directly into the output buffer via `copy_to_slice_interleaved` (eliminating intermediate packet copies), skip redundant MP4 priming opens on non-MP4 formats, and reuse scratch buffers in `Resampler` with SIMD stereo/mono fast paths in `convert_channels`.

- **Decoder & load_bytes parity:** release the GIL in `Decoder` (`new`/`read`/`__next__`/`seek`), add `Decoder.seek(seconds)` and `Decoder.position`, and support `sample_rate`, `mono`, `offset` and `duration` in `load_bytes()`.

- **Zero-copy NumPy, SIMD editing & streaming WAV writes:** zero-copy `peak()`/`rms()`, `O(output)` `trim()`, single-pass `join()`, L1-chunked `gain`/`normalize`, 4-lane `max_abs`, checked strided allocations, reusable encode buffers in `WavStream`, specialized PCM16/PCM24/float32 batch encoders, and streaming low-memory `write()`.

- **Player lifecycle & GIL:** validate `Resampler::is_active()` in file playback (classifying failures as `unsupported`), batch `rtrb` ring reads/writes, fix underrun `latency_ms` overwrite, and release the GIL in `play_file`/`play_array`/`feed`/`end_feed`/`stop`.

- **Temp-file security, streaming CLI & MCP:** symlink-safe exclusive `create_new(true)` temp WAV creation with drop-guard cleanup in `Recorder.record_to(streaming=True)` and `soundrs convert`; bounded-memory streaming `convert` with `--sample-rate`/`--mono`; streaming `soundrs levels` and MCP `audio_levels`; strict MCP schema/type validation; updated yanked lockfile crates for a warning-free `cargo audit`.

## 0.9.6

- Corrected the `mcp-name` ownership marker in the README to `io.github.Neksand/soundrs` (the GitHub namespace is case-sensitive) so the MCP server can be listed in the official MCP Registry. No code changes.

## 0.9.5

- Added a `sound_rs` console-script alias so `uvx sound_rs mcp` starts the MCP stdio server; `soundrs` and `sound-rs` are unchanged.

- Added the `mcp-name` ownership marker so the MCP server is listed in the official MCP Registry as `io.github.neksand/soundrs`.

## 0.9.4

- The streaming-recording temp-file rename fallback on Windows now removes an existing destination only when the rename failed because the destination exists and the temp file is present. A missing temp file or unrelated failure leaves the destination untouched; Unix keeps atomic rename. Fixes the Windows CI test failure introduced in 0.9.3; no API changes.

## 0.9.3

- New `sound_rs.WavWriter(path, sample_rate, channels, subtype="pcm16")`: writes a placeholder header, appends complete 1D/2D float32 chunks with one small encode buffer, validates shape/finite samples/RIFF limits before writing, and rewrites the final RIFF/data sizes (plus padding) on `close()` or context exit. Exposes `path`, `sample_rate`, `channels`, `subtype`, `frames`, `closed`; writes after close are `usage`, file failures are `io`; `close()` is idempotent and drop does a best-effort finalize.

- `Recorder.record_to(path, seconds, subtype="pcm16", streaming=True)`: the capture collector encodes chunks to a temporary WAV in the destination directory with bounded memory and trims to the exact requested frame budget. On success the temp is finalized and renamed into place; on overflow/device/write errors the temp is removed and an existing destination is left untouched. Destination/subtype/RIFF size are validated before the microphone opens; the 0…3600 seconds limit still applies.

- Writer internals share one header builder; `WavStream` works over any `Write + Seek`. Tests compare chunked output byte-for-byte with `write_bytes` for all subtypes/channel counts, and inject failing writers to cover header/append/finalize I/O errors and the missing-temp rename path.

- Docs and tests cover streaming writing and recording; the 230 M sample in-memory limit stays for `record()`/`stop()`/`record_to(streaming=False)`, while streaming is bounded by the classic RIFF WAV size limit. Tests: 122 Rust, 83 Python. Details: [0.9.3 report](https://github.com/Neksand/sound_rs/blob/master/docs/reports/0.9.3-report.md).

## 0.9.2

- `soundrs edit IN OUT.wav` decodes any supported input, applies trim (`--start`/`--end` seconds), gain (`--gain` dB), linear fades (`--fade-in`/`--fade-out` seconds) and normalize (`--normalize` linear peak) in that fixed order, then writes WAV; `--json` prints one summary line with frames, duration, peak, RMS and bytes.

- MCP server gains the `edit_audio` tool with the same seconds/dB/linear options and JSON summary, alongside `audio_info` and `convert`. No NumPy or audio device is needed for CLI/MCP editing.

- Shared file-edit pipeline in `src/edit.rs`: seconds are rounded to frames once, then the existing validated trim/gain/fade/normalize core runs in place; empty results and invalid times/targets use the same usage errors.

- Docs: CLI help/examples, MCP tools, README and `llms.txt` updated; tests: 115 Rust (5 new file-edit/CLI/MCP tests) and 78 Python (4 new end-to-end CLI/MCP editing tests). Details: [0.9.2 report](https://github.com/Neksand/sound_rs/blob/master/docs/reports/0.9.2-report.md).

## 0.9.1

- Fixed `load(offset=...)` at or past the end returning one stale frame; it now returns an empty `(0, channels)` array, preserving optional mono/resampling and channel count. Valid zero-frame WAVs written by `write` now load and `load_bytes` back as empty instead of failing with `format`; `Decoder` yields no blocks for them.

- `join` rejects a single NumPy array (any dtype/ndim) with `usage` instead of iterating its rows; `load_many("file")` raises a clear `TypeError` telling callers to wrap the path in a list. An oversized `Decoder.read()` request now reports `usage` (was `format`) and leaves the decoder usable.

- MCP `audio_info` now returns `codec`, `bit_depth`, `frames` and nullable `duration_seconds`, matching `probe()` and `soundrs info --json`.

- Precision: `peak` and `rms` return f64 Python floats (RMS is no longer rounded through float32); fade frame factors are computed in f64.

- Speed and memory: contiguous NumPy inputs copy with a single memcpy; unary edits operate in the owned buffer (one fewer allocation/copy), trimming shrinks oversized backing buffers; `load_many` reuses Rayon's global pool and skips pool setup for one file.

- Agent/developer comfort: module docstring and `__all__` are exposed at runtime; API docs, stubs and the [0.9.1 report](https://github.com/Neksand/sound_rs/blob/master/docs/reports/0.9.1-report.md) document the edge contracts. Tests: 110 Rust, 74 Python.

## 0.9.0

- New frame-first editing and level helpers on float32 arrays: `trim`, `join`, `gain` (amplitude dB, `10 ** (db / 20)`), `fade` (linear, exact endpoints), `normalize` (linear target peak), `peak` and `rms` (f64 accumulation).

- Explicit contract: frame counts, new arrays (inputs never mutated), 1D/2D shape preservation, `join` channel-count checks, finite-sample validation with `SoundRsError(code="usage")`, empty/silent handling and float64 `TypeError`. Bulk work releases the GIL after the input copy.

- Docs: new [Editing and levels](editing.html) guide, API reference entries, guarantees, quickstart and FAQ editing recipes; updated comparison, migration, README and roadmap. Still no mixing/effects chain and no MP3/FLAC export.

- Tests: 7 Rust unit tests for editing math/boundaries and 9 Python boundary/integration tests (shape, ownership, non-contiguous arrays, validation, WAV round-trip).

- Status and evidence for the earlier review points: [0.9.0 report](https://github.com/Neksand/sound_rs/blob/master/docs/reports/0.9.0-report.md).

## 0.8.2

- Updated `serde_json` from 1.0.154 to 1.0.157 for the December 2026 RustSec advisories (RUSTSEC-2026-0649, RUSTSEC-2026-0650, RUSTSEC-2026-0659). No public API or behavior changes.

## 0.8.1

- Rewritten README / PyPI page: quickstart, comparison with soundfile+sounddevice, pydub and playsound, current 2026-11-12 benchmark headline with the rows where sound_rs loses, and migration links.

- Docs site: colour accents and Python/bash syntax highlighting, current benchmark tables, retitled migration page, FAQ entries for playing MP3 without ffmpeg, the pydub trade-offs, WAV conversion and NumPy, plus social cards, JSON-LD and favicon.

- Repository: contributing and security guides, issue/PR templates, and a runnable no-device `examples/demo.py`. No runtime code changes.

## 0.8.0

- Decode Opus in Ogg (`.opus`, `.ogg`) and WebM/Matroska (`.webm`, `.mkv`) through pure-Rust `symphonia-opus`; no system libopus and no C build dependency.

- Opus supports 1–8 channels and 48 kHz; Ogg pre-skip is trimmed. WebM can retain up to one Opus packet (~13.5 ms) of tail audio because Matroska does not expose it.

- Upgrade to Symphonia 0.6.1. All nine existing decode fixtures remain byte-identical; MP3 and Vorbis keep their decoder-side trimming.

## 0.7.0

- `sound_rs.probe(path)` returns a metadata dictionary with codec, bit depth, frames and duration, without decoding the whole file. Missing fields are `None`.

- `play_array(..., layout="frames")` accepts the same `(frames, channels)` layout as `load`; the default remains channels-first for compatibility.

## 0.6.0

- `soundrs mcp` starts a Model Context Protocol stdio server with `audio_info` and `convert` tools. It never opens an audio device and works in headless containers.

- The MCP server has no extra runtime dependency and is covered by a stdio integration test.

## 0.5.1

- Publish an x86_64 `musllinux_1_2` wheel and smoke-test it in Alpine; the wheel bundles libasound, so `import sound_rs` and decoding need no system packages.

- Release validation checks the bundled ALSA runtime instead of installing a host copy.

## 0.5.0

- `sound_rs.Decoder`: bounded-memory incremental reads with optional resampling and mono folding, iteration, `read()` and context management.

- `write_bytes()` encodes WAV without touching disk; `load_many( on_error="skip")` keeps batches going past corrupt files.

- CLI: `soundrs info --json` and `soundrs convert`, with typed exit codes and no new dependencies.

- AIFF, CAF and ALAC-in-M4A decoding with lossless fixtures; `pathlib.Path` is accepted wherever a file path is taken.

- One MP3 decoder: Symphonia replaces minimp3 for full-file, bytes, windows and streaming. The 47-sample LAME/Xing offset is gone; MP3 regression uses a sample hash. Full-file MP3 decode is about 26% slower on the 60-second benchmark (~2,000× realtime).

- Continuous fed resampling with retained filter state; `end_feed()` flushes the tail. `Player.paused` reports pause state.

- Fail `play_file()` before replacing playback on an unreadable path; raise an error when a whole-buffer resampler cannot run; validate `record_to()` destinations before capture; reject `record()` outside 0…3600 seconds.

- Linux wheels bundle the ALSA runtime; source builds need ALSA development headers. Release validation checks the bundled library instead of installing one.

- CI runs Python 3.13, tests without the default `numpy` feature, and runs `cargo audit` without ignores (192 packages, no advisories).

Short history. Full notes with diffs live on [GitHub Releases](https://github.com/Neksand/sound_rs/releases).

## 0.4.2

- PyPI carries the corrected README: the release line points at the current version, and every link is absolute so it resolves on the package page.

## 0.4.1

- Python inputs and container boundaries are validated before arithmetic: invalid times, rates, dimensions and truncated WAV headers raise `usage` or `io` instead of overflowing or producing a broken file.

- Playback lifecycle: the final written prefix is drained, a user pause survives queue handover, and backend faults are signalled instead of swallowed.

- Recording captures through a bounded ring into a collector thread; overflow and device faults raise instead of returning an incomplete take.

- Streaming resampling keeps an exact converted frame count, including the filter tail.

- PyO3 0.29.3 and numpy 0.29 (past the RustSec advisory range); blocking paths moved to `py.detach`.

- New checks: 31 Python tests, generated-site validation, headless benchmark mode.

## 0.4.0

- `sound_rs.write(path, audio, rate, subtype=)` writes WAV in PCM16, PCM24 or float32. Arrays are `(frames, channels)`, matching `load`, so a load/write round-trip needs no transpose.

- `Recorder.record_to(path, seconds, subtype=)` records and saves in one call.

- Non-contiguous arrays (`audio[:, 0]`) are accepted by `write` and `play_array` instead of raising.

## 0.3.2

- `load_bytes` trims AAC priming too: the MP4 edit list is read from the buffer, so bytes decode to the same frame count as a file.

- `record(seconds)` never returns more than the requested frames; the extra device buffer at the end is cut.

## 0.3.1

- PyPI carries the corrected README: roadmap, and one figure for time-to-first-sound.

## 0.3.0

- Stable error codes, mutation fuzzing, deterministic decode hashes, underrun and latency reporting.

- `load(..., sample_rate, mono, offset, duration)`, `load_bytes`, `Recorder`, `Player.enqueue`, `begin_feed/feed`.

- Benchmark harness v2 and abi3 wheels for five platforms.

## 0.2.2

- `soundrs` console command: `play`, `info`, `devices`, `docs`, `--version`, `--help`.

- Documentation link in the package metadata.

## 0.2.1

- `sound_rs.__version__`.

- Metadata for discovery: keywords, classifiers, documentation links; wheels and `requires-python` now agree on Python 3.10+.

- Small internal cleanups; no behaviour change.

## 0.2.0

- `Player` with play, pause, resume, stop, seek, volume, position, duration.

- Streaming decode: constant memory, ~11 ms to first sound on a 10-minute file.

- rubato resampler replaces linear interpolation; downsampling no longer aliases.

- MP3 decoded with minimp3 (1.1× faster than libsndfile, previously slower).

- `load_many`, `list_devices`, device selection, typed stubs, `SoundRsError`.

## 0.1.8

- Gapless trimming for MP3 and OGG; AAC priming read from the MP4 edit list.

- Metadata without decoding; header-only duration.

- Playback waits for the exact device drain time instead of a fixed 100 ms.

## 0.1.7

- Wheels for Linux, Windows and macOS across Python 3.10–3.14, published from CI.
