# API reference

Functions for files and arrays, plus persistent `Player` and `Recorder` classes. Library failures use `sound_rs.SoundRsError`; Python argument conversion can raise `TypeError` or `OverflowError`. Every file-path argument accepts `str` or `os.PathLike[str]`, such as `pathlib.Path`; non-UTF-8 path bytes raise `SoundRsError(code="usage")`.

## Module

`sound_rs.__version__` — the installed version as a string, for example `"0.2.1"`.

`class sound_rs.SoundRsError(RuntimeError)` — library failures carry a stable `.code`; see [error codes](guarantees.html#errors).

## play_audio

```
sound_rs.play_audio(file_path: str | os.PathLike[str], device: str | None = None) -> None
```

Plays a file and blocks until it ends, releasing the GIL while waiting for playback. Opens the output device for this call; startup cost depends on the backend and device. Use [Player](#player) for repeated playback.

- `file_path` — a file with a supported container and codec.

- `device` — exact device name from `list_devices()`; the default device when omitted.

Raises `SoundRsError` for an unreadable file, a missing device, or a device that disconnects mid-playback.

```
import sound_rs

sound_rs.play_audio("music.flac")
sound_rs.play_audio("music.flac", device="MacBook Pro Speakers")
```

## is_supported_format

```
sound_rs.is_supported_format(file_path: str | os.PathLike[str]) -> bool
```

Probes the container header. Does not decode or verify codec support and packet integrity. A missing or unrecognized file returns `False`. Probe time depends on the container and storage.

## get_audio_info

```
sound_rs.get_audio_info(file_path: str | os.PathLike[str]) -> tuple[int, int, float]
```

Returns `(sample_rate, channels, duration_seconds)`. Uses the header when complete; missing rate or channel information can require decoding a packet.

If the header has no frame count, the file is decoded to measure duration. The returned duration is a number; this function does not return `None`.

## probe

```
sound_rs.probe(file_path: str | os.PathLike[str]) -> dict[str, object]
```

Returns metadata without decoding the whole file: `file`, `sample_rate`, `channels`, `duration_seconds`, `frames`, `codec` and `bit_depth`. Fields the container does not provide are `None`; missing rate/channel information can require one packet. This is the agent-friendly alternative to the `get_audio_info` tuple.

```
info = sound_rs.probe("voice.m4a")
print(info["sample_rate"], info["channels"], info["codec"])
```

## load

```
sound_rs.load(file_path: str | os.PathLike[str], sample_rate: int | None = None,
              mono: bool = False, offset: float = 0.0,
              duration: float | None = None) -> tuple[numpy.ndarray, int]
```

Decodes to float32 with shape `(frames, channels)`, returning the array and rate. Optional `sample_rate` resamples, `mono` folds channels, and `offset`/`duration` select a window in seconds. Times must be finite and non-negative; a requested rate must be positive. Requires NumPy. Memory includes the returned audio plus decoder and conversion/resampling temporaries.

Raises `SoundRsError` for an unreadable file or when the build has no NumPy support.

`offset` and `duration` are finite, non-negative seconds. `duration=0` and an `offset` at or past the end both return an empty `(0, channels)` array (after optional channel folding/resampling), not an error or a stale frame. A valid zero-frame WAV written by `write` loads back as `(0, channels)`. A requested `sample_rate` must be positive; invalid options raise `SoundRsError(code="usage")` before file access. `mono=True` averages channels before resampling.

## load_many

```
sound_rs.load_many(paths: Sequence[str | os.PathLike[str]], threads: int | None = None,
                   sample_rate: int | None = None, mono: bool = False,
                   on_error: str = "raise")
    -> list[tuple[numpy.ndarray, int] | None]
```

Decodes in parallel with a Rayon pool, releasing the GIL. Order matches `paths`. Pass a sequence of paths: a bare path string raises a clear `TypeError` instead of being iterated into characters. `threads=None` or `threads=0` uses the automatic worker count and the shared pool; a single path skips pool setup. With `on_error="raise"` the first failure in input order raises; with `on_error="skip"` that slot is `None` and the rest of the batch still decodes. Any other value raises `SoundRsError(code="usage")` before decoding. A requested sample rate must be positive, including for an empty batch. Optional rate and mono conversion apply to every file; the whole batch is retained in memory.

```
clips = sound_rs.load_many(["a.flac", "b.flac"], threads=2, on_error="skip")
good = [clip for clip in clips if clip is not None]
```

## play_array

```
sound_rs.play_array(array: numpy.ndarray, sample_rate: int, layout: str = "channels") -> None
```

Plays a float32 array: `(frames,)` for mono or, by default, `(channels, frames)` for multichannel. Pass `layout="frames"` for `(frames, channels)` — the layout `load` returns. Converts to the device layout and resamples if the rate differs, then blocks until playback ends.

Raises `TypeError` for an unsupported dtype/dimensionality, `SoundRsError(code="usage")` for invalid rates, channel counts or non-finite samples, and `SoundRsError(code="device")` for device failures.

## play_sine_wave

```
sound_rs.play_sine_wave(frequency: float, duration: float, sample_rate: int) -> None
```

Generates a mono sine tone at half scale and plays it. Useful for checking that audio output works at all. Frequency and duration must be finite and non-negative, and the sample rate positive; invalid values raise `SoundRsError(code="usage")` before a device opens.

```
sound_rs.play_sine_wave(440.0, 1.0, 44100)
```

## cli

```
sound_rs.cli() -> int
```

Entry point for the `soundrs` console script; reads `sys.argv` and returns an exit code. You do not call it from Python — see [Command line](cli.html).

## write

```
sound_rs.write(file_path: str | os.PathLike[str], audio, sample_rate: int,
               subtype: str = "pcm16") -> None
```

Writes float32 audio to a WAV file. The array is `(frames,)` for mono or `(frames, channels)` — the same layout `load` returns, so `sound_rs.write(path, *sound_rs.load(src))` round-trips. Samples outside −1…1 are clipped. Subtypes: `pcm16`, `pcm24`, `float32`. Samples must be finite and the rate positive. See [Writing WAV files](writing.html) for memory and RIFF limits.

Writes `.wav`, `.flac` or `.aiff`/`.aif`/`.aifc` (chosen by file extension; pure Rust, no ffmpeg or libsndfile). Subtypes: `pcm16`, `pcm24`, `float32` (FLAC is integer lossless: `pcm16`/`pcm24`). Any other extension raises `SoundRsError` with `code="usage"`. Returns nothing.

The sample rate and channel count must be positive and fit the container header. NaN and infinity, incomplete frames, and files too large for the container are rejected with `code="usage"` before opening the destination. A file-write failure has `code="io"`. Encoding and disk I/O release the GIL after copying the array. Read-only and strided float32 arrays are accepted; float64 remains a `TypeError`.

```
audio, rate = sound_rs.load("take.flac")
sound_rs.write("take.wav", audio, rate, subtype="pcm24")
sound_rs.write("archive.flac", audio, rate, subtype="pcm24")
sound_rs.write("master.aiff", audio, rate, subtype="float32")
```

## WavWriter

```
sound_rs.WavWriter(path, sample_rate: int, channels: int, subtype: str = "pcm16")
```

Incremental WAV writer with bounded memory. It creates `path` (must end in `.wav`), writes a placeholder header, appends complete chunks and rewrites the final RIFF/data sizes on `close()`. Each `write(audio)` takes a 1D mono array (only when the writer has 1 channel) or a 2D `(frames, channels)` float32 array matching the writer's channel count; shape, finite samples and the classic RIFF size limit are validated before writing. `close()` is idempotent; writing after close raises `usage`; I/O failures use `io`.

| Member | Returns | Notes |
|---|---|---|
| path | str | Destination path |
| sample_rate / channels | int | Layout fixed at open |
| subtype | str | pcm16 ,  pcm24  or  float32 |
| frames | int | Frames appended so far |
| closed | bool | True after  close()  or context exit |
| write(audio) | None | Append complete frames |
| close() | None | Write padding and final header sizes |

Use `with sound_rs.WavWriter(...) as w:`; leaving the block finalizes the file even if the body raises. A best-effort header finalization also runs when the object is dropped without `close()`. A crash/kill before finalization leaves an incomplete file; write to a temporary path and rename yourself if atomic replacement matters. `WavWriter` does not encode compressed formats.

```
import numpy as np
import sound_rs

with sound_rs.WavWriter("long.wav", 48000, 2, "pcm24") as writer:
    for block in blocks:                    # (frames, 2) float32 each
        writer.write(block)
    print(writer.frames)
```

## write_bytes

```
sound_rs.write_bytes(
    audio,
    sample_rate: int,
    subtype: str = "pcm16",
    format: str = "wav",
) -> bytes
```

Encodes the same `(frames,)` or `(frames, channels)` float32 input as [write](#write) and returns the complete file as `bytes` in `wav`, `flac` or `aiff` format. Nothing is written to disk. Validation and error codes match `write`; encoding releases the GIL.

```
raw_wav = sound_rs.write_bytes(audio, rate, subtype="pcm24")
raw_flac = sound_rs.write_bytes(audio, rate, subtype="pcm16", format="flac")
```

## load_bytes

```
sound_rs.load_bytes(
    data: bytes,
    sample_rate: int | None = None,
    mono: bool = False,
    offset: float = 0.0,
    duration: float | None = None,
) -> tuple[numpy.ndarray, int]
```

Decodes bytes to a float32 `(frames, channels)` array and its sample rate, with the same optional resampling, mono folding and windowing (`offset`, `duration`) as [load](#load). AAC-in-MP4 priming is read from the buffer's edit list. MP3 uses the same Symphonia path as a full-file `load`. Malformed data can raise `SoundRsError(code="format")`; an unexpected EOF may yield a decodable prefix.

## trim

```
sound_rs.trim(audio, start: int = 0, end: int | None = None) -> numpy.ndarray
```

Keeps the half-open frame range `[start, end)` of a float32 array. `start` and `end` are frame indices, not seconds, and `end` defaults to the frame count. Returns a new array with the same shape layout as the input: 1D stays 1D, 2D `(frames, channels)` stays 2D. The input is never modified.

The range must satisfy `0 <= start <= end <= frames`; an empty range is valid and keeps the channel count. Negative or out-of-range indices and non-finite samples raise `SoundRsError(code="usage")`; float64 input raises `TypeError`. For timed cuts, convert with `int(seconds * rate)`.

```
audio, rate = sound_rs.load("music.flac")
clip = sound_rs.trim(audio, int(10 * rate), int(30 * rate))
print(clip.shape)                          # (frame count, channels)
```

## join

```
sound_rs.join(arrays: Sequence[numpy.ndarray]) -> numpy.ndarray
```

Concatenates float32 arrays in order. Each input is 1D mono or 2D `(frames, channels)`; every input must have the same channel count, which is what lets a 1D mono clip join a `(frames, 1)` array. The result is 1D only when every input is 1D, otherwise 2D `(sum of frames, channels)`. It is a new array; inputs are never modified.

Pass a sequence such as a list or tuple: passing a single NumPy array (any shape) raises `SoundRsError(code="usage")` instead of iterating its rows. An empty sequence or mismatched channel counts also raise `usage`, as do non-finite samples. Empty clips are allowed and contribute zero frames.

```
intro = sound_rs.fade(sound_rs.trim(audio, 0, rate), 0, rate // 4)
outro = sound_rs.fade(sound_rs.trim(audio, 2 * rate, 3 * rate), rate // 4, rate)
clip = sound_rs.join([intro, outro])
```

## gain

```
sound_rs.gain(audio, db: float) -> numpy.ndarray
```

Applies a gain change in decibels — amplitude dB, so every sample is multiplied by `10 ** (db / 20)`. `db = 0` returns a copy, `+6.02` is about 2× and `-6.02` about 0.5×. The value does not change the shape or mutate the input, and there is no clamping here; `write` clips to −1…1 when saving.

`db` and input samples must be finite, and the result must stay finite in float32; otherwise `SoundRsError(code="usage")`.

```
quieter = sound_rs.gain(audio, -3.0)       # −3 dB
assert sound_rs.peak(quieter) < sound_rs.peak(audio)
```

## fade

```
sound_rs.fade(audio, fade_in: int = 0, fade_out: int = 0) -> numpy.ndarray
```

Applies a linear fade over the first `fade_in` frames and the last `fade_out` frames. Both lengths are frame counts; `fade_in + fade_out` must not exceed the frame count. The curve reaches exactly 0 and 1: for a fade of `N > 1` frames the factors are `i / (N − 1)` for fade-in and `(N − 1 − k) / (N − 1)` for fade-out, so the first fade-in sample is 0 and the last faded sample is 0. A one-frame fade mutes that frame (`N = 1` gives factor 0).

All channels of a frame use the same factor. Returns a new array preserving the input shape; negative lengths, overlapping fades and non-finite input raise `SoundRsError(code="usage")`.

```
clip = sound_rs.fade(audio, int(0.5 * rate), int(2 * rate))
```

## normalize

```
sound_rs.normalize(audio, target_peak: float = 1.0) -> numpy.ndarray
```

Scales the whole array by one factor so its largest absolute sample equals `target_peak` within float32 rounding (linear amplitude, default `1.0`; values above 1 exceed full scale). Returns a new array with the same shape. Silent input (peak 0) and empty input are returned unchanged as a copy — normalization never divides by zero.

`target_peak` must be finite and positive in the float32 range; invalid targets and non-finite input raise `SoundRsError(code="usage")`. Typical practice is a target just below full scale, such as `0.9` or roughly `10 ** (-1 / 20)` for −1 dBFS.

```
normalized = sound_rs.normalize(audio, 0.9)
assert abs(sound_rs.peak(normalized) - 0.9) < 1e-6
```

## peak

```
sound_rs.peak(audio) -> float
```

Returns the maximum absolute sample across every frame and channel as a Python float (`0.0` for empty audio), preserving the exact float32 sample value. Finite input is required; NaN or infinity raises `SoundRsError(code="usage")`. This is a peak sample magnitude, not dBFS: convert with `20 * log10(peak)` if needed.

```
import math
import sound_rs

level = sound_rs.peak(audio)
print(level, 20 * math.log10(level) if level else "-inf")
```

## rms

```
sound_rs.rms(audio) -> float
```

Returns the root mean square of all samples across every frame and channel, `sqrt(mean(sample²))`, accumulated in f64 for stability and returned as a Python float with f64 precision (not rounded back through float32). Empty audio and silence return `0.0`. Non-finite input raises `SoundRsError(code="usage")`. RMS is an aggregate across channels; for broadcast loudness use [lufs](#lufs).

```
print(sound_rs.rms(audio))
```

## Mixing, channel tools & silence

```
sound_rs.mix(arrays, gains_db=None, normalize: bool = False) -> numpy.ndarray
sound_rs.overlay(base, overlay, offset: int = 0, gain_db: float = 0.0) -> numpy.ndarray
sound_rs.crossfade(a, b, frames: int, curve: str = "equal_power") -> numpy.ndarray
sound_rs.reverse(audio) -> numpy.ndarray
sound_rs.to_mono(audio) -> numpy.ndarray
sound_rs.to_stereo(audio) -> numpy.ndarray
sound_rs.pan(audio, position: float) -> numpy.ndarray
sound_rs.resample(audio, sample_rate: int, target_rate: int) -> numpy.ndarray
sound_rs.change_speed(audio, speed: float) -> numpy.ndarray
sound_rs.detect_silence(audio, sample_rate: int, threshold_db: float = -40.0, min_silence: float = 0.3) -> list[tuple[int, int]]
sound_rs.trim_silence(audio, sample_rate: int, threshold_db: float = -40.0, pad_frames: int = 0) -> numpy.ndarray
sound_rs.split_on_silence(audio, sample_rate: int, threshold_db: float = -40.0, min_silence: float = 0.3, keep_silence: float = 0.1) -> list[numpy.ndarray]
```

Frame-first multitrack mixing, channel conversion, resampling and silence utilities. `mix` sums clips (upmixing mono to match stereo/multichannel tracks and zero-padding shorter clips) with optional per-track `gains_db` and peak normalization; `overlay` places a clip at frame `offset`; `crossfade` joins clips with `equal_power` or `linear` overlap. `reverse`, `to_mono`, `to_stereo`, `pan` (constant-power stereo `-1..1`), `resample` (rubato FFT) and `change_speed` (`0.0625..16.0`) return new float32 arrays and release the GIL. `detect_silence`, `trim_silence` and `split_on_silence` locate, trim or split audio around silent spans below `threshold_db`.

## Loudness, DSP filters, dynamics & synthesis

```
sound_rs.lufs(audio, sample_rate: int) -> float
sound_rs.normalize_lufs(audio, sample_rate: int, target_lufs: float = -14.0) -> numpy.ndarray
sound_rs.lowpass(audio, sample_rate: int, cutoff_hz: float, q: float = 0.7071) -> numpy.ndarray
sound_rs.highpass(audio, sample_rate: int, cutoff_hz: float, q: float = 0.7071) -> numpy.ndarray
sound_rs.bandpass(audio, sample_rate: int, center_hz: float, q: float = 0.7071) -> numpy.ndarray
sound_rs.notch(audio, sample_rate: int, center_hz: float, q: float = 10.0) -> numpy.ndarray
sound_rs.eq_band(audio, sample_rate: int, freq_hz: float, gain_db: float, q: float = 1.0) -> numpy.ndarray
sound_rs.low_shelf(audio, sample_rate: int, freq_hz: float, gain_db: float, q: float = 0.7071) -> numpy.ndarray
sound_rs.high_shelf(audio, sample_rate: int, freq_hz: float, gain_db: float, q: float = 0.7071) -> numpy.ndarray
sound_rs.dc_remove(audio, sample_rate: int) -> numpy.ndarray
sound_rs.compress(audio, sample_rate: int, threshold_db: float = -20.0, ratio: float = 4.0, attack_ms: float = 10.0, release_ms: float = 100.0, makeup_db: float = 0.0) -> numpy.ndarray
sound_rs.limit(audio, sample_rate: int, ceiling_db: float = -1.0, release_ms: float = 50.0) -> numpy.ndarray
sound_rs.delay(audio, sample_rate: int, delay_ms: float = 250.0, feedback: float = 0.35, mix: float = 0.3) -> numpy.ndarray
sound_rs.sine(frequency: float, duration: float, sample_rate: int = 44100, amplitude: float = 0.5) -> numpy.ndarray
sound_rs.noise(duration: float, sample_rate: int = 44100, color: str = "white", amplitude: float = 0.1, seed: int | None = None) -> numpy.ndarray
sound_rs.silence(duration: float, sample_rate: int = 44100, channels: int = 1) -> numpy.ndarray
sound_rs.chirp(start_freq: float, end_freq: float, duration: float, sample_rate: int = 44100, amplitude: float = 0.5, logarithmic: bool = False) -> numpy.ndarray
```

`lufs` and `normalize_lufs` implement ITU-R BS.1770-4 K-weighted gated integrated loudness (returning `-inf` for silence). `lowpass`, `highpass`, `bandpass`, `notch`, `eq_band`, `low_shelf`, `high_shelf` and `dc_remove` use f64 filter state per channel. `compress`, lookahead `limit` and feedback `delay` process dynamics and time effects in Rust with the GIL released. `sine`, `noise` (`white` or `pink`, deterministic with `seed`), `silence` and `chirp` synthesize float32 signals directly.

## Spectral analysis (STFT, ISTFT, Mel, MFCC)

```
sound_rs.stft(audio, n_fft: int = 2048, hop_length=None, window: str = "hann", center: bool = True) -> numpy.ndarray
sound_rs.istft(spec, hop_length=None, window: str = "hann", center: bool = True, length=None, n_fft=None) -> numpy.ndarray
sound_rs.spectrogram(audio, n_fft: int = 2048, hop_length=None, power: float = 2.0, window: str = "hann", center: bool = True) -> numpy.ndarray
sound_rs.mel_spectrogram(audio, sample_rate: int, n_fft: int = 2048, hop_length=None, n_mels: int = 128, fmin: float = 0.0, fmax=None, power: float = 2.0, window: str = "hann", center: bool = True, db: bool = False) -> numpy.ndarray
sound_rs.mfcc(audio, sample_rate: int, n_mfcc: int = 20, n_fft: int = 2048, hop_length=None, n_mels: int = 128, fmin: float = 0.0, fmax=None, window: str = "hann", center: bool = True) -> numpy.ndarray
```

Real-to-complex FFT analysis via `realfft` with periodic windows (`hann`, `hamming`, `blackman`, `rect`) and reflect padding when `center=True`, matching librosa conventions. `stft` returns `complex64` of shape `(freq_bins, frames)` for 1D or `(channels, freq_bins, frames)` for 2D; `istft` reconstructs float32 audio with COLA window-squared normalization. Pass `n_fft` to `istft` for odd FFT sizes (otherwise it is inferred as `2 * (freq_bins - 1)`). `spectrogram`, `mel_spectrogram` (sparse Slaney-normalized Mel filterbank, optional `db=True`) and `mfcc` (orthonormal Type-II DCT) release the GIL.

## list_devices

```
sound_rs.list_devices() -> list[tuple[int, str, bool]]
```

Output devices as `(index, name, is_default)`. The index is only for display — pass the name to `play_audio` or `Player`.

## Recorder

```
sound_rs.Recorder(device: str | None = None)
```

Opens an input device. Raises `SoundRsError` with `code="device"` when there is no microphone or the OS denies access.

| Member | Returns | Notes |
|---|---|---|
| start() | None | Starts capturing |
| stop() | (ndarray, rate) | Stops and returns what was captured |
| record(seconds) | (ndarray, rate) | start + wait + stop |
| record_to(path, seconds, subtype="pcm16", streaming=False) | None | Capture and write a WAV; path accepts  str  or  os.PathLike , validated with the subtype before capture; limited to 0…3600 seconds.  streaming=True  encodes chunks to a temporary file during capture (bounded memory), finalizes and renames on success, and removes the temp on failure |
| device / sample_rate / channels | str / int / int | Device properties |

## list_input_devices

```
sound_rs.list_input_devices() -> list[tuple[int, str, bool]]
```

Input devices as `(index, name, is_default)`. The name is what `Recorder(device=...)` accepts.

## Decoder

```
sound_rs.Decoder(file_path, block_frames: int = 48000,
                 sample_rate: int | None = None, mono: bool = False)
```

Incremental decoder for files larger than memory. Returns float32 `(frames, channels)` blocks, with the same channel/delay handling as `load`. `sample_rate` resamples with retained filter state and `mono` folds channels. Paths accept `str` or `os.PathLike`.

| Member | Returns | Notes |
|---|---|---|
| sample_rate | int | Output rate after optional resampling |
| channels | int | Output channel count; AAC is primed so this is known before the first read |
| duration | float \| None | Container duration when available |
| position | float | Current output read position in seconds |
| block_frames | int | Default block size used by iteration and  read() |
| read(frames=None) | ndarray | Up to  frames ; empty  (0, channels)  at EOF; releases the GIL; an oversized request that overflows the sample count raises  usage  and leaves the decoder usable |
| seek(seconds) | None | Seeks to  seconds  (finite, non-negative), resets resampler state and clears buffered audio; releases the GIL |
| close() | None | Releases the decoder; later reads or seeks raise  usage |

Iteration returns blocks until EOF. The object is a context manager. A valid zero-frame file yields no blocks. For AAC-in-MP4, the streaming path can trim tail padding that a whole-file `load` may retain.

```
with sound_rs.Decoder("long.flac", block_frames=4800, sample_rate=16000, mono=True) as d:
    for block in d:
        process(block)          # (4800, 1) float32 until the final partial block
```

## Player

```
sound_rs.Player(device: str | None = None)
```

Opens one output stream and keeps it open. Device name matching is exact; the default device is used when omitted. Create, use and destroy it on the same thread. A `with` block stops playback on exit; the device stream closes when the object is destroyed.

### Methods

| Signature | Returns | Notes |
|---|---|---|
| play_file(path) | None | Probes the header, then streams from disk and returns before playback finishes; path accepts  str  or  os.PathLike |
| play_array(array, rate, layout="channels") | None | 1D or 2D float32;  layout="frames"  for  (frames, channels) |
| play_samples(samples, src_channels, sample_rate) | None | Interleaved Python sequence, converted to float32; no NumPy required |
| pause() | None | Position freezes |
| resume() | None | Continues an active source; a finished feed requires begin_feed again |
| stop() | None | Clears source/queue and resets position; keeps device open |
| seek(seconds) | None | Finite file/array target, clamped to known duration; preserves pause |
| wait() | None | Waits for completion/drain or returns while paused/stopped; GIL released |
| enqueue(path) | None | Requires active file source; up to 128 waiting entries; path accepts  str  or  os.PathLike |
| clear_queue() | None | Drops everything queued |
| begin_feed(rate) | None | Switches to samples pushed from Python |
| feed(array) | None | Requires begin_feed; blocks on full ring, times out after five seconds without progress |
| end_feed() | None | No more samples; finishes when the ring drains |

`play_samples` is an existing Python-exposed method. Supply complete interleaved frames: `[left0, right0, left1, right1]` with `src_channels=2`. It copies the input and prepares it for the device, then returns while playback continues. Prefer `play_array` for NumPy arrays.

### Properties

| Name | Type | Notes |
|---|---|---|
| device | str | Name the player opened |
| sample_rate | int | Device rate |
| channels | int | Device channel count |
| volume | float | Read/write, clamped to 0…4 |
| position | float | Seconds played |
| duration | float \| None | Seconds;  None  until known |
| is_playing | bool | True  while a source is active and not paused;  False  once stopped or finished |
| paused | bool | Read-only;  True  after  pause()  until  resume() , and  False  after  stop() |
| queue | list[str] | Paths waiting behind the current track |
| underruns | int | Ring-starvation callbacks after audio started; excludes silence from lock contention |
| latency | float \| None | Last device latency in milliseconds |

```
import sound_rs

with sound_rs.Player() as player:
    player.play_file("track.flac")
    while player.position < 10:
        pass                      # do work while it plays
    player.seek(120.0)
    player.wait()
```

## Exceptions

| Raised by | When |
|---|---|
| SoundRsError | Unreadable file, no output device, device disconnected, stalled stream, no NumPy support |
| TypeError | An array that is not a 1D/2D float32 ndarray |
| OverflowError | Python integer outside a Rust argument's representable range |

`SoundRsError` subclasses `RuntimeError`, so existing `except RuntimeError` handlers keep working.
