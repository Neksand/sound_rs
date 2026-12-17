# Editing and levels

Seven frame-first helpers for float32 arrays: trim, join, gain, fade, normalize, peak and rms. Explicit units, new arrays, no hidden mutation, finite-input validation.

## The model

- **Inputs** are float32 arrays in the layout `load` returns: 1D mono `(frames,)` or 2D `(frames, channels)`. A 3D array, an integer/float64 array or a non-array raises `TypeError`.

- **Units are frames.** Lengths and indices are frame counts, not seconds. Convert with `int(seconds * rate)` when you have a rate.

- **Ownership:** every helper returns a new array and never modifies its inputs. 1D input stays 1D; 2D input stays 2D. `join` returns 1D only when every input is 1D.

- **Validation:** non-finite samples (NaN or ±Inf) anywhere in the input, invalid ranges, invalid gains or invalid targets raise `SoundRsError(code="usage")`. Float64 arrays remain a `TypeError`.

- **Empty audio is valid** for trim, fade, gain and normalize (they return an empty array with the right shape); `peak` and `rms` return `0.0`. `join([])` is a usage error.

- **Bulk work releases the GIL** after the array is copied into Rust.

| Function | Result | Changes input? |
|---|---|---|
| trim(audio, start=0, end=None) | new array, same layout | no |
| join(arrays) | new array, 1D or 2D by inputs | no |
| gain(audio, db) | new array, same layout | no |
| fade(audio, fade_in=0, fade_out=0) | new array, same layout | no |
| normalize(audio, target_peak=1.0) | new array, same layout | no |
| peak(audio) | float, max \|sample\| | no |
| rms(audio) | float, root mean square | no |

## trim

`trim(audio, start=0, end=None)` keeps the half-open frame range `[start, end)`; `end` defaults to the frame count. The range must satisfy `0 <= start <= end <= frames`. Empty ranges are valid and preserve the channel count.

```
import sound_rs

audio, rate = sound_rs.load("interview.flac")
intro = sound_rs.trim(audio, 0, int(5 * rate))            # first 5 s
answer = sound_rs.trim(audio, int(12.5 * rate), int(30 * rate))
print(intro.shape, answer.shape)
```

## join

`join([clip_a, clip_b, ...])` concatenates clips in order. All inputs must have the same channel count; a 1D mono clip and a `(frames, 1)` array share channel count 1. The result is 1D only when every input is 1D, otherwise 2D `(total_frames, channels)`. Pass a sequence (list or tuple); a bare NumPy array raises `usage` rather than flattening its rows.

```
intro = sound_rs.fade(intro, int(0.3 * rate), int(0.5 * rate))
answer = sound_rs.fade(answer, int(0.2 * rate), int(0.5 * rate))
episode = sound_rs.join([intro, answer])
print(episode.shape, len(episode) == len(intro) + len(answer))
```

## gain

`gain(audio, db)` multiplies every sample by `10 ** (db / 20)`, i.e. amplitude decibels. `+6.02 dB` doubles, `−6.02 dB` halves and `0 dB` returns a copy. There is no clipping in the helper; samples outside −1…1 are clipped only when `write()` encodes integer WAV. Non-finite `db` or a result that would overflow float32 raises `usage`.

```
quieter = sound_rs.gain(episode, -3.0)      # −3 dB
```

## fade

`fade(audio, fade_in=0, fade_out=0)` applies a linear fade over the first `fade_in` and last `fade_out` frames. The two lengths must not overlap: `fade_in + fade_out <= frames`. For `N > 1` frames the factors are `i / (N − 1)` for fade-in and `(N − 1 − k) / (N − 1)` for fade-out, so both curves hit exactly `0` and `1`. A one-frame fade mutes that frame. All channels share the same frame factor.

```
faded = sound_rs.fade(episode, int(0.25 * rate), int(1.0 * rate))
```

## normalize

`normalize(audio, target_peak=1.0)` scales by one factor so the largest absolute sample equals `target_peak` within float32 rounding (linear amplitude). Silent audio has peak 0 and is returned unchanged as a copy; no division by zero occurs. The default target is full scale 1.0; `0.9` leaves headroom and `10 ** (-1 / 20)` is −1 dBFS. `target_peak` must be finite and positive in the float32 range.

```
balanced = sound_rs.normalize(episode, 0.9)
```

## peak and rms

`peak(audio)` returns the maximum absolute sample across every frame and channel, preserving the exact float32 sample value; `rms(audio)` returns `sqrt(mean(sample²))` over all samples, accumulated in f64 and returned with f64 precision (not rounded back to float32). Both return a Python float, `0.0` for empty audio, and raise `usage` for non-finite input. They are sample level measurements, not a loudness standard (LUFS) and not per-channel arrays.

```
import math
import sound_rs

peak = sound_rs.peak(balanced)
rms = sound_rs.rms(balanced)
print(peak, rms, 20 * math.log10(peak) if peak else float("-inf"))
```

## A complete edit

```
import sound_rs

audio, rate = sound_rs.load("raw.flac")                       # (frames, channels)
a = sound_rs.trim(audio, int(2 * rate), int(9 * rate))
b = sound_rs.trim(audio, int(15 * rate), int(20 * rate))
clip = sound_rs.join([a, b])
clip = sound_rs.fade(clip, int(0.3 * rate), int(0.8 * rate))
clip = sound_rs.gain(clip, -1.5)
clip = sound_rs.normalize(clip, 0.9)
print(clip.dtype, clip.shape, sound_rs.peak(clip), sound_rs.rms(clip))
sound_rs.write("edit.wav", clip, rate, subtype="pcm24")
```

## What editing does not cover

- **Whole array in memory.** These helpers operate on decoded float32 arrays; there is no streaming editor and no incremental WAV writer yet.

- **No mixing, effects, time-stretch/pitch or filtering.** Only linear fade, gain, trim, join, normalize and level measurement.

- **WAV output only.** Compression to MP3/FLAC is not included; see [Writing WAV files](writing.html) and [Formats](formats.html).

- **No atomic file writes.** Editing returns arrays; writing them follows the [write validation and failure rules](writing.html#errors).

API signatures are in the [API reference](api.html#trim). For migration from other libraries see [Coming from pydub](migration.html#pydub).
