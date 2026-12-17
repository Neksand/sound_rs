# Writing WAV files

`write` saves a float32 array as a WAV file. It accepts the `(frames, channels)` layout returned by `load`, or a one-dimensional mono array. It requires NumPy.

```
import sound_rs

audio, rate = sound_rs.load("source.flac")
sound_rs.write("copy.wav", audio, rate, subtype="pcm24")
```

## Subtypes and sample values

| Subtype | Encoding | Bytes per sample |
|---|---|---|
| pcm16 | Signed 16-bit PCM (default) | 2 |
| pcm24 | Signed 24-bit PCM | 3 |
| float32 | 32-bit IEEE float | 4 |

All three accept finite float32 samples and clip values outside −1…1. Integer PCM quantizes the samples; no dither is added. Strided and read-only arrays are accepted through a checked copy. Float64 input is rejected rather than converted silently.

## Validation and errors

The destination must have a `.wav` extension, the rate must be positive, and the channel count and byte rate must fit the WAV header. Invalid values or unsupported subtypes raise `SoundRsError(code="usage")` before opening the destination. File creation/write failures use `code="io"`; Python dtype or integer conversion can raise `TypeError` or `OverflowError`.

An existing destination is overwritten. Writes are not atomic: an I/O failure can leave an incomplete file. The format is classic RIFF WAV, not RF64; files beyond its size limits are rejected.

## Saving a recording

```
import sound_rs

with sound_rs.Recorder() as recorder:
    recorder.record_to("take.wav", 5.0, subtype="pcm16")
```

`record_to` captures into memory and then calls the WAV writer; pass `streaming=True` to encode chunks to a temporary file during capture, with bounded memory. See [capture limits](recording.html#limits).

## Incremental writing: WavWriter

For output built in chunks, `sound_rs.WavWriter` writes a placeholder header, appends encoded frames with one small buffer and rewrites the final RIFF/data sizes on `close()`. Use it as a context manager; leaving the block finalizes the file (it also best-effort finalizes when dropped). Each `write(audio)` validates channel count, complete frames, finite samples and the classic RIFF size limit before writing. I/O failures raise `SoundRsError(code="io")`. A crash before `close()` leaves an incomplete file; write to a temp path and rename yourself if you need crash-atomic replacement.

```
import sound_rs

with sound_rs.WavWriter("long.wav", 48000, 2, "pcm24") as writer:
    for block in blocks:                  # (frames, 2) float32
        writer.write(block)
print(writer.frames, writer.closed)
```

## Memory and concurrency

`write` copies the input and builds the complete encoded WAV buffer before writing it; budget for the array, copied samples and encoded bytes together. Use `WavWriter` or `record_to(streaming=True)` for bounded-memory writing. Encoding and file I/O release the GIL after Python array preparation. Compressed output is not implemented.
