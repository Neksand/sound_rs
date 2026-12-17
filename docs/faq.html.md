# Troubleshooting and FAQ

Common questions — including playing MP3 without ffmpeg and moving from pydub — plus what to check when there is no sound, no device, or a call that blocks longer than expected.

## No sound

- `sound_rs.list_devices()` — if the list is empty, the OS sees no output device.

- `sound_rs.play_sine_wave(440.0, 1.0, 44100)` — if this is silent, the problem is the device, not the file.

- Check the system volume and the default output device; the player follows the OS default.

- On macOS, the terminal or IDE may need microphone/audio permission for output routing in some sandboxed setups.

## The device is busy

`SoundRsError: Cannot open output stream` usually means another application holds the device in exclusive mode — a DAW, a call, or another Python process with an open player. Close one player before opening another, or use a different device:

```
import sound_rs

print(sound_rs.list_devices())
sound_rs.play_audio("track.mp3", device="Built-in Audio Analog Stereo")
```

## Linux: ALSA and PipeWire

Playback goes through ALSA. On PipeWire systems install `pipewire-alsa`; on PulseAudio systems install `pulseaudio-alsa`, so ALSA has a bridge to the sound server.

In a container there is no sound server and no device: that is expected. Use `load` for decoding — it needs no audio device.

## Why the first play is slow

`play_audio` and `play_array` open the output device on every call: roughly 0.1–0.2 s before the first sample. `Player` opens it once, which brings the overhead down to about 30 ms.

```
with sound_rs.Player() as player:
    player.play_file("a.flac"); player.wait()
    player.play_file("b.flac"); player.wait()   # no device setup
```

## The call blocks forever

It should not. Playback without progress for two seconds raises `SoundRsError: Playback stalled` instead of hanging. If you see it, the device probably disappeared — reopen the player and retry.

If you need playback in the background, use a thread or `Player.play_file`, which already returns immediately.

## Jupyter and notebooks

Blocking calls work, but a long track freezes the cell. Use the player:

```
player = sound_rs.Player()
player.play_file("lecture.mp3")
# the cell returns; more code runs while it plays
player.position
```

## asyncio

`play_audio` and `wait` release the GIL but they are still blocking calls. Off-load them:

```
import asyncio
import sound_rs

await asyncio.to_thread(sound_rs.play_audio, "track.flac")
```

## MP3 samples do not line up with another library

All MP3 paths now use Symphonia, and the tested fixture aligns with ffmpeg at lag 0. The old minimp3 path had a 47-sample offset; that decoder is gone. Remaining differences depend on the other library's gapless handling. See [Formats and gapless](formats.html#gapless).

## "Input must be a 1D or 2D numpy array of float32"

NumPy's maths returns float64 by default:

```
samples = (0.2 * np.sin(2 * np.pi * 440 * np.arange(48000) / 48000))
samples = samples.astype(np.float32)          # required
sound_rs.play_array(samples, 48000)
```

## Intel Macs, ARM Linux and other platforms

Wheels cover Linux x86_64 and aarch64 (glibc), Linux x86_64 (musl), Windows amd64, macOS arm64 and macOS Intel. Other platforms build from source, which needs Rust and the ALSA development headers on Linux. `pip install sound_rs --no-binary sound_rs` forces that path if a stale wheel is being picked up.

## How do I play an MP3 in Python without ffmpeg?

```bash
pip install sound_rs
```

```
import sound_rs

sound_rs.play_audio("track.mp3")
```

MP3, FLAC, WAV, OGG/Vorbis, M4A/AAC/ALAC, Opus, AIFF and CAF decoders are compiled into the wheel. Nothing is spawned as a subprocess and no ffmpeg binary is needed. Use `sound_rs.Player` for pause, seek and volume, or `sound_rs.load` to get a float32 NumPy array.

## Is sound_rs a pydub replacement?

For playback, decoding, recording, WAV output and single-clip editing, yes — and it does not need ffmpeg. `trim`, `join`, `gain`, `fade`, `normalize`, `peak` and `rms` cover the common cut and level jobs. The trade is no multitrack mixing/effects chain and no MP3/FLAC export; it writes WAV (PCM16, PCM24, float32). For those workflows pydub or a DAW with ffmpeg remains the right tool. For the common cases see the [pydub migration recipe](migration.html#pydub) and [Editing and levels](editing.html).

## How do I trim, fade or normalize audio in Python?

```
import sound_rs

audio, rate = sound_rs.load("track.flac")
clip = sound_rs.trim(audio, int(5 * rate), int(20 * rate))   # frames
clip = sound_rs.fade(clip, int(0.25 * rate), int(1 * rate))  # linear, frame counts
clip = sound_rs.normalize(clip, 0.9)                         # peak to 0.9
sound_rs.write("clip.wav", clip, rate, subtype="pcm24")
```

All editing helpers work in frames, return new float32 arrays with the same shape layout and reject non-finite samples with `SoundRsError(code="usage")`. See [Editing and levels](editing.html).

## How do I convert an audio file to WAV?

```bash
soundrs convert track.m4a track.wav --subtype pcm24
```

```
import sound_rs

audio, rate = sound_rs.load("track.m4a")
sound_rs.write("track.wav", audio, rate, subtype="pcm24")
```

## Do I need NumPy?

Array APIs (`load`, `write`, `play_array`, `Recorder.record`) need NumPy; install it with `pip install 'sound_rs[numpy]'`. `play_audio`, `Player.play_file`, `probe`, the CLI and the MCP server are usable without writing any array code.
