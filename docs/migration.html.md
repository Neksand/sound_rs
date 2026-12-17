# Coming from another library

Most Python audio code is three lines. Here is what those three lines become when you move from sounddevice, soundfile, pydub or playsound to sound_rs.

## From sounddevice

```
# before
import sounddevice as sd
import soundfile as sf

data, rate = sf.read("track.flac")
sd.play(data, rate)
sd.wait()

# after
import sound_rs

sound_rs.play_audio("track.flac")
```

You lose the array, which you did not need for playback, and gain no ffmpeg and no per-call device setup. If you do need the samples, `sound_rs.load` returns them in the same shape as `sf.read`.

For a persistent stream with pause and seek, `sounddevice` needs an `OutputStream` plus a callback queue; `sound_rs.Player` is that in one object.

## From soundfile

```
# before
import soundfile as sf
data, rate = sf.read("track.m4a", dtype="float32")

# after
import sound_rs
data, rate = sound_rs.load("track.m4a")
```

## From pydub

```
# before — needs an ffmpeg binary on PATH
from pydub import AudioSegment
from pydub.playback import play

segment = AudioSegment.from_file("track.mp3")
play(segment)

# after
import sound_rs

sound_rs.play_audio("track.mp3")
```

No subprocess, no temporary WAV, no ffmpeg install step for your users. Note that pydub's last release is 0.25.1 (March 2021), and it imports the removed `audioop` module on Python 3.13 unless you also install `audioop-lts`. sound_rs covers frame-first trim, join, gain in dB, fade, normalize and peak/RMS levels; the trade is no multitrack mixing/effects chain and no compressed-format export. Converting to WAV is `sound_rs.load()` followed by `sound_rs.write()`, or `soundrs convert in out.wav`.

## From playsound / simpleaudio

```
# before — one shot, no controls, format support varies by platform
from playsound import playsound

playsound("track.mp3")

# after
import sound_rs

sound_rs.play_audio("track.mp3")
```

The wheel includes the same decoder families on each supported platform. The playback wait releases the GIL; device setup and teardown still depend on the backend.

## What you gain, what you give up

|  | sound_rs | soundfile + sounddevice | pydub | playsound / playsound3 |
|---|---|---|---|---|
| Formats | WAV, FLAC, MP3, OGG, M4A/AAC/ALAC, Opus, AIFF, CAF | WAV, FLAC, MP3, OGG; no AAC | anything ffmpeg reads | varies by OS backend |
| External tools | none | libsndfile + PortAudio | ffmpeg binary | OS backend |
| Playback without loading | yes | no | no | yes (one-shot only) |
| Seek, pause, position | yes | custom stream code | no | no |
| Recording | yes | yes | no | no |
| Editing (trim, join, gain, fade, normalize, levels) | yes | no | yes | no |
| Mixing, effects, compressed export | no | no | yes (ffmpeg) | no |
| Platforms | 3, wheels | many, wheels | any with ffmpeg | varies |

Still using one of them? The [FAQ](faq.html#play-mp3) covers the "play MP3 without ffmpeg" and "pydub replacement" questions in one place.
