"""No-device demo: generate audio, probe it, decode/resample it, write WAV, stream blocks.

    python examples/demo.py

Runs without speakers or a microphone — only NumPy and sound_rs.
"""

import os
import tempfile

import numpy as np
import sound_rs

RATE = 44100


def tone(seconds, frequency):
    t = np.arange(int(seconds * RATE), dtype=np.float32) / RATE
    return (0.2 * np.sin(2 * np.pi * frequency * t)).astype(np.float32)


def main():
    print(f"sound_rs {sound_rs.__version__}")
    with tempfile.TemporaryDirectory() as tmp:
        left = tone(1.0, 440.0)
        right = tone(1.0, 660.0)
        stereo = np.stack([left, right], axis=1)       # (frames, channels)

        source = os.path.join(tmp, "tone.wav")
        sound_rs.write(source, stereo, RATE, subtype="pcm24")
        print("wrote", source, stereo.shape, "float32 input -> pcm24 WAV")

        info = sound_rs.probe(source)
        print("probe:", info["codec"], info["sample_rate"], "Hz", info["channels"], "ch")

        audio, rate = sound_rs.load(source)
        print("load:", audio.shape, audio.dtype, rate, "Hz")

        mono16k, rate = sound_rs.load(source, sample_rate=16000, mono=True)
        print("resampled:", mono16k.shape, rate, "Hz")

        clip = sound_rs.trim(audio, RATE // 2, RATE)          # frame range, not seconds
        clip = sound_rs.fade(clip, RATE // 8, RATE // 8)
        clip = sound_rs.gain(clip, -6.0)
        clip = sound_rs.normalize(clip, 0.9)
        print(
            "edited:",
            clip.shape,
            "peak",
            round(sound_rs.peak(clip), 4),
            "rms",
            round(sound_rs.rms(clip), 4),
        )
        print("joined:", sound_rs.join([clip, clip]).shape)

        blocks = sum(1 for _ in sound_rs.Decoder(source, block_frames=4096))
        print("Decoder blocks (4096 frames each):", blocks)

        pairs = sound_rs.load_many([source, source], mono=True)
        print("load_many:", len(pairs), "files,", pairs[0][0].shape)

        raw = sound_rs.write_bytes(mono16k, rate, subtype="float32")
        print("write_bytes:", len(raw), "bytes of WAV")


if __name__ == "__main__":
    main()
