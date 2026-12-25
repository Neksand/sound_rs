"""Edge-case regressions found during the 0.9.x audit; no audio device needed."""

import pathlib
import struct
import tempfile
import threading
import unittest

import numpy as np
import sound_rs

FIXTURES = pathlib.Path(__file__).parent / "fixtures"


class EdgeCaseTests(unittest.TestCase):
    def test_load_offset_at_or_past_the_end_is_empty(self):
        for name in ("tone.wav", "tone.flac", "tone.mp3", "tone.m4a"):
            path = FIXTURES / name
            info = sound_rs.probe(path)
            frames = info["frames"]
            rate = info["sample_rate"]
            self.assertIsNotNone(frames, name)
            with self.subTest(fixture=name):
                for offset in (frames / rate, frames / rate + 0.5, 999.0):
                    audio, out_rate = sound_rs.load(path, offset=offset)
                    self.assertEqual(audio.shape, (0, info["channels"]))
                    self.assertEqual(audio.dtype, np.float32)
                    self.assertEqual(out_rate, rate)
                    folded, folded_rate = sound_rs.load(
                        path, offset=offset, sample_rate=16000, mono=True
                    )
                    self.assertEqual(folded.shape, (0, 1))
                    self.assertEqual(folded_rate, 16000)
                    self.assertEqual(folded.dtype, np.float32)

    def test_zero_frame_wav_roundtrips_as_empty_with_layout(self):
        with tempfile.TemporaryDirectory() as directory:
            for array, channels in (
                (np.zeros(0, dtype=np.float32), 1),
                (np.zeros((0, 2), dtype=np.float32), 2),
            ):
                path = pathlib.Path(directory) / f"empty{channels}.wav"
                sound_rs.write(path, array, 44100, subtype="float32")
                self.assertEqual(path.stat().st_size, 44)
                for loaded, rate in (sound_rs.load(path), sound_rs.load_bytes(path.read_bytes())):
                    self.assertEqual(loaded.shape, (0, channels))
                    self.assertEqual(rate, 44100)
                    self.assertEqual(loaded.dtype, np.float32)
                info = sound_rs.probe(path)
                self.assertEqual((info["frames"], info["channels"]), (0, channels))
                self.assertEqual(sound_rs.get_audio_info(path), (44100, channels, 0.0))
                with sound_rs.Decoder(path) as decoder:
                    self.assertEqual(decoder.channels, channels)
                    self.assertEqual(decoder.position, 0.0)
                    self.assertEqual(list(decoder), [])
                    self.assertEqual(decoder.position, 0.0)

    def test_decoder_too_large_read_is_usage_and_keeps_state(self):
        with sound_rs.Decoder(FIXTURES / "tone.wav") as decoder:
            with self.assertRaises(sound_rs.SoundRsError) as raised:
                decoder.read(2**63)
            self.assertEqual(raised.exception.code, "usage")
            self.assertEqual(decoder.read(10).shape, (10, 2))

    def test_decoder_read_releases_gil(self):
        # A long single read must let other Python threads run. Without
        # py.detach the ticker thread cannot make progress until read returns.
        frames = 60 * 48_000
        data_len = frames * 2 * 2
        header = struct.pack(
            "<4sI4s4sIHHIIHH4sI",
            b"RIFF",
            36 + data_len,
            b"WAVE",
            b"fmt ",
            16,
            1,
            2,
            48_000,
            192_000,
            4,
            16,
            b"data",
            data_len,
        )
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / "long.wav"
            path.write_bytes(header + b"\x00" * data_len)
            ticks = [0]
            started = threading.Event()
            stop = threading.Event()

            def tick():
                started.set()
                while not stop.is_set():
                    ticks[0] += 1

            thread = threading.Thread(target=tick)
            thread.start()
            try:
                self.assertTrue(started.wait(5))
                with sound_rs.Decoder(path, block_frames=frames) as decoder:
                    before = ticks[0]
                    block = decoder.read(frames)
                    after = ticks[0]
                self.assertEqual(block.shape, (frames, 2))
                self.assertGreater(
                    after, before, "Decoder.read held the GIL for the whole decode"
                )
            finally:
                stop.set()
                thread.join(5)

    def test_load_many_thread_modes_keep_order_and_samples(self):
        paths = [str(FIXTURES / "tone.wav")] * 3
        expected, rate = sound_rs.load(paths[0])
        for threads in (None, 0, 1, 2):
            with self.subTest(threads=threads):
                pairs = sound_rs.load_many(paths, threads=threads)
                self.assertEqual(len(pairs), 3)
                for audio, out_rate in pairs:
                    self.assertEqual(out_rate, rate)
                    np.testing.assert_array_equal(audio, expected)
        self.assertEqual(len(sound_rs.load_many(paths[:1])), 1)

    def test_load_many_single_path_is_a_clear_type_error(self):
        with self.assertRaises(TypeError) as raised:
            sound_rs.load_many(str(FIXTURES / "tone.wav"))
        self.assertIn("wrap a single path in a list", str(raised.exception))

    def test_rms_returns_f64_precision_and_peak_is_exact_sample(self):
        audio = np.array([3.0, -4.0], dtype=np.float32)
        self.assertEqual(sound_rs.peak(audio), 4.0)
        # sqrt(12.5) = 3.5355339059327378, not its float32 rounding 3.5355339.
        self.assertAlmostEqual(sound_rs.rms(audio), 12.5**0.5, places=14)
        self.assertNotEqual(sound_rs.rms(audio), float(np.float32(12.5**0.5)))

    def test_load_bytes_options_match_load_and_validate_inputs(self):
        for name in ("tone.wav", "tone.flac", "tone.mp3", "tone.m4a"):
            path = FIXTURES / name
            raw = path.read_bytes()
            with self.subTest(fixture=name):
                expected, exp_rate = sound_rs.load(
                    path, sample_rate=16000, mono=True, offset=0.05, duration=0.1
                )
                actual, act_rate = sound_rs.load_bytes(
                    raw, sample_rate=16000, mono=True, offset=0.05, duration=0.1
                )
                self.assertEqual(act_rate, exp_rate)
                np.testing.assert_array_equal(actual, expected)

        raw = (FIXTURES / "tone.wav").read_bytes()
        for kwargs in (
            {"sample_rate": 0},
            {"offset": -0.1},
            {"offset": float("nan")},
            {"duration": -0.1},
            {"duration": float("inf")},
        ):
            with self.subTest(**kwargs), self.assertRaises(sound_rs.SoundRsError) as raised:
                sound_rs.load_bytes(raw, **kwargs)
            self.assertEqual(raised.exception.code, "usage")

    def test_module_metadata_is_available_to_introspection(self):
        self.assertTrue(sound_rs.__doc__)
        self.assertIn("trim", sound_rs.__doc__)
        self.assertIn("trim", sound_rs.__all__)
        self.assertIn("__version__", sound_rs.__all__)
        for name in sound_rs.__all__:
            self.assertTrue(hasattr(sound_rs, name), name)


if __name__ == "__main__":
    unittest.main()
