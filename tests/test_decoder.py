"""Incremental decoder coverage: blocks, resampling, mono and EOF."""

import pathlib
import unittest

import numpy as np

import sound_rs

FIXTURES = pathlib.Path(__file__).parent / "fixtures"


class DecoderTests(unittest.TestCase):
    def test_blocks_match_full_decode(self):
        for name in ("tone.wav", "tone.flac", "tone.m4a", "tone.mp3"):
            path = FIXTURES / name
            with self.subTest(fixture=name):
                full, rate = sound_rs.load(path)
                with sound_rs.Decoder(path, block_frames=1000) as decoder:
                    self.assertEqual(decoder.sample_rate, rate)
                    self.assertEqual(decoder.channels, full.shape[1])
                    self.assertGreater(decoder.duration or 0, 0)
                    blocks = list(decoder)
                self.assertTrue(blocks)
                self.assertTrue(all(block.shape[1] == full.shape[1] for block in blocks))
                self.assertTrue(all(block.dtype == np.float32 for block in blocks))
                decoded = np.concatenate(blocks)
                # AAC-in-MP4 can retain tail padding in the whole-file path;
                # the streaming path trims it. Compare the common prefix.
                common = min(len(decoded), len(full))
                self.assertTrue(np.array_equal(decoded[:common], full[:common]))
                if name != "tone.m4a":
                    self.assertEqual(decoded.shape, full.shape)

    def test_read_returns_requested_sizes_and_empty_eof(self):
        path = FIXTURES / "tone.flac"
        with sound_rs.Decoder(path, block_frames=333) as decoder:
            self.assertEqual(decoder.read(100).shape, (100, 2))
            first = decoder.read(1000)
            self.assertEqual(first.shape, (1000, 2))
            rest = list(decoder)
            self.assertEqual(sum(len(block) for block in rest), 11025 - 1100)
            self.assertEqual(decoder.read(10).shape, (0, 2))
            self.assertEqual(decoder.read(0).shape, (0, 2))

    def test_resampling_and_mono_match_full_decode(self):
        path = FIXTURES / "tone.wav"
        expected, expected_rate = sound_rs.load(path, sample_rate=16000, mono=True)
        with sound_rs.Decoder(path, block_frames=700, sample_rate=16000, mono=True) as decoder:
            self.assertEqual(decoder.sample_rate, 16000)
            self.assertEqual(decoder.channels, 1)
            actual = np.concatenate(list(decoder))
        self.assertEqual(actual.shape, expected.shape)
        self.assertLessEqual(float(np.max(np.abs(actual - expected))), 1e-3)

    def test_closed_decoder_rejects_read(self):
        decoder = sound_rs.Decoder(FIXTURES / "tone.wav")
        decoder.close()
        with self.assertRaises(sound_rs.SoundRsError) as raised:
            decoder.read()
        self.assertEqual(raised.exception.code, "usage")

    def test_invalid_options(self):
        path = FIXTURES / "tone.wav"
        for kwargs in (
            {"block_frames": 0},
            {"sample_rate": 0},
        ):
            with self.subTest(**kwargs), self.assertRaises(sound_rs.SoundRsError) as raised:
                sound_rs.Decoder(path, **kwargs)
            self.assertEqual(raised.exception.code, "usage")

    def test_channel_layout_is_known_before_first_read(self):
        # AAC-in-MP4 has no channel layout in the container; the decoder primes
        # one packet so the public property is not zero.
        with sound_rs.Decoder(FIXTURES / "tone.m4a") as decoder:
            self.assertEqual(decoder.channels, 2)

    def test_seek_and_position_match_full_decode(self):
        path = FIXTURES / "tone.wav"
        full, rate = sound_rs.load(path)
        with sound_rs.Decoder(path, block_frames=700) as decoder:
            self.assertEqual(decoder.position, 0.0)
            head = decoder.read(1000)
            self.assertEqual(head.shape, (1000, full.shape[1]))
            self.assertAlmostEqual(decoder.position, 1000 / rate, places=9)

            decoder.seek(0.1)
            start = round(0.1 * rate)
            self.assertAlmostEqual(decoder.position, start / rate, places=9)
            first = decoder.read(700)
            self.assertEqual(first.shape, (700, full.shape[1]))
            self.assertAlmostEqual(
                decoder.position, (start + 700) / rate, places=9
            )
            tail = np.concatenate(list(decoder))
            combined = np.concatenate([first, tail])
            np.testing.assert_allclose(combined, full[start:], atol=1e-6)
            self.assertAlmostEqual(
                decoder.position, len(full) / rate, places=9
            )

            # Seeking back to zero after EOF rereads the whole file.
            decoder.seek(0.0)
            self.assertEqual(decoder.position, 0.0)
            np.testing.assert_array_equal(np.concatenate(list(decoder)), full)

    def test_seek_before_first_read_and_with_resampling(self):
        path = FIXTURES / "tone.wav"
        full, rate = sound_rs.load(path)
        with sound_rs.Decoder(path, block_frames=700) as decoder:
            decoder.seek(0.1)
            self.assertAlmostEqual(decoder.position, 0.1, places=3)
            block = decoder.read(700)
            self.assertEqual(block.shape, (700, full.shape[1]))
            self.assertAlmostEqual(
                decoder.position, 0.1 + 700 / rate, places=3
            )

        with sound_rs.Decoder(
            path, block_frames=700, sample_rate=16000, mono=True
        ) as decoder:
            self.assertEqual(decoder.position, 0.0)
            first = decoder.read(700)
            self.assertEqual(first.shape, (700, 1))
            self.assertAlmostEqual(decoder.position, 700 / 16000, places=6)
            decoder.seek(0.1)
            self.assertAlmostEqual(decoder.position, 0.1, places=3)
            tail = np.concatenate(list(decoder))
            start = round(0.1 * rate)
            expected_frames = (len(full) - start) * 16000 / rate
            self.assertAlmostEqual(len(tail), expected_frames, delta=2)
            self.assertAlmostEqual(
                decoder.position, 0.1 + len(tail) / 16000, places=2
            )
            decoder.seek(0.05)
            self.assertAlmostEqual(decoder.position, 0.05, places=3)
            self.assertEqual(decoder.read(100).shape, (100, 1))
            self.assertAlmostEqual(
                decoder.position, 0.05 + 100 / 16000, places=3
            )

    def test_seek_validation_and_closed_usage(self):
        path = FIXTURES / "tone.wav"
        _, rate = sound_rs.load(path)
        with sound_rs.Decoder(path) as decoder:
            for seconds in (-0.1, float("nan"), float("inf"), float("-inf")):
                with self.subTest(seconds=seconds):
                    with self.assertRaises(sound_rs.SoundRsError) as raised:
                        decoder.seek(seconds)
                    self.assertEqual(raised.exception.code, "usage")
            # Rejected seeks must leave the read position and stream untouched.
            self.assertEqual(decoder.position, 0.0)
            self.assertEqual(decoder.read(10).shape, (10, 2))
            self.assertAlmostEqual(decoder.position, 10 / rate, places=6)

        decoder = sound_rs.Decoder(path)
        decoder.close()
        self.assertEqual(decoder.position, 0.0)
        with self.assertRaises(sound_rs.SoundRsError) as raised:
            decoder.seek(0.1)
        self.assertEqual(raised.exception.code, "usage")


if __name__ == "__main__":
    unittest.main()
