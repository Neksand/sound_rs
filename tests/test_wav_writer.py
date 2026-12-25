"""Incremental WavWriter tests; no audio device needed."""

import gc
import pathlib
import tempfile
import unittest

import numpy as np
import sound_rs


class WavWriterTests(unittest.TestCase):
    def setUp(self):
        self._directory = tempfile.TemporaryDirectory()
        self.addCleanup(self._directory.cleanup)
        self.directory = pathlib.Path(self._directory.name)

    def assert_code(self, code, function, *args, **kwargs):
        with self.assertRaises(sound_rs.SoundRsError) as raised:
            function(*args, **kwargs)
        self.assertEqual(raised.exception.code, code)

    def test_chunked_output_matches_one_shot_write_bytes(self):
        for channels, frames in ((1, 7), (2, 5), (3, 4)):
            for subtype in ("pcm16", "pcm24", "float32"):
                if channels == 1:
                    audio = (np.arange(frames, dtype=np.float32) / 10.0 - 0.3)
                else:
                    audio = (
                        np.arange(frames * channels, dtype=np.float32).reshape(frames, channels)
                        / 20.0
                        - 0.4
                    )
                path = self.directory / f"stream-{channels}-{subtype}.wav"
                split = max(1, frames // 2)
                with sound_rs.WavWriter(path, 48000, channels, subtype) as writer:
                    self.assertEqual(writer.path, str(path))
                    self.assertEqual((writer.sample_rate, writer.channels), (48000, channels))
                    self.assertEqual(writer.subtype, subtype)
                    self.assertFalse(writer.closed)
                    writer.write(audio[:split])
                    writer.write(audio[split:])
                    self.assertEqual(writer.frames, frames)
                    self.assertFalse(writer.closed)
                self.assertTrue(writer.closed)
                writer.close()  # idempotent
                expected = sound_rs.write_bytes(audio, 48000, subtype=subtype)
                self.assertEqual(path.read_bytes(), expected)
                loaded, rate = sound_rs.load(path)
                self.assertEqual(rate, 48000)
                self.assertEqual(loaded.shape, (frames, channels))

    def test_empty_writer_and_context_exception_finalize(self):
        path = self.directory / "empty.wav"
        with sound_rs.WavWriter(path, 44100, 2, "float32") as writer:
            self.assertEqual(writer.frames, 0)
        self.assertEqual(path.stat().st_size, 44)
        loaded, rate = sound_rs.load(path)
        self.assertEqual((loaded.shape, rate), ((0, 2), 44100))

        path = self.directory / "partial.wav"
        with self.assertRaises(RuntimeError):
            with sound_rs.WavWriter(path, 44100, 1) as writer:
                writer.write(np.ones(5, dtype=np.float32) * 0.25)
                raise RuntimeError("stop here")
        self.assertTrue(writer.closed)
        loaded, rate = sound_rs.load(path)
        self.assertEqual((loaded.shape, rate), ((5, 1), 44100))
        self.assertAlmostEqual(float(loaded[2, 0]), 0.25, places=3)

    def test_invalid_arguments_and_closed_or_bad_writes(self):
        path = self.directory / "ok.wav"
        self.assert_code("usage", sound_rs.WavWriter, self.directory / "bad.flac", 44100, 1)
        self.assert_code("usage", sound_rs.WavWriter, path, 0, 1)
        self.assert_code("usage", sound_rs.WavWriter, path, 44100, 0)
        self.assert_code("usage", sound_rs.WavWriter, path, 44100, 1, "mp3")
        with self.assertRaises(TypeError):
            sound_rs.WavWriter(path, 44100, 1).write(np.ones(2, dtype=np.float64))

        stereo = self.directory / "stereo.wav"
        with sound_rs.WavWriter(stereo, 44100, 2) as writer:
            writer.write(np.ones((3, 2), dtype=np.float32))
            before = writer.frames
            self.assert_code("usage", writer.write, np.ones(3, dtype=np.float32))
            self.assert_code("usage", writer.write, np.ones((3, 3), dtype=np.float32))
            bad = np.ones((3, 2), dtype=np.float32)
            bad[1, 1] = np.nan
            self.assert_code("usage", writer.write, bad)
            self.assertEqual(writer.frames, before)
            writer.write(np.ones((2, 2), dtype=np.float32))
        self.assert_code("usage", writer.write, np.ones((1, 2), dtype=np.float32))
        loaded, _ = sound_rs.load(stereo)
        self.assertEqual(loaded.shape, (5, 2))

    def test_write_failures_use_io_and_destination_errors(self):
        directory = self.directory / "taken.wav"
        directory.mkdir()
        self.assert_code("io", sound_rs.WavWriter, directory, 44100, 1)
        missing = self.directory / "missing" / "out.wav"
        self.assert_code("io", sound_rs.WavWriter, missing, 44100, 1)

    def test_drop_finalizes_best_effort(self):
        path = self.directory / "dropped.wav"
        writer = sound_rs.WavWriter(path, 8000, 1)
        writer.write(np.full(4, 0.5, dtype=np.float32))
        del writer
        gc.collect()
        loaded, rate = sound_rs.load(path)
        self.assertEqual((loaded.shape, rate), ((4, 1), 8000))
        self.assertAlmostEqual(float(loaded[0, 0]), 0.5, places=3)

    def test_write_streams_same_bytes_as_write_bytes(self):
        for channels, frames in ((1, 0), (1, 7), (2, 0), (2, 5), (3, 4)):
            for subtype in ("pcm16", "pcm24", "float32"):
                if channels == 1:
                    audio = np.arange(frames, dtype=np.float32) / 10.0 - 0.3
                else:
                    audio = (
                        np.arange(frames * channels, dtype=np.float32).reshape(frames, channels)
                        / 20.0
                        - 0.4
                    )
                path = self.directory / f"write-{channels}-{frames}-{subtype}.wav"
                sound_rs.write(path, audio, 48000, subtype=subtype)
                self.assertEqual(
                    path.read_bytes(),
                    sound_rs.write_bytes(audio, 48000, subtype=subtype),
                )


if __name__ == "__main__":
    unittest.main()
