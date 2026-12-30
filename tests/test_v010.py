"""0.10.0 bindings tests: multi-format writes, mixing, DSP, spectral, contracts."""

import math
import pathlib
import tempfile
import unittest

import numpy as np
import sound_rs

NEW_FUNCTIONS = [
    "mix",
    "overlay",
    "crossfade",
    "reverse",
    "to_mono",
    "to_stereo",
    "pan",
    "resample",
    "change_speed",
    "detect_silence",
    "trim_silence",
    "split_on_silence",
    "lufs",
    "normalize_lufs",
    "lowpass",
    "highpass",
    "bandpass",
    "notch",
    "eq_band",
    "low_shelf",
    "high_shelf",
    "dc_remove",
    "compress",
    "limit",
    "delay",
    "sine",
    "noise",
    "silence",
    "chirp",
    "stft",
    "istft",
    "spectrogram",
    "mel_spectrogram",
    "mfcc",
]


def tone(frequency, sample_rate, frames, amplitude=0.5):
    t = np.arange(frames, dtype=np.float64) / sample_rate
    return (amplitude * np.sin(2.0 * np.pi * frequency * t)).astype(np.float32)


def db_factor(db):
    return 10.0 ** (db / 20.0)


class V010TestCase(unittest.TestCase):
    def assert_code(self, code, function, *args, **kwargs):
        with self.assertRaises(sound_rs.SoundRsError) as raised:
            function(*args, **kwargs)
        self.assertEqual(raised.exception.code, code)

    def assert_array_contract(self, result, expected_shape):
        self.assertIsInstance(result, np.ndarray)
        self.assertEqual(result.dtype, np.float32)
        self.assertEqual(result.shape, expected_shape)


class MultiFormatWriteTests(V010TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = pathlib.Path(self.directory.name)
        rate = 16000
        frames = 2400
        left = tone(440.0, rate, frames, 0.4)
        right = tone(660.0, rate, frames, 0.3)
        self.rate = rate
        self.mono = left
        self.stereo = np.stack([left, right], axis=1).astype(np.float32)

    def test_file_and_bytes_roundtrips_for_every_format(self):
        cases = [
            ("wav", "pcm16", 1e-4),
            ("wav", "pcm24", 1e-5),
            ("wav", "float32", 1e-7),
            ("flac", "pcm16", 1e-4),
            ("flac", "pcm24", 1e-5),
            ("aiff", "pcm16", 1e-4),
            ("aiff", "pcm24", 1e-5),
            ("aiff", "float32", 1e-7),
        ]
        for fmt, subtype, tolerance in cases:
            with self.subTest(format=fmt, subtype=subtype):
                path = self.root / f"out-{fmt}-{subtype}.{fmt}"
                sound_rs.write(str(path), self.stereo, self.rate, subtype)
                file_bytes = path.read_bytes()
                encoded = sound_rs.write_bytes(
                    self.stereo, self.rate, subtype=subtype, format=fmt
                )
                self.assertIsInstance(encoded, bytes)
                self.assertEqual(file_bytes, encoded)
                if fmt == "wav":
                    self.assertEqual(file_bytes[:4], b"RIFF")
                elif fmt == "flac":
                    self.assertEqual(file_bytes[:4], b"fLaC")
                else:
                    self.assertEqual(file_bytes[:4], b"FORM")
                    self.assertEqual(
                        file_bytes[8:12], b"AIFC" if subtype == "float32" else b"AIFF"
                    )
                    if subtype == "float32":
                        self.assertIn(b"fl32", file_bytes[:64])

                loaded, rate = sound_rs.load(path)
                self.assertEqual(rate, self.rate)
                self.assertEqual(loaded.shape, self.stereo.shape)
                self.assertEqual(loaded.dtype, np.float32)
                if tolerance <= 1e-7:
                    np.testing.assert_array_equal(loaded, self.stereo)
                else:
                    np.testing.assert_allclose(loaded, self.stereo, atol=tolerance)

                decoded_bytes, byte_rate = sound_rs.load_bytes(encoded)
                self.assertEqual(byte_rate, self.rate)
                np.testing.assert_array_equal(decoded_bytes, loaded)

    def test_mono_and_aif_extension_aliases(self):
        mono_path = self.root / "mono.flac"
        sound_rs.write(mono_path, self.mono, self.rate, "pcm16")
        loaded, rate = sound_rs.load(mono_path)
        self.assertEqual((rate, loaded.shape), (self.rate, (self.mono.size, 1)))
        np.testing.assert_allclose(loaded[:, 0], self.mono, atol=1e-4)

        for extension in ("aif", "aiff", "aifc"):
            path = self.root / f"alias.{extension}"
            sound_rs.write(path, self.stereo, self.rate, "pcm16")
            loaded, rate = sound_rs.load(path)
            self.assertEqual((rate, loaded.shape), (self.rate, self.stereo.shape))
            np.testing.assert_allclose(loaded, self.stereo, atol=1e-4)

    def test_write_bytes_defaults_to_wav_and_accepts_format_alias(self):
        default = sound_rs.write_bytes(self.mono, self.rate, "float32")
        self.assertEqual(default[:4], b"RIFF")
        decoded, rate = sound_rs.load_bytes(default)
        self.assertEqual(rate, self.rate)
        np.testing.assert_array_equal(decoded[:, 0], self.mono)

        alias = sound_rs.write_bytes(self.stereo, self.rate, "pcm16", format="aif")
        self.assertEqual(alias[:4], b"FORM")

    def test_format_and_subtype_errors_leave_destination_untouched(self):
        sentinel = b"existing file must survive rejected input"
        flac = self.root / "out.flac"
        flac.write_bytes(sentinel)
        self.assert_code("usage", sound_rs.write, str(flac), self.stereo, self.rate, "float32")
        self.assertEqual(flac.read_bytes(), sentinel)
        self.assert_code(
            "usage", sound_rs.write_bytes, self.stereo, self.rate, "float32", format="flac"
        )

        bad = self.root / "out.mp3"
        bad.write_bytes(sentinel)
        self.assert_code("usage", sound_rs.write, str(bad), self.stereo, self.rate)
        self.assertEqual(bad.read_bytes(), sentinel)
        self.assert_code("usage", sound_rs.write_bytes, self.stereo, self.rate, format="mp3")
        self.assert_code("usage", sound_rs.write_bytes, self.stereo, self.rate, "mp3")
        self.assert_code("usage", sound_rs.write, str(self.root / "x.flac"), self.stereo, self.rate, "mp3")

    def test_write_dtype_and_io_errors(self):
        with self.assertRaises(TypeError):
            sound_rs.write(str(self.root / "x.wav"), self.stereo.astype(np.float64), self.rate)
        with self.assertRaises(TypeError):
            sound_rs.write_bytes(self.stereo.astype(np.float64), self.rate)
        self.assert_code("usage", sound_rs.write, str(self.root / "x.flac"), self.mono, 0)
        self.assert_code("usage", sound_rs.write_bytes, self.mono, 0, format="flac")
        missing_flac = self.root / "missing" / "out.flac"
        self.assert_code("io", sound_rs.write, missing_flac, self.stereo, self.rate)
        missing_wav = self.root / "missing" / "out.wav"
        self.assert_code("io", sound_rs.write, missing_wav, self.stereo, self.rate)


class EditV010Tests(V010TestCase):
    def test_mix_gains_shapes_and_normalize(self):
        a = np.array([0.25, -0.5], dtype=np.float32)
        b = np.array([0.5, 0.5], dtype=np.float32)
        mixed = sound_rs.mix([a, b])
        self.assert_array_contract(mixed, (2,))
        np.testing.assert_array_equal(mixed, np.array([0.75, 0.0], dtype=np.float32))

        gained = sound_rs.mix([a, b], gains_db=[-6.020599913279624, 0.0])
        np.testing.assert_allclose(
            gained, np.array([0.625, 0.25], dtype=np.float32), atol=1e-6
        )

        longer = np.array([0.5, 0.25, -0.25], dtype=np.float32)
        extended = sound_rs.mix([a, longer])
        self.assertEqual(extended.shape, (3,))
        np.testing.assert_allclose(extended, [0.75, -0.25, -0.25], atol=1e-6)

        normalized = sound_rs.mix([a, longer], normalize=True)
        self.assertAlmostEqual(float(np.max(np.abs(normalized))), 1.0, places=6)

        stereo = np.array([[0.1, 0.2], [0.3, 0.4]], dtype=np.float32)
        wide = sound_rs.mix([a, stereo])
        self.assertEqual(wide.shape, (2, 2))
        np.testing.assert_allclose(
            wide, [[0.35, 0.45], [-0.2, -0.1]], atol=1e-6
        )

        column = np.array([[0.5], [0.25]], dtype=np.float32)
        both_column = sound_rs.mix([column, column])
        self.assertEqual(both_column.shape, (2, 1))
        np.testing.assert_allclose(both_column, [[1.0], [0.5]], atol=1e-6)

        original = a.copy()
        sound_rs.mix([a, b])
        np.testing.assert_array_equal(a, original)

        self.assert_code("usage", sound_rs.mix, np.ones(2, dtype=np.float32))
        self.assert_code("usage", sound_rs.mix, [a], gains_db=[0.0, 0.0])
        self.assert_code("usage", sound_rs.mix, [])
        self.assert_code("usage", sound_rs.mix, [a, b], gains_db=[float("nan"), 0.0])

    def test_overlay_dimensions_offset_and_gain(self):
        base = np.array([0.1, 0.2, 0.3], dtype=np.float32)
        over = np.array([0.5, 0.5], dtype=np.float32)
        result = sound_rs.overlay(base, over, offset=1)
        self.assert_array_contract(result, (3,))
        np.testing.assert_allclose(result, [0.1, 0.7, 0.8], atol=1e-6)

        extended = sound_rs.overlay(np.array([0.1, 0.2], dtype=np.float32), np.full(3, 0.5, dtype=np.float32), offset=2)
        np.testing.assert_allclose(extended, [0.1, 0.2, 0.5, 0.5, 0.5], atol=1e-6)

        gained = sound_rs.overlay(np.zeros(2, dtype=np.float32), np.ones(2, dtype=np.float32), gain_db=-6.020599913279624)
        np.testing.assert_allclose(gained, [0.5, 0.5], atol=1e-6)

        stereo_over = np.array([[0.5, 0.0], [0.0, 0.5]], dtype=np.float32)
        base_mono = np.full(2, 0.25, dtype=np.float32)
        wide = sound_rs.overlay(base_mono, stereo_over)
        self.assert_array_contract(wide, (2, 2))
        np.testing.assert_allclose(wide, [[0.75, 0.25], [0.25, 0.75]], atol=1e-6)

        column = np.full((2, 1), 0.25, dtype=np.float32)
        column_over = np.full((2, 1), 0.5, dtype=np.float32)
        result_column = sound_rs.overlay(column, column_over)
        self.assertEqual(result_column.shape, (2, 1))
        np.testing.assert_allclose(result_column, [[0.75], [0.75]], atol=1e-6)

        self.assert_code("usage", sound_rs.overlay, base, over, offset=-1)
        self.assert_code(
            "usage",
            sound_rs.overlay,
            np.ones((2, 2), dtype=np.float32),
            np.ones((2, 3), dtype=np.float32),
        )

    def test_crossfade_curves_and_validation(self):
        a = np.ones(4, dtype=np.float32)
        b = np.zeros(4, dtype=np.float32)
        linear = sound_rs.crossfade(a, b, 2, curve="linear")
        self.assert_array_contract(linear, (6,))
        np.testing.assert_allclose(linear, [1.0, 1.0, 1.0, 0.0, 0.0, 0.0], atol=1e-6)

        overlap = sound_rs.crossfade(a, a, 3, curve="linear")
        self.assertEqual(overlap.shape, (5,))
        self.assertAlmostEqual(float(overlap[2]), 1.0, places=6)
        equal_power = sound_rs.crossfade(a, a, 3, curve="equal_power")
        self.assertAlmostEqual(float(equal_power[2]), math.sqrt(2.0), places=5)

        joined = sound_rs.crossfade(a, b, 0)
        self.assertEqual(joined.shape, (8,))
        np.testing.assert_array_equal(joined, np.concatenate([a, b]))

        stereo = np.stack([a, b], axis=1)
        stereo_result = sound_rs.crossfade(stereo, stereo, 2)
        self.assert_array_contract(stereo_result, (6, 2))

        self.assert_code("usage", sound_rs.crossfade, a, b, -1)
        self.assert_code("usage", sound_rs.crossfade, a, b, 2, curve="bad")
        self.assert_code("usage", sound_rs.crossfade, a, b, 5)
        self.assert_code("usage", sound_rs.crossfade, a, stereo, 1)

    def test_reverse_mono_stereo_and_validation(self):
        mono = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
        reversed_mono = sound_rs.reverse(mono)
        self.assert_array_contract(reversed_mono, (4,))
        np.testing.assert_array_equal(reversed_mono, [4.0, 3.0, 2.0, 1.0])
        self.assertIsNot(reversed_mono, mono)
        np.testing.assert_array_equal(mono, [1.0, 2.0, 3.0, 4.0])

        stereo = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32)
        reversed_stereo = sound_rs.reverse(stereo)
        self.assert_array_contract(reversed_stereo, (3, 2))
        np.testing.assert_array_equal(reversed_stereo, stereo[::-1])
        self.assert_code("usage", sound_rs.reverse, np.array([np.nan], dtype=np.float32))

    def test_to_mono_and_to_stereo(self):
        stereo = np.array([[1.0, 3.0], [2.0, 4.0]], dtype=np.float32)
        mono = sound_rs.to_mono(stereo)
        self.assert_array_contract(mono, (2, 1))
        np.testing.assert_allclose(mono[:, 0], [2.0, 3.0], atol=1e-6)

        mono_1d = np.array([0.5, -0.5], dtype=np.float32)
        kept = sound_rs.to_mono(mono_1d)
        self.assert_array_contract(kept, (2,))
        np.testing.assert_array_equal(kept, mono_1d)

        three = np.array([[0.0, 3.0, 6.0], [3.0, 3.0, 3.0]], dtype=np.float32)
        folded = sound_rs.to_mono(three)
        self.assert_array_contract(folded, (2, 1))
        np.testing.assert_allclose(folded[:, 0], [3.0, 3.0], atol=1e-6)

        as_stereo = sound_rs.to_stereo(mono_1d)
        self.assert_array_contract(as_stereo, (2, 2))
        np.testing.assert_array_equal(as_stereo, [[0.5, 0.5], [-0.5, -0.5]])

        stereo_copy = sound_rs.to_stereo(stereo)
        self.assert_array_contract(stereo_copy, (2, 2))
        np.testing.assert_array_equal(stereo_copy, stereo)

        column = np.array([[0.25], [0.5]], dtype=np.float32)
        from_column = sound_rs.to_stereo(column)
        self.assert_array_contract(from_column, (2, 2))
        np.testing.assert_array_equal(from_column, [[0.25, 0.25], [0.5, 0.5]])

        self.assert_code("usage", sound_rs.to_stereo, three)
        self.assert_code("usage", sound_rs.to_mono, np.array([np.inf], dtype=np.float32))

    def test_pan_equal_power_and_stereo_balance(self):
        mono = np.array([1.0], dtype=np.float32)
        center = sound_rs.pan(mono, 0.0)
        self.assert_array_contract(center, (1, 2))
        root_half = math.sqrt(0.5)
        np.testing.assert_allclose(center, [[root_half, root_half]], atol=1e-6)

        left = sound_rs.pan(mono, -1.0)
        np.testing.assert_allclose(left, [[1.0, 0.0]], atol=1e-6)
        right = sound_rs.pan(mono, 1.0)
        np.testing.assert_allclose(right, [[0.0, 1.0]], atol=1e-6)

        stereo = np.array([[1.0, 1.0], [0.5, 0.5]], dtype=np.float32)
        passthrough = sound_rs.pan(stereo, 0.0)
        self.assert_array_contract(passthrough, (2, 2))
        np.testing.assert_array_equal(passthrough, stereo)
        left_balanced = sound_rs.pan(stereo, -1.0)
        np.testing.assert_allclose(left_balanced, [[1.0, 0.0], [0.5, 0.0]], atol=1e-6)
        right_balanced = sound_rs.pan(stereo, 1.0)
        np.testing.assert_allclose(right_balanced, [[0.0, 1.0], [0.0, 0.5]], atol=1e-6)

        self.assert_code("usage", sound_rs.pan, mono, -1.5)
        self.assert_code("usage", sound_rs.pan, mono, 1.5)
        self.assert_code("usage", sound_rs.pan, mono, float("nan"))
        self.assert_code("usage", sound_rs.pan, np.zeros((2, 3), dtype=np.float32), 0.0)

    def test_resample_and_change_speed(self):
        rate = 8000
        mono = tone(440.0, rate, 4000, 0.5)
        down = sound_rs.resample(mono, rate, 4000)
        self.assert_array_contract(down, (len(down),))
        self.assertLessEqual(abs(len(down) - 2000), 2)
        self.assertGreater(float(np.sqrt(np.mean(down * down))), 0.2)

        stereo = np.stack([mono, -mono], axis=1)
        up = sound_rs.resample(stereo, rate, 16000)
        self.assertEqual(up.dtype, np.float32)
        self.assertEqual(up.ndim, 2)
        self.assertEqual(up.shape[1], 2)
        self.assertLessEqual(abs(up.shape[0] - 8000), 2)

        same = sound_rs.resample(mono, rate, rate)
        np.testing.assert_array_equal(same, mono)

        fast = sound_rs.change_speed(mono, 2.0)
        self.assert_array_contract(fast, (len(fast),))
        self.assertLessEqual(abs(len(fast) - 2000), 2)
        slow = sound_rs.change_speed(stereo, 0.5)
        self.assertEqual(slow.dtype, np.float32)
        self.assertEqual(slow.shape[1], 2)
        self.assertLessEqual(abs(slow.shape[0] - 8000), 2)
        unchanged = sound_rs.change_speed(mono, 1.0)
        np.testing.assert_array_equal(unchanged, mono)

        self.assert_code("usage", sound_rs.resample, mono, 0, 4000)
        self.assert_code("usage", sound_rs.resample, mono, rate, 0)
        self.assert_code("usage", sound_rs.resample, np.array([np.nan], dtype=np.float32), rate, 4000)
        self.assert_code("usage", sound_rs.change_speed, mono, 0.0)
        self.assert_code("usage", sound_rs.change_speed, mono, 16.5)
        self.assert_code("usage", sound_rs.change_speed, mono, float("nan"))
        self.assert_code("usage", sound_rs.change_speed, np.array([np.inf], dtype=np.float32), 2.0)

    @staticmethod
    def silence_pattern():
        silent = np.zeros(200, dtype=np.float32)
        burst = np.full(200, 0.25, dtype=np.float32)
        gap = np.zeros(300, dtype=np.float32)
        tail = np.full(300, 0.25, dtype=np.float32)
        return np.concatenate([silent, burst, gap, tail])

    def test_detect_and_trim_silence(self):
        rate = 1000
        audio = self.silence_pattern()
        spans = sound_rs.detect_silence(audio, rate, threshold_db=-40.0, min_silence=0.2)
        self.assertEqual(spans, [(0, 200), (400, 700)])
        self.assertEqual(
            sound_rs.detect_silence(audio, rate, -40.0, min_silence=0.35), []
        )
        every = sound_rs.detect_silence(audio, rate, threshold_db=0.0, min_silence=0.2)
        self.assertEqual(every, [(0, 1000)])
        self.assertEqual(sound_rs.detect_silence(np.zeros(0, dtype=np.float32), rate), [])

        stereo = np.stack([audio, audio], axis=1)
        self.assertEqual(sound_rs.detect_silence(stereo, rate, -40.0, 0.3), [(400, 700)])
        self.assertEqual(
            sound_rs.detect_silence(stereo, rate, -40.0, 0.2), [(0, 200), (400, 700)]
        )

        trimmed_source = np.concatenate(
            [
                np.zeros(200, dtype=np.float32),
                np.full(500, 0.25, dtype=np.float32),
                np.zeros(300, dtype=np.float32),
            ]
        )
        trimmed_stereo_source = np.stack([trimmed_source, trimmed_source], axis=1)
        trimmed = sound_rs.trim_silence(trimmed_source, rate, threshold_db=-40.0)
        self.assert_array_contract(trimmed, (500,))
        np.testing.assert_array_equal(trimmed, trimmed_source[200:700])
        padded = sound_rs.trim_silence(trimmed_source, rate, threshold_db=-40.0, pad_frames=50)
        self.assert_array_contract(padded, (600,))
        np.testing.assert_array_equal(padded, trimmed_source[150:750])
        trimmed_stereo = sound_rs.trim_silence(trimmed_stereo_source, rate, -40.0, 25)
        self.assert_array_contract(trimmed_stereo, (550, 2))
        np.testing.assert_array_equal(trimmed_stereo, trimmed_stereo_source[175:725])
        silent_trim = sound_rs.trim_silence(np.zeros(1000, dtype=np.float32), rate)
        self.assert_array_contract(silent_trim, (0,))

        self.assert_code("usage", sound_rs.detect_silence, audio, 0)
        self.assert_code("usage", sound_rs.detect_silence, audio, rate, float("nan"))
        self.assert_code("usage", sound_rs.detect_silence, audio, rate, -40.0, 0.0)
        self.assert_code("usage", sound_rs.detect_silence, audio, rate, -40.0, -0.1)
        self.assert_code("usage", sound_rs.detect_silence, np.array([np.nan], dtype=np.float32), rate)
        self.assert_code("usage", sound_rs.trim_silence, audio, rate, -40.0, -1)
        self.assert_code("usage", sound_rs.trim_silence, audio, rate, float("inf"))
        self.assert_code("usage", sound_rs.trim_silence, audio, 0)

    def test_split_on_silence_and_validation(self):
        rate = 1000
        audio = self.silence_pattern()
        chunks = sound_rs.split_on_silence(
            audio, rate, threshold_db=-40.0, min_silence=0.2, keep_silence=0.0
        )
        self.assertEqual([chunk.shape for chunk in chunks], [(200,), (300,)])
        np.testing.assert_array_equal(chunks[0], audio[200:400])
        np.testing.assert_array_equal(chunks[1], audio[700:1000])

        kept = sound_rs.split_on_silence(
            audio, rate, threshold_db=-40.0, min_silence=0.2, keep_silence=0.05
        )
        self.assertEqual([chunk.shape for chunk in kept], [(300,), (350,)])
        np.testing.assert_array_equal(kept[0], audio[150:450])
        np.testing.assert_array_equal(kept[1], audio[650:1000])

        stereo = np.stack([audio, audio], axis=1)
        stereo_chunks = sound_rs.split_on_silence(stereo, rate, -40.0, 0.2, 0.0)
        self.assertEqual([chunk.shape for chunk in stereo_chunks], [(200, 2), (300, 2)])
        self.assertEqual(
            sound_rs.split_on_silence(np.zeros(1000, dtype=np.float32), rate), []
        )

        self.assert_code("usage", sound_rs.split_on_silence, audio, rate, -40.0, 0.2, -0.1)
        self.assert_code("usage", sound_rs.split_on_silence, audio, rate, -40.0, 0.2, float("nan"))
        self.assert_code("usage", sound_rs.split_on_silence, audio, rate, -40.0, 0.0)
        self.assert_code("usage", sound_rs.split_on_silence, audio, 0)


class DspV010Tests(V010TestCase):
    def test_lufs_and_normalize_lufs(self):
        rate = 48000
        stereo_tone = np.stack([tone(997.0, rate, 48000, 0.5)] * 2, axis=1)
        loudness = sound_rs.lufs(stereo_tone, rate)
        self.assertIsInstance(loudness, float)
        self.assertTrue(math.isfinite(loudness))
        self.assertLess(loudness, 0.0)

        normalized = sound_rs.normalize_lufs(stereo_tone, rate, target_lufs=-14.0)
        self.assert_array_contract(normalized, stereo_tone.shape)
        self.assertAlmostEqual(sound_rs.lufs(normalized, rate), -14.0, delta=0.05)
        self.assertNotEqual(float(normalized[5, 0]), float(stereo_tone[5, 0]))

        mono_norm = sound_rs.normalize_lufs(stereo_tone[:, 0], rate, -20.0)
        self.assert_array_contract(mono_norm, (48000,))
        self.assertAlmostEqual(sound_rs.lufs(mono_norm, rate), -20.0, delta=0.05)

        silence = np.zeros(4800, dtype=np.float32)
        self.assertTrue(math.isinf(sound_rs.lufs(silence, rate)))
        self.assertLess(sound_rs.lufs(silence, rate), 0.0)
        silent_copy = sound_rs.normalize_lufs(silence, rate)
        np.testing.assert_array_equal(silent_copy, silence)
        self.assertIsNot(silent_copy, silence)

        self.assert_code("usage", sound_rs.lufs, stereo_tone, 4000)
        self.assert_code("usage", sound_rs.lufs, np.array([np.nan], dtype=np.float32), rate)
        self.assert_code("usage", sound_rs.normalize_lufs, stereo_tone, rate, 1.0)
        self.assert_code("usage", sound_rs.normalize_lufs, stereo_tone, rate, -101.0)
        self.assert_code("usage", sound_rs.normalize_lufs, stereo_tone, rate, float("nan"))

    @staticmethod
    def tail_rms(audio):
        samples = np.asarray(audio, dtype=np.float64)
        if samples.ndim == 2:
            samples = samples[:, 0]
        tail = samples[samples.size // 2 :]
        return float(np.sqrt(np.mean(tail * tail)))

    def test_biquad_filters_and_shapes(self):
        rate = 48000
        frames = 24000
        low = tone(100.0, rate, frames, 0.5)
        high = tone(8000.0, rate, frames, 0.5)
        mid = tone(1000.0, rate, frames, 0.5)
        stereo = np.stack([mid, -mid], axis=1)

        for name, function, args in [
            ("lowpass", sound_rs.lowpass, (rate, 1000.0)),
            ("highpass", sound_rs.highpass, (rate, 1000.0)),
            ("bandpass", sound_rs.bandpass, (rate, 1000.0)),
            ("notch", sound_rs.notch, (rate, 1000.0)),
            ("eq_band", sound_rs.eq_band, (rate, 1000.0, 3.0)),
            ("low_shelf", sound_rs.low_shelf, (rate, 500.0, 3.0)),
            ("high_shelf", sound_rs.high_shelf, (rate, 3000.0, 3.0)),
            ("dc_remove", sound_rs.dc_remove, (rate,)),
            ("compress", sound_rs.compress, (rate,)),
            ("limit", sound_rs.limit, (rate,)),
            ("delay", sound_rs.delay, (rate,)),
        ]:
            with self.subTest(filter=name):
                original = stereo.copy()
                result = function(stereo, *args)
                self.assert_array_contract(result, stereo.shape)
                self.assertIsNot(result, stereo)
                np.testing.assert_array_equal(stereo, original)
                mono_result = function(mid, *args)
                self.assert_array_contract(mono_result, (frames,))

        lowpassed = sound_rs.lowpass(high, rate, 1000.0)
        self.assertLess(self.tail_rms(lowpassed), 0.1 * self.tail_rms(high))
        highpassed = sound_rs.highpass(low, rate, 1000.0)
        self.assertLess(self.tail_rms(highpassed), 0.1 * self.tail_rms(low))
        bandpassed = sound_rs.bandpass(mid, rate, 1000.0, q=2.0)
        self.assertGreater(self.tail_rms(bandpassed), 0.5 * self.tail_rms(mid))
        notched = sound_rs.notch(mid, rate, 1000.0, q=10.0)
        self.assertLess(self.tail_rms(notched), 0.05 * self.tail_rms(mid))

        boosted = sound_rs.eq_band(mid, rate, 1000.0, 6.0, q=1.0)
        ratio = self.tail_rms(boosted) / self.tail_rms(mid)
        self.assertGreater(ratio, 1.7)
        self.assertLess(ratio, 2.3)
        low_boost = sound_rs.low_shelf(low, rate, 500.0, 6.0)
        self.assertGreater(self.tail_rms(low_boost) / self.tail_rms(low), 1.4)
        high_boost = sound_rs.high_shelf(high, rate, 3000.0, 6.0)
        self.assertGreater(self.tail_rms(high_boost) / self.tail_rms(high), 1.4)

        dc = sound_rs.dc_remove(np.full(frames, 0.5, dtype=np.float32), rate)
        self.assertLess(abs(float(np.mean(dc[frames // 2 :]))), 1e-3)

        for function, args in [
            (sound_rs.lowpass, (rate, 0.0)),
            (sound_rs.lowpass, (rate, 24000.0)),
            (sound_rs.highpass, (rate, 24000.0)),
            (sound_rs.bandpass, (rate, -10.0)),
            (sound_rs.notch, (rate, 1000.0, 0.0)),
            (sound_rs.eq_band, (rate, 1000.0, float("nan"))),
            (sound_rs.low_shelf, (rate, 500.0, 6.0, -1.0)),
            (sound_rs.high_shelf, (0, 3000.0, 6.0)),
            (sound_rs.dc_remove, (0,)),
        ]:
            with self.subTest(function=function.__name__, args=args):
                self.assert_code("usage", function, mid[:64], *args)
        self.assert_code(
            "usage",
            sound_rs.lowpass,
            np.array([np.nan], dtype=np.float32),
            rate,
            1000.0,
        )

    def test_compress_and_limit_behavior(self):
        rate = 48000
        loud = tone(440.0, rate, 24000, 0.9)
        compressed = sound_rs.compress(
            loud,
            rate,
            threshold_db=-20.0,
            ratio=4.0,
            attack_ms=10.0,
            release_ms=100.0,
            makeup_db=0.0,
        )
        self.assert_array_contract(compressed, loud.shape)
        self.assertLess(self.tail_rms(compressed), 0.5 * self.tail_rms(loud))
        self.assertGreater(self.tail_rms(compressed), 0.0)

        with_makeup = sound_rs.compress(loud, rate, makeup_db=12.0)
        self.assertGreater(self.tail_rms(with_makeup), self.tail_rms(compressed))

        limited = sound_rs.limit(loud * 1.2, rate, ceiling_db=-6.0, release_ms=50.0)
        self.assert_array_contract(limited, loud.shape)
        ceiling = db_factor(-6.0)
        self.assertLessEqual(float(np.max(np.abs(limited))), ceiling + 1e-6)
        self.assertGreater(float(np.max(np.abs(limited))), 0.2)

        self.assert_code("usage", sound_rs.compress, loud, rate, ratio=0.5)
        self.assert_code("usage", sound_rs.compress, loud, rate, attack_ms=-1.0)
        self.assert_code("usage", sound_rs.compress, loud, rate, release_ms=-1.0)
        self.assert_code("usage", sound_rs.compress, loud, rate, makeup_db=float("nan"))
        self.assert_code("usage", sound_rs.compress, loud, rate, threshold_db=float("inf"))
        self.assert_code("usage", sound_rs.compress, np.array([np.nan], dtype=np.float32), rate)
        self.assert_code("usage", sound_rs.limit, loud, rate, ceiling_db=1.0)
        self.assert_code("usage", sound_rs.limit, loud, rate, ceiling_db=float("nan"))
        self.assert_code("usage", sound_rs.limit, loud, rate, release_ms=0.0)
        self.assert_code("usage", sound_rs.limit, loud, rate, release_ms=-1.0)
        self.assert_code("usage", sound_rs.limit, loud, 0)

    def test_delay_echo_timing_and_validation(self):
        rate = 1000
        impulse = np.zeros(31, dtype=np.float32)
        impulse[0] = 1.0
        echo = sound_rs.delay(
            impulse, rate, delay_ms=10.0, feedback=0.5, mix=0.3
        )
        self.assert_array_contract(echo, (31,))
        self.assertAlmostEqual(float(echo[0]), 0.7, places=5)
        np.testing.assert_array_equal(echo[1:10], np.zeros(9, dtype=np.float32))
        self.assertAlmostEqual(float(echo[10]), 0.3, places=5)
        self.assertAlmostEqual(float(echo[20]), 0.15, places=5)
        self.assertAlmostEqual(float(echo[30]), 0.075, places=5)

        stereo = np.stack([impulse, impulse], axis=1)
        stereo_echo = sound_rs.delay(stereo, rate)
        self.assert_array_contract(stereo_echo, stereo.shape)

        self.assert_code("usage", sound_rs.delay, impulse, rate, delay_ms=0.0)
        self.assert_code("usage", sound_rs.delay, impulse, rate, delay_ms=-1.0)
        self.assert_code("usage", sound_rs.delay, impulse, rate, delay_ms=float("nan"))
        self.assert_code("usage", sound_rs.delay, impulse, rate, feedback=1.0)
        self.assert_code("usage", sound_rs.delay, impulse, rate, feedback=-0.1)
        self.assert_code("usage", sound_rs.delay, impulse, rate, mix=1.1)
        self.assert_code("usage", sound_rs.delay, impulse, rate, mix=-0.1)
        self.assert_code("usage", sound_rs.delay, impulse, 0)

    def test_sine_and_chirp_synthesis(self):
        sine_wave = sound_rs.sine(440.0, 0.1, 16000, 0.5)
        self.assert_array_contract(sine_wave, (1600,))
        self.assertEqual(float(sine_wave[0]), 0.0)
        self.assertLessEqual(float(np.max(np.abs(sine_wave))), 0.5 + 1e-6)
        self.assertGreater(float(np.max(np.abs(sine_wave))), 0.49)

        default_rate = sound_rs.sine(440.0, 0.01)
        self.assert_array_contract(default_rate, (441,))
        self.assertLessEqual(float(np.max(np.abs(default_rate))), 0.5 + 1e-6)

        for frequency, duration, rate, amplitude in [
            (-1.0, 0.1, 16000, 0.5),
            (float("nan"), 0.1, 16000, 0.5),
            (440.0, -0.1, 16000, 0.5),
            (440.0, float("inf"), 16000, 0.5),
            (440.0, 0.1, 0, 0.5),
            (440.0, 0.1, 16000, -0.1),
            (440.0, 0.1, 16000, float("nan")),
            (440.0, 0.1, 16000, 1e40),
        ]:
            with self.subTest(frequency=frequency, duration=duration, rate=rate, amplitude=amplitude):
                self.assert_code(
                    "usage", sound_rs.sine, frequency, duration, rate, amplitude
                )

        linear = sound_rs.chirp(100.0, 1000.0, 0.1, 16000, 0.25)
        self.assert_array_contract(linear, (1600,))
        self.assertEqual(float(linear[0]), 0.0)
        self.assertLessEqual(float(np.max(np.abs(linear))), 0.25 + 1e-6)
        logarithmic = sound_rs.chirp(100.0, 1000.0, 0.1, 16000, 0.25, True)
        self.assert_array_contract(logarithmic, (1600,))
        self.assertLessEqual(float(np.max(np.abs(logarithmic))), 0.25 + 1e-6)
        self.assertFalse(np.array_equal(linear, logarithmic))

        for args in [
            (-1.0, 1000.0, 0.1),
            (100.0, -1.0, 0.1),
            (100.0, 1000.0, -0.1),
            (100.0, 1000.0, float("nan")),
        ]:
            with self.subTest(args=args):
                self.assert_code("usage", sound_rs.chirp, *args)
        self.assert_code("usage", sound_rs.chirp, 0.0, 1000.0, 0.1, 16000, 0.5, True)
        self.assert_code("usage", sound_rs.chirp, 100.0, 0.0, 0.1, 16000, 0.5, True)
        self.assert_code("usage", sound_rs.chirp, 100.0, 1000.0, 0.1, 0, 0.5, False)
        self.assert_code("usage", sound_rs.chirp, 100.0, 1000.0, 0.1, 16000, -0.1, False)

    def test_noise_and_silence(self):
        white = sound_rs.noise(0.1, 16000, color="white", amplitude=0.2, seed=42)
        self.assert_array_contract(white, (1600,))
        self.assertLessEqual(float(np.max(np.abs(white))), 0.2 + 1e-6)
        self.assertGreater(float(np.max(np.abs(white))), 0.0)
        same = sound_rs.noise(0.1, 16000, "white", 0.2, seed=42)
        np.testing.assert_array_equal(white, same)
        different = sound_rs.noise(0.1, 16000, "white", 0.2, seed=43)
        self.assertFalse(np.array_equal(white, different))

        pink = sound_rs.noise(0.1, 16000, color="pink", amplitude=0.2, seed=42)
        self.assert_array_contract(pink, (1600,))
        self.assertTrue(np.all(np.isfinite(pink)))
        self.assertGreater(float(np.max(np.abs(pink))), 0.0)
        pink_same = sound_rs.noise(0.1, 16000, "PINK", 0.2, seed=42)
        np.testing.assert_array_equal(pink, pink_same)
        unseeded = sound_rs.noise(0.01, 8000)
        self.assert_array_contract(unseeded, (80,))

        self.assert_code("usage", sound_rs.noise, 0.1, 16000, color="blue")
        self.assert_code("usage", sound_rs.noise, -0.1, 16000)
        self.assert_code("usage", sound_rs.noise, 0.1, 0)
        self.assert_code("usage", sound_rs.noise, 0.1, 16000, amplitude=-0.1)
        self.assert_code("usage", sound_rs.noise, 0.1, 16000, amplitude=float("nan"))

        mono_silence = sound_rs.silence(0.1, 8000)
        self.assert_array_contract(mono_silence, (800,))
        np.testing.assert_array_equal(mono_silence, np.zeros(800, dtype=np.float32))
        stereo_silence = sound_rs.silence(0.1, 8000, channels=2)
        self.assert_array_contract(stereo_silence, (800, 2))
        np.testing.assert_array_equal(
            stereo_silence, np.zeros((800, 2), dtype=np.float32)
        )
        self.assert_array_contract(sound_rs.silence(0.0, 8000), (0,))
        self.assertEqual(sound_rs.silence(0.0, 8000, channels=2).shape, (0, 2))
        self.assert_array_contract(sound_rs.silence(0.01), (441,))

        self.assert_code("usage", sound_rs.silence, 0.1, 8000, channels=0)
        self.assert_code("usage", sound_rs.silence, 0.1, 8000, channels=-1)
        self.assert_code("usage", sound_rs.silence, 0.1, 8000, channels=70000)
        self.assert_code("usage", sound_rs.silence, -0.1, 8000)
        self.assert_code("usage", sound_rs.silence, float("nan"), 8000)
        self.assert_code("usage", sound_rs.silence, 0.1, 0)


class SpectralV010Tests(V010TestCase):
    def setUp(self):
        self.rate = 16000
        self.frames = 4097
        self.n_fft = 512
        self.hop = 128
        self.mono = tone(440.0, self.rate, self.frames, 0.5)
        right = tone(660.0, self.rate, self.frames, 0.3)
        self.stereo = np.stack([self.mono, right], axis=1)

    def test_stft_istft_roundtrip_mono_and_stereo(self):
        spec = sound_rs.stft(
            self.mono, n_fft=self.n_fft, hop_length=self.hop, window="hann", center=True
        )
        time_frames = 1 + self.frames // self.hop
        self.assertIsInstance(spec, np.ndarray)
        self.assertEqual(spec.dtype, np.complex64)
        self.assertEqual(spec.shape, (self.n_fft // 2 + 1, time_frames))
        self.assertTrue(np.all(np.isfinite(spec)))

        restored = sound_rs.istft(
            spec,
            hop_length=self.hop,
            window="hann",
            center=True,
            length=self.frames,
        )
        self.assert_array_contract(restored, (self.frames,))
        self.assertLess(float(np.max(np.abs(restored - self.mono))), 1e-5)

        default_hop_spec = sound_rs.stft(self.mono, n_fft=self.n_fft)
        self.assertEqual(default_hop_spec.shape[0], self.n_fft // 2 + 1)
        default_restored = sound_rs.istft(default_hop_spec, length=self.frames)
        self.assertLess(float(np.max(np.abs(default_restored - self.mono))), 1e-5)

        hamming_spec = sound_rs.stft(
            self.mono, self.n_fft, self.hop, window="Hamming"
        )
        hamming_restored = sound_rs.istft(
            hamming_spec, self.hop, window="hamming", length=self.frames
        )
        self.assertLess(float(np.max(np.abs(hamming_restored - self.mono))), 1e-5)

        stereo_spec = sound_rs.stft(self.stereo, self.n_fft, self.hop)
        self.assertEqual(stereo_spec.dtype, np.complex64)
        self.assertEqual(stereo_spec.shape, (2, self.n_fft // 2 + 1, time_frames))
        stereo_restored = sound_rs.istft(stereo_spec, self.hop, length=self.frames)
        self.assert_array_contract(stereo_restored, self.stereo.shape)
        self.assertLess(float(np.max(np.abs(stereo_restored - self.stereo))), 1e-5)

        column_spec = sound_rs.stft(
            self.mono.reshape(-1, 1), self.n_fft, self.hop
        )
        self.assertEqual(
            column_spec.shape, (1, self.n_fft // 2 + 1, time_frames)
        )
        column_restored = sound_rs.istft(column_spec, self.hop, length=self.frames)
        self.assertEqual(column_restored.shape, (self.frames, 1))
        self.assertLess(
            float(np.max(np.abs(column_restored[:, 0] - self.mono))), 1e-5
        )

        original = self.stereo.copy()
        sound_rs.stft(self.stereo, self.n_fft, self.hop)
        np.testing.assert_array_equal(self.stereo, original)

    def test_stft_istft_roundtrip_odd_n_fft(self):
        x = np.sin(np.arange(1000, dtype=np.float32) * np.float32(0.17)) * np.float32(0.2)
        for n_fft in (127, 255):
            spec = sound_rs.stft(x, n_fft=n_fft, hop_length=31)
            self.assertEqual(spec.shape[0], n_fft // 2 + 1)
            restored = sound_rs.istft(
                spec, hop_length=31, length=len(x), n_fft=n_fft
            )
            self.assert_array_contract(restored, (len(x),))
            self.assertLess(float(np.max(np.abs(restored - x))), 1e-5)
        spec = sound_rs.stft(x, n_fft=127, hop_length=31)
        self.assert_code(
            "usage", sound_rs.istft, spec, hop_length=31, n_fft=128
        )
        self.assert_code(
            "usage", sound_rs.istft, spec, hop_length=31, n_fft=1
        )
        self.assert_code(
            "usage", sound_rs.istft, spec, hop_length=31, n_fft=-1
        )

    def test_stft_istft_validation_and_dtypes(self):
        spec = sound_rs.stft(self.mono, self.n_fft, self.hop)

        with self.assertRaises(TypeError):
            sound_rs.stft(self.mono.astype(np.float64), self.n_fft, self.hop)
        with self.assertRaises(TypeError):
            sound_rs.stft(np.zeros(128, dtype=np.int16), self.n_fft, self.hop)
        self.assert_code("usage", sound_rs.stft, self.mono, 1)
        self.assert_code("usage", sound_rs.stft, self.mono, -1)
        self.assert_code("usage", sound_rs.stft, self.mono, self.n_fft, 0)
        self.assert_code("usage", sound_rs.stft, self.mono, self.n_fft, -1)
        self.assert_code("usage", sound_rs.stft, self.mono, window="kaiser")
        self.assert_code(
            "usage", sound_rs.stft, np.array([np.nan], dtype=np.float32), self.n_fft
        )

        with self.assertRaises(TypeError):
            sound_rs.istft(spec.astype(np.complex128))
        with self.assertRaises(TypeError):
            sound_rs.istft(self.mono.astype(np.float64))
        with self.assertRaises(TypeError):
            sound_rs.istft(self.mono)
        self.assert_code("usage", sound_rs.istft, np.zeros(5, dtype=np.complex64))
        self.assert_code(
            "usage", sound_rs.istft, np.zeros((1, 2, 3, 4), dtype=np.complex64)
        )
        self.assert_code("usage", sound_rs.istft, spec, hop_length=0)
        self.assert_code("usage", sound_rs.istft, spec, hop_length=-1)
        self.assert_code("usage", sound_rs.istft, spec, window="kaiser")
        self.assert_code("usage", sound_rs.istft, spec, length=-1)
        self.assert_code("usage", sound_rs.istft, spec[:1, :])
        self.assert_code(
            "usage",
            sound_rs.istft,
            np.zeros((2, 0, 4), dtype=np.complex64),
        )
        non_finite = spec.copy()
        non_finite[0, 0] = complex(np.nan, 0.0)
        self.assert_code("usage", sound_rs.istft, non_finite)
        infinite = spec.copy()
        infinite[1, 1] = complex(0.0, np.inf)
        self.assert_code("usage", sound_rs.istft, infinite)

    def test_spectrogram_shapes_power_and_validation(self):
        spec = sound_rs.stft(self.mono, self.n_fft, self.hop)
        power = sound_rs.spectrogram(self.mono, self.n_fft, self.hop, power=2.0)
        self.assert_array_contract(power, spec.shape)
        np.testing.assert_allclose(power, np.abs(spec) ** 2, rtol=1e-5, atol=1e-6)

        magnitude = sound_rs.spectrogram(self.mono, self.n_fft, self.hop, power=1.0)
        self.assert_array_contract(magnitude, spec.shape)
        np.testing.assert_allclose(magnitude, np.abs(spec), rtol=1e-5, atol=1e-6)

        stereo_power = sound_rs.spectrogram(self.stereo, self.n_fft, self.hop)
        self.assert_array_contract(
            stereo_power, (2, self.n_fft // 2 + 1, spec.shape[1])
        )
        column_power = sound_rs.spectrogram(
            self.mono.reshape(-1, 1), self.n_fft, self.hop
        )
        self.assertEqual(
            column_power.shape, (1, self.n_fft // 2 + 1, spec.shape[1])
        )

        for bad_power in (0.0, -1.0, float("nan"), float("inf")):
            with self.subTest(power=bad_power):
                self.assert_code(
                    "usage", sound_rs.spectrogram, self.mono, self.n_fft, self.hop, bad_power
                )
        self.assert_code("usage", sound_rs.spectrogram, self.mono, 1)
        self.assert_code("usage", sound_rs.spectrogram, self.mono, self.n_fft, 0)
        self.assert_code(
            "usage", sound_rs.spectrogram, self.mono, self.n_fft, self.hop, 2.0, "kaiser"
        )
        self.assert_code(
            "usage",
            sound_rs.spectrogram,
            np.array([np.nan], dtype=np.float32),
            self.n_fft,
        )
        with self.assertRaises(TypeError):
            sound_rs.spectrogram(self.mono.astype(np.float64), self.n_fft)

    def test_mel_spectrogram_and_mfcc(self):
        n_mels = 40
        mel = sound_rs.mel_spectrogram(
            self.mono,
            self.rate,
            n_fft=self.n_fft,
            hop_length=self.hop,
            n_mels=n_mels,
        )
        time_frames = 1 + self.frames // self.hop
        self.assert_array_contract(mel, (n_mels, time_frames))
        self.assertTrue(np.all(np.isfinite(mel)))
        self.assertTrue(np.all(mel >= 0.0))
        self.assertGreater(float(np.max(mel)), 0.0)

        mel_db = sound_rs.mel_spectrogram(
            self.mono,
            self.rate,
            n_fft=self.n_fft,
            hop_length=self.hop,
            n_mels=n_mels,
            db=True,
        )
        self.assert_array_contract(mel_db, (n_mels, time_frames))
        self.assertTrue(np.all(np.isfinite(mel_db)))
        self.assertFalse(np.array_equal(mel, mel_db))
        self.assertLessEqual(
            float(np.max(mel_db) - np.min(mel_db)), 80.0 + 1e-3
        )

        stereo_mel = sound_rs.mel_spectrogram(
            self.stereo,
            self.rate,
            n_fft=self.n_fft,
            hop_length=self.hop,
            n_mels=n_mels,
            fmin=50.0,
            fmax=7000.0,
        )
        self.assert_array_contract(stereo_mel, (2, n_mels, time_frames))
        column_mel = sound_rs.mel_spectrogram(
            self.mono.reshape(-1, 1),
            self.rate,
            self.n_fft,
            self.hop,
            n_mels,
        )
        self.assertEqual(column_mel.shape, (1, n_mels, time_frames))

        mfcc = sound_rs.mfcc(
            self.mono,
            self.rate,
            n_mfcc=13,
            n_fft=self.n_fft,
            hop_length=self.hop,
            n_mels=n_mels,
        )
        self.assert_array_contract(mfcc, (13, time_frames))
        self.assertTrue(np.all(np.isfinite(mfcc)))
        default_mfcc = sound_rs.mfcc(
            self.mono, self.rate, n_fft=self.n_fft, hop_length=self.hop, n_mels=n_mels
        )
        self.assert_array_contract(default_mfcc, (20, time_frames))
        stereo_mfcc = sound_rs.mfcc(
            self.stereo,
            self.rate,
            n_mfcc=12,
            n_fft=self.n_fft,
            hop_length=self.hop,
            n_mels=n_mels,
        )
        self.assert_array_contract(stereo_mfcc, (2, 12, time_frames))
        column_mfcc = sound_rs.mfcc(
            self.mono.reshape(-1, 1), self.rate, 12, self.n_fft, self.hop, n_mels
        )
        self.assertEqual(column_mfcc.shape, (1, 12, time_frames))

        for call in [
            lambda: sound_rs.mel_spectrogram(self.mono, 0),
            lambda: sound_rs.mel_spectrogram(self.mono, self.rate, n_mels=0),
            lambda: sound_rs.mel_spectrogram(self.mono, self.rate, fmin=-1.0),
            lambda: sound_rs.mel_spectrogram(self.mono, self.rate, fmin=0.0, fmax=0.0),
            lambda: sound_rs.mel_spectrogram(self.mono, self.rate, fmax=9000.0),
            lambda: sound_rs.mel_spectrogram(self.mono, self.rate, fmax=float("nan")),
            lambda: sound_rs.mel_spectrogram(self.mono, self.rate, power=0.0),
            lambda: sound_rs.mel_spectrogram(self.mono, self.rate, n_fft=1),
            lambda: sound_rs.mel_spectrogram(self.mono, self.rate, hop_length=0),
            lambda: sound_rs.mel_spectrogram(self.mono, self.rate, window="kaiser"),
            lambda: sound_rs.mel_spectrogram(
                np.array([np.nan], dtype=np.float32), self.rate
            ),
            lambda: sound_rs.mfcc(self.mono, 0),
            lambda: sound_rs.mfcc(self.mono, self.rate, n_mfcc=0),
            lambda: sound_rs.mfcc(
                self.mono, self.rate, n_mfcc=41, n_mels=40
            ),
            lambda: sound_rs.mfcc(self.mono, self.rate, n_mels=0),
            lambda: sound_rs.mfcc(self.mono, self.rate, n_fft=1),
            lambda: sound_rs.mfcc(self.mono, self.rate, hop_length=0),
            lambda: sound_rs.mfcc(self.mono, self.rate, window="kaiser"),
            lambda: sound_rs.mfcc(
                np.array([np.nan], dtype=np.float32), self.rate
            ),
        ]:
            self.assert_code("usage", call)

        with self.assertRaises(TypeError):
            sound_rs.mel_spectrogram(self.mono.astype(np.float64), self.rate)
        with self.assertRaises(TypeError):
            sound_rs.mfcc(self.mono.astype(np.float64), self.rate)


class ContractV010Tests(V010TestCase):
    def test_all_new_functions_are_exported(self):
        self.assertEqual(len(NEW_FUNCTIONS), 34)
        self.assertEqual(len(NEW_FUNCTIONS), len(set(NEW_FUNCTIONS)))
        exported = list(sound_rs.__all__)
        for name in NEW_FUNCTIONS:
            with self.subTest(name=name):
                self.assertIn(name, exported)
                self.assertTrue(callable(getattr(sound_rs, name)))
        for name in exported:
            self.assertTrue(hasattr(sound_rs, name), name)

    def test_float64_and_integer_inputs_raise_type_error(self):
        float64 = np.zeros(16, dtype=np.float64)
        integer = np.zeros(16, dtype=np.int16)
        stereo_float64 = np.zeros((16, 2), dtype=np.float64)
        calls = [
            (sound_rs.mix, ([float64],)),
            (sound_rs.overlay, (float64, float64)),
            (sound_rs.crossfade, (float64, float64, 0)),
            (sound_rs.reverse, (float64,)),
            (sound_rs.to_mono, (float64,)),
            (sound_rs.to_stereo, (float64,)),
            (sound_rs.pan, (float64, 0.0)),
            (sound_rs.resample, (float64, 16000, 8000)),
            (sound_rs.change_speed, (float64, 1.0)),
            (sound_rs.detect_silence, (float64, 16000)),
            (sound_rs.trim_silence, (float64, 16000)),
            (sound_rs.split_on_silence, (float64, 16000)),
            (sound_rs.lufs, (float64, 16000)),
            (sound_rs.normalize_lufs, (float64, 16000)),
            (sound_rs.lowpass, (float64, 16000, 1000.0)),
            (sound_rs.highpass, (float64, 16000, 1000.0)),
            (sound_rs.bandpass, (float64, 16000, 1000.0)),
            (sound_rs.notch, (float64, 16000, 1000.0)),
            (sound_rs.eq_band, (float64, 16000, 1000.0, 3.0)),
            (sound_rs.low_shelf, (float64, 16000, 500.0, 3.0)),
            (sound_rs.high_shelf, (float64, 16000, 3000.0, 3.0)),
            (sound_rs.dc_remove, (float64, 16000)),
            (sound_rs.compress, (float64, 16000)),
            (sound_rs.limit, (float64, 16000)),
            (sound_rs.delay, (float64, 16000)),
            (sound_rs.stft, (float64, 64)),
            (sound_rs.istft, (float64,)),
            (sound_rs.spectrogram, (float64, 64)),
            (sound_rs.mel_spectrogram, (float64, 16000)),
            (sound_rs.mfcc, (float64, 16000)),
            (sound_rs.write_bytes, (float64, 16000)),
        ]
        for function, args in calls:
            with self.subTest(function=function.__name__):
                with self.assertRaises(TypeError):
                    function(*args)
        for function, args in [
            (sound_rs.reverse, (integer,)),
            (sound_rs.lufs, (integer, 16000)),
            (sound_rs.lowpass, (integer, 16000, 1000.0)),
            (sound_rs.stft, (integer, 64)),
            (sound_rs.istft, (stereo_float64,)),
        ]:
            with self.subTest(function=function.__name__, dtype="int16"):
                with self.assertRaises(TypeError):
                    function(*args)
        with self.assertRaises(TypeError):
            sound_rs.istft(np.zeros((4, 4), dtype=np.complex128))

    def test_non_finite_samples_raise_usage(self):
        bad = np.array([0.0, np.nan, 0.25], dtype=np.float32)
        bad_inf = np.array([0.0, np.inf], dtype=np.float32)
        rate = 16000
        calls = [
            (sound_rs.mix, ([bad],)),
            (sound_rs.overlay, (bad, bad)),
            (sound_rs.crossfade, (bad, bad, 0)),
            (sound_rs.reverse, (bad,)),
            (sound_rs.to_mono, (bad,)),
            (sound_rs.to_stereo, (bad,)),
            (sound_rs.pan, (bad, 0.0)),
            (sound_rs.resample, (bad, rate, 8000)),
            (sound_rs.change_speed, (bad, 1.0)),
            (sound_rs.detect_silence, (bad, rate)),
            (sound_rs.trim_silence, (bad, rate)),
            (sound_rs.split_on_silence, (bad, rate)),
            (sound_rs.lufs, (bad, rate)),
            (sound_rs.normalize_lufs, (bad, rate)),
            (sound_rs.lowpass, (bad, rate, 1000.0)),
            (sound_rs.highpass, (bad, rate, 1000.0)),
            (sound_rs.bandpass, (bad, rate, 1000.0)),
            (sound_rs.notch, (bad, rate, 1000.0)),
            (sound_rs.eq_band, (bad, rate, 1000.0, 3.0)),
            (sound_rs.low_shelf, (bad, rate, 500.0, 3.0)),
            (sound_rs.high_shelf, (bad, rate, 3000.0, 3.0)),
            (sound_rs.dc_remove, (bad, rate)),
            (sound_rs.compress, (bad, rate)),
            (sound_rs.limit, (bad, rate)),
            (sound_rs.delay, (bad, rate)),
            (sound_rs.stft, (bad, 64)),
            (sound_rs.spectrogram, (bad, 64)),
            (sound_rs.mel_spectrogram, (bad, rate)),
            (sound_rs.mfcc, (bad, rate)),
            (sound_rs.write_bytes, (bad, rate)),
        ]
        for function, args in calls:
            with self.subTest(function=function.__name__):
                self.assert_code("usage", function, *args)
        self.assert_code("usage", sound_rs.reverse, bad_inf)

    def test_edit_operations_preserve_dimensionality(self):
        mono = np.array([0.25, -0.25, 0.5, -0.5], dtype=np.float32)
        stereo = np.stack([mono, -mono], axis=1)
        for function, args in [
            (sound_rs.reverse, ()),
            (sound_rs.to_mono, ()),
            (sound_rs.resample, (8000, 8000)),
            (sound_rs.change_speed, (1.0,)),
            (sound_rs.lufs, (8000,)),
            (sound_rs.lowpass, (8000, 1000.0)),
            (sound_rs.highpass, (8000, 1000.0)),
            (sound_rs.bandpass, (8000, 1000.0)),
            (sound_rs.notch, (8000, 1000.0)),
            (sound_rs.eq_band, (8000, 1000.0, 3.0)),
            (sound_rs.low_shelf, (8000, 500.0, 3.0)),
            (sound_rs.high_shelf, (8000, 3000.0, 3.0)),
            (sound_rs.dc_remove, (8000,)),
            (sound_rs.compress, (8000,)),
            (sound_rs.limit, (8000,)),
            (sound_rs.delay, (8000,)),
        ]:
            with self.subTest(function=function.__name__):
                mono_result = function(mono, *args)
                stereo_result = function(stereo, *args)
                if function is sound_rs.to_mono:
                    self.assert_array_contract(mono_result, (4,))
                    self.assert_array_contract(stereo_result, (4, 1))
                elif function is sound_rs.lufs:
                    self.assertIsInstance(mono_result, float)
                    self.assertIsInstance(stereo_result, float)
                else:
                    self.assert_array_contract(mono_result, (4,))
                    self.assert_array_contract(stereo_result, (4, 2))


if __name__ == "__main__":
    unittest.main()
