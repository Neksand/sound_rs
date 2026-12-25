"""Frame-first editing and level-analysis API tests; no audio device needed."""

import math
import pathlib
import tempfile
import unittest

import numpy as np
import sound_rs


class EditTests(unittest.TestCase):
    def assert_code(self, code, function, *args, **kwargs):
        with self.assertRaises(sound_rs.SoundRsError) as raised:
            function(*args, **kwargs)
        self.assertEqual(raised.exception.code, code)

    def test_shapes_ownership_and_dtype(self):
        mono = np.arange(6, dtype=np.float32)
        stereo = np.arange(12, dtype=np.float32).reshape(6, 2)
        original = stereo.copy()

        for edited, shape in (
            (sound_rs.trim(stereo, 1, 4), (3, 2)),
            (sound_rs.gain(stereo, 3.0), (6, 2)),
            (sound_rs.fade(stereo, 2, 2), (6, 2)),
            (sound_rs.normalize(stereo, 0.5), (6, 2)),
        ):
            self.assertEqual(edited.shape, shape)
            self.assertEqual(edited.dtype, np.float32)
            self.assertIsNot(edited, stereo)
        np.testing.assert_array_equal(stereo, original)

        self.assertEqual(sound_rs.trim(mono, 1).shape, (5,))
        self.assertEqual(sound_rs.gain(mono, 0.0).shape, (6,))
        self.assertEqual(sound_rs.fade(mono).shape, (6,))
        self.assertEqual(sound_rs.normalize(mono).shape, (6,))

        strided = np.arange(24, dtype=np.float32).reshape(6, 4)[::2, 1::2]
        trimmed = sound_rs.trim(strided, 1, 3)
        self.assertEqual(trimmed.shape, (2, 2))
        np.testing.assert_array_equal(trimmed, strided[1:3])

        readonly = stereo.copy()
        readonly.flags.writeable = False
        np.testing.assert_array_equal(sound_rs.trim(readonly, 1, 4), stereo[1:4])
        np.testing.assert_array_equal(sound_rs.trim(stereo[::-1], 1, 3), stereo[::-1][1:3])
        np.testing.assert_array_equal(
            sound_rs.trim(np.asfortranarray(stereo), 1, 4), stereo[1:4]
        )

    def test_trim_cuts_frames_with_defaults_and_empty_ranges(self):
        stereo = np.arange(12, dtype=np.float32).reshape(6, 2)
        np.testing.assert_array_equal(sound_rs.trim(stereo, 1, 3), stereo[1:3])
        np.testing.assert_array_equal(sound_rs.trim(stereo, 2), stereo[2:])
        np.testing.assert_array_equal(sound_rs.trim(stereo), stereo)
        self.assertEqual(sound_rs.trim(stereo, 3, 3).shape, (0, 2))
        self.assertEqual(sound_rs.trim(stereo, 6).shape, (0, 2))
        empty = np.zeros((0, 2), dtype=np.float32)
        self.assertEqual(sound_rs.trim(empty).shape, (0, 2))
        empty_mono = np.zeros(0, dtype=np.float32)
        self.assertEqual(sound_rs.trim(empty_mono).shape, (0,))

        self.assert_code("usage", sound_rs.trim, stereo, -1)
        self.assert_code("usage", sound_rs.trim, stereo, 0, -1)
        self.assert_code("usage", sound_rs.trim, stereo, 7)
        self.assert_code("usage", sound_rs.trim, stereo, 0, 7)
        self.assert_code("usage", sound_rs.trim, stereo, 4, 2)

    def test_join_preserves_order_and_channel_rules(self):
        a = np.array([1.0, 2.0], dtype=np.float32)
        b = np.array([3.0, 4.0, 5.0], dtype=np.float32)
        joined = sound_rs.join([a, b])
        self.assertEqual(joined.shape, (5,))
        np.testing.assert_array_equal(joined, [1.0, 2.0, 3.0, 4.0, 5.0])

        stereo = np.arange(6, dtype=np.float32).reshape(3, 2)
        both = sound_rs.join([stereo, stereo])
        self.assertEqual(both.shape, (6, 2))
        np.testing.assert_array_equal(both, np.concatenate([stereo, stereo]))

        mixed = sound_rs.join([a, np.array([[9.0]], dtype=np.float32)])
        self.assertEqual(mixed.shape, (3, 1))
        np.testing.assert_array_equal(mixed, [[1.0], [2.0], [9.0]])

        empty = sound_rs.join([np.zeros((0, 2), dtype=np.float32), stereo])
        np.testing.assert_array_equal(empty, stereo)

        self.assert_code("usage", sound_rs.join, [])
        self.assert_code("usage", sound_rs.join, [stereo, a])
        self.assert_code("usage", sound_rs.join, [stereo, np.ones((2, 3), dtype=np.float32)])
        # A bare ndarray is iterable; reject it instead of silently flattening rows.
        self.assert_code("usage", sound_rs.join, np.ones(3, dtype=np.float32))
        self.assert_code("usage", sound_rs.join, stereo)
        self.assert_code("usage", sound_rs.join, np.ones((2, 2, 2), dtype=np.float32))
        original = a.copy()
        sound_rs.join([a, b])
        np.testing.assert_array_equal(a, original)

    def test_join_accepts_strided_views_and_mixed_1d_with_column_arrays(self):
        base = np.arange(48, dtype=np.float32).reshape(8, 6) * 0.25 - 1.0
        strided_2d = base[::2, 1::2]
        reversed_cols = base[::-1, ::2]
        fortran = np.asfortranarray(base[:, ::2])
        broadcast = np.broadcast_to(np.array([0.25, -0.5], dtype=np.float32), (5, 2))
        strided_family = (
            [strided_2d, reversed_cols],
            [fortran, strided_2d[::-1]],
            [reversed_cols[::-1], fortran[::2]],
            [broadcast, base[:, ::3]],
            [base[::-1, 1::3], broadcast[::-1]],
        )
        for parts in strided_family:
            with self.subTest(shapes=[part.shape for part in parts]):
                joined = sound_rs.join(parts)
                expected = np.concatenate([np.asarray(part) for part in parts])
                self.assertEqual(joined.shape, expected.shape)
                self.assertEqual(joined.dtype, np.float32)
                np.testing.assert_array_equal(joined, expected)

        strided_1d = base.ravel()[::3]
        reversed_1d = strided_1d[::-1]
        empty_1d = np.array([], dtype=np.float32)
        for parts in (
            [strided_1d, reversed_1d],
            [empty_1d, strided_1d],
            [strided_1d[::-2], reversed_1d],
        ):
            joined = sound_rs.join(parts)
            expected = np.concatenate(parts)
            self.assertEqual(joined.shape, expected.shape)
            self.assertEqual(joined.dtype, np.float32)
            np.testing.assert_array_equal(joined, expected)

        mono = np.array([1.0, -2.0, 3.0], dtype=np.float32)
        column = np.array([[4.0], [5.0]], dtype=np.float32)
        column_strided = np.arange(12, dtype=np.float32).reshape(6, 2)[::2, 1:2]
        for parts in (
            [mono, column],
            [column, mono],
            [mono, column_strided],
            [column_strided, np.zeros((0,), dtype=np.float32)],
        ):
            joined = sound_rs.join(parts)
            expected = np.concatenate(
                [
                    np.asarray(part).reshape(-1, 1) if part.ndim == 1 else np.asarray(part)
                    for part in parts
                ]
            )
            self.assertEqual(joined.shape, expected.shape)
            self.assertEqual(joined.dtype, np.float32)
            np.testing.assert_array_equal(joined, expected)

    def test_join_reports_non_finite_in_later_inputs_with_input_flat_index(self):
        first = np.array([0.5, -0.5], dtype=np.float32)
        second = np.arange(70, dtype=np.float32) * 0.01
        second[65] = np.nan
        with self.assertRaises(sound_rs.SoundRsError) as raised:
            sound_rs.join([first, second])
        self.assertEqual(raised.exception.code, "usage")
        self.assertEqual(
            str(raised.exception),
            "Audio contains a non-finite sample at flat index 65: NaN",
        )

        stereo = np.ones((4, 2), dtype=np.float32)
        third = np.arange(40, dtype=np.float32).reshape(10, 4)[::2, ::2]
        third[2, 1] = -np.inf
        with self.assertRaises(sound_rs.SoundRsError) as raised:
            sound_rs.join([stereo, stereo, third])
        self.assertEqual(raised.exception.code, "usage")
        self.assertEqual(
            str(raised.exception),
            "Audio contains a non-finite sample at flat index 5: -inf",
        )

        strided_flat = np.arange(100, dtype=np.float32)[::4]
        strided_flat[20] = np.inf
        with self.assertRaises(sound_rs.SoundRsError) as raised:
            sound_rs.join([first, strided_flat])
        self.assertEqual(raised.exception.code, "usage")
        self.assertEqual(
            str(raised.exception),
            "Audio contains a non-finite sample at flat index 20: inf",
        )

    def test_join_validation_order_and_error_kinds(self):
        mono = np.ones(4, dtype=np.float32)
        stereo = np.ones((4, 2), dtype=np.float32)
        with self.assertRaises(TypeError):
            sound_rs.join(123)
        for invalid in (
            np.zeros(2, dtype=np.float64),
            np.zeros((2, 1, 1), dtype=np.float32),
            np.array(1.0, dtype=np.float32),
        ):
            with self.assertRaises(TypeError):
                sound_rs.join([mono, invalid])
        # An invalid element anywhere beats a channel mismatch seen earlier.
        with self.assertRaises(TypeError):
            sound_rs.join([stereo, mono, np.zeros(2, dtype=np.float64)])
        self.assert_code("usage", sound_rs.join, [])
        self.assert_code("usage", sound_rs.join, [stereo, mono])
        self.assert_code("usage", sound_rs.join, [np.zeros((2, 0), dtype=np.float32)])
        self.assert_code(
            "usage", sound_rs.join, [np.zeros((1, 65536), dtype=np.float32)]
        )
        self.assert_code(
            "usage",
            sound_rs.join,
            [stereo, np.zeros((1, 65536), dtype=np.float32)],
        )

    def test_join_huge_broadcast_shapes_fail_cleanly(self):
        huge_2d = np.broadcast_to(np.zeros(1, dtype=np.float32), (10**15, 2))
        huge_1d = np.broadcast_to(np.zeros(1, dtype=np.float32), (10**15,))
        huge_column = np.broadcast_to(np.zeros(1, dtype=np.float32), (10**15, 1))
        mono = np.ones(4, dtype=np.float32)
        for label, parts in (
            ("1d", [huge_1d]),
            ("2d", [huge_2d]),
            ("small then 1d", [mono, huge_1d]),
            ("1d then column", [huge_1d, huge_column]),
            ("repeated 1d", [huge_1d, huge_1d]),
        ):
            with self.subTest(case=label):
                self.assert_code("unsupported", sound_rs.join, parts)

    def test_gain_uses_decibels(self):
        audio = np.array([0.25, -0.5], dtype=np.float32)
        doubled = sound_rs.gain(audio, 20.0 * np.log10(2.0))
        np.testing.assert_allclose(doubled, [0.5, -1.0], atol=1e-6)
        halved = sound_rs.gain(audio, -20.0 * np.log10(2.0))
        np.testing.assert_allclose(halved, [0.125, -0.25], atol=1e-6)
        np.testing.assert_array_equal(sound_rs.gain(audio, 0.0), audio)
        np.testing.assert_array_equal(sound_rs.gain(np.zeros(0, np.float32), 6.0), [])
        self.assert_code("usage", sound_rs.gain, audio, float("nan"))
        self.assert_code("usage", sound_rs.gain, audio, float("inf"))
        self.assert_code("usage", sound_rs.gain, audio, 4000.0)
        self.assert_code("usage", sound_rs.gain, np.array([1e38], np.float32), 100.0)

    def test_fade_endpoints_channels_and_bounds(self):
        mono = np.ones(5, dtype=np.float32)
        np.testing.assert_array_equal(sound_rs.fade(mono, 3, 2), [0.0, 0.5, 1.0, 1.0, 0.0])
        np.testing.assert_array_equal(sound_rs.fade(np.ones(1, np.float32), 1, 0), [0.0])
        np.testing.assert_array_equal(sound_rs.fade(np.ones(1, np.float32), 0, 1), [0.0])
        np.testing.assert_array_equal(sound_rs.fade(mono), mono)

        stereo = np.ones((5, 2), dtype=np.float32)
        faded = sound_rs.fade(stereo, 3, 2)
        self.assertEqual(faded.shape, (5, 2))
        np.testing.assert_array_equal(faded[:, 0], [0.0, 0.5, 1.0, 1.0, 0.0])
        np.testing.assert_array_equal(faded[:, 1], faded[:, 0])

        self.assertEqual(sound_rs.fade(np.zeros((0, 2), np.float32)).shape, (0, 2))
        self.assert_code("usage", sound_rs.fade, mono, -1, 0)
        self.assert_code("usage", sound_rs.fade, mono, 0, -1)
        self.assert_code("usage", sound_rs.fade, mono, 3, 3)
        self.assert_code("usage", sound_rs.fade, np.zeros((0, 2), np.float32), 1, 0)

    def test_normalize_scales_peak_and_handles_silence(self):
        audio = np.array([[0.25, -0.5], [0.0, 0.125]], dtype=np.float32)
        out = sound_rs.normalize(audio)
        self.assertEqual(out.shape, (2, 2))
        self.assertEqual(float(np.max(np.abs(out))), 1.0)
        np.testing.assert_allclose(out, [[0.5, -1.0], [0.0, 0.25]])
        np.testing.assert_array_equal(sound_rs.normalize(audio, 0.5), audio)
        silent = np.zeros((2, 2), dtype=np.float32)
        np.testing.assert_array_equal(sound_rs.normalize(silent, 0.8), silent)
        self.assertEqual(sound_rs.normalize(np.zeros((0, 2), np.float32)).shape, (0, 2))

        self.assert_code("usage", sound_rs.normalize, audio, 0.0)
        self.assert_code("usage", sound_rs.normalize, audio, -1.0)
        self.assert_code("usage", sound_rs.normalize, audio, float("nan"))
        self.assert_code("usage", sound_rs.normalize, audio, float("inf"))
        self.assert_code("usage", sound_rs.normalize, audio, 1e40)

    def test_peak_and_rms_cover_levels_and_empties(self):
        audio = np.array([[0.25, -0.75], [0.5, 0.0]], dtype=np.float32)
        self.assertEqual(sound_rs.peak(audio), 0.75)
        self.assertAlmostEqual(sound_rs.rms(audio), float(np.sqrt(np.mean(audio**2, dtype=np.float64))), places=6)
        self.assertEqual(sound_rs.peak(np.zeros(0, dtype=np.float32)), 0.0)
        self.assertEqual(sound_rs.rms(np.zeros((0, 2), dtype=np.float32)), 0.0)
        self.assertEqual(sound_rs.peak(np.zeros(3, dtype=np.float32)), 0.0)
        self.assertEqual(sound_rs.rms(np.zeros(3, dtype=np.float32)), 0.0)
        # RMS accumulates and returns f64 so 1e30 samples do not overflow to inf.
        self.assertAlmostEqual(sound_rs.rms(np.array([1e30, -1e30], dtype=np.float32)), 1e30, delta=1e24)
        # 3-4-5 triangle: RMS = sqrt(12.5), kept to f64 precision rather than f32.
        self.assertAlmostEqual(
            sound_rs.rms(np.array([3.0, -4.0], dtype=np.float32)),
            math.sqrt(12.5),
            places=14,
        )

    def test_peak_rms_and_trim_accept_strided_views(self):
        base = np.arange(48, dtype=np.float32).reshape(8, 6) * 0.125 - 1.0
        columns = base[:, 1::2]
        flat_strided = base.ravel()[::3]
        views = (
            flat_strided,
            flat_strided[::-1],
            columns,
            base[::-2, ::-1],
            np.asfortranarray(columns),
            columns.T,
            np.broadcast_to(np.array([0.25, -0.5], dtype=np.float32), (5, 2)),
        )
        for view in views:
            dense = np.asarray(view)
            expected_peak = float(np.max(np.abs(dense))) if dense.size else 0.0
            expected_rms = (
                float(np.sqrt(np.mean(dense.astype(np.float64) ** 2))) if dense.size else 0.0
            )
            self.assertEqual(sound_rs.peak(view), expected_peak)
            self.assertAlmostEqual(sound_rs.rms(view), expected_rms, places=12)
            trimmed = sound_rs.trim(view, 1, 3)
            expected = dense[1:3]
            self.assertEqual(trimmed.shape, expected.shape)
            np.testing.assert_array_equal(trimmed, expected)

    def test_strided_views_report_exact_flat_index_for_non_finite_samples(self):
        storage = np.arange(12, dtype=np.float32).reshape(3, 4)
        view = storage[::2, ::2]
        storage[2, 0] = np.nan
        expected = "Audio contains a non-finite sample at flat index 2: NaN"
        for function, extra in (
            (sound_rs.peak, ()),
            (sound_rs.rms, ()),
            (sound_rs.trim, (0,)),
            (sound_rs.gain, (0.0,)),
            (sound_rs.fade, (0, 0)),
            (sound_rs.normalize, (1.0,)),
        ):
            with self.assertRaises(sound_rs.SoundRsError) as raised:
                function(view, *extra)
            self.assertEqual(raised.exception.code, "usage")
            self.assertEqual(str(raised.exception), expected)

    def test_huge_broadcast_views_fail_cleanly(self):
        huge_2d = np.broadcast_to(np.zeros(1, dtype=np.float32), (10**15, 2))
        huge_1d = np.broadcast_to(np.zeros(1, dtype=np.float32), (10**15,))
        cases = (
            ("trim 2d", sound_rs.trim, (huge_2d, 1)),
            ("trim 1d", sound_rs.trim, (huge_1d, 1)),
            ("gain", sound_rs.gain, (huge_2d, 0.0)),
            ("fade", sound_rs.fade, (huge_2d, 0, 0)),
            ("normalize", sound_rs.normalize, (huge_2d,)),
            ("write_bytes 2d", sound_rs.write_bytes, (huge_2d, 44100)),
            ("write_bytes 1d", sound_rs.write_bytes, (huge_1d, 44100)),
            ("join", sound_rs.join, ([huge_2d],)),
        )
        for label, function, args in cases:
            with self.subTest(case=label):
                self.assert_code("unsupported", function, *args)

    def test_rejects_float64_and_non_finite_samples(self):
        mono = np.ones(4, dtype=np.float32)
        stereo = np.ones((4, 2), dtype=np.float32)
        functions = (
            (sound_rs.trim, ()),
            (sound_rs.gain, (0.0,)),
            (sound_rs.fade, (0, 0)),
            (sound_rs.normalize, (1.0,)),
            (sound_rs.peak, ()),
            (sound_rs.rms, ()),
        )
        for function, extra in functions:
            with self.assertRaises(TypeError):
                function(mono.astype(np.float64), *extra)
            with self.assertRaises(TypeError):
                function(np.zeros((2, 2, 2), dtype=np.float32), *extra)
        with self.assertRaises(TypeError):
            sound_rs.join([mono.astype(np.float64)])

        for bad in (np.nan, np.inf, -np.inf):
            poisoned_mono = mono.copy()
            poisoned_mono[1] = bad
            poisoned_stereo = stereo.copy()
            poisoned_stereo[2, 1] = bad
            for function, extra in functions:
                self.assert_code("usage", function, poisoned_mono, *extra)
                self.assert_code("usage", function, poisoned_stereo, *extra)
            self.assert_code("usage", sound_rs.join, [mono, poisoned_mono])

        with self.assertRaises(sound_rs.SoundRsError) as raised:
            sound_rs.trim(np.zeros((2, 0), dtype=np.float32))
        self.assertEqual(raised.exception.code, "usage")

    def test_edit_pipeline_roundtrips_through_wav(self):
        rate = 8000
        first = np.ones((800, 2), dtype=np.float32) * 0.25
        second = np.ones((400, 2), dtype=np.float32) * -0.5
        clip = sound_rs.join([first, second])
        clip = sound_rs.trim(clip, 100, 1100)
        clip = sound_rs.fade(clip, 100, 200)
        clip = sound_rs.normalize(clip, 0.8)
        self.assertEqual(clip.shape, (1000, 2))
        self.assertAlmostEqual(sound_rs.peak(clip), 0.8, places=6)
        self.assertAlmostEqual(sound_rs.rms(clip), float(np.sqrt(np.mean(clip**2, dtype=np.float64))), places=6)

        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / "edited.wav"
            sound_rs.write(path, clip, rate, subtype="float32")
            loaded, loaded_rate = sound_rs.load(path)
            self.assertEqual(loaded_rate, rate)
            np.testing.assert_array_equal(loaded, clip)


if __name__ == "__main__":
    unittest.main()
