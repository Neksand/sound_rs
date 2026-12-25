"""CLI regression: JSON info and WAV conversion through the console entry point."""

import json
import math
import pathlib
import struct
import subprocess
import sys
import tempfile
import unittest
import wave

import sound_rs

ROOT = pathlib.Path(__file__).resolve().parent
FIXTURES = ROOT / "fixtures"
CLI = "import sound_rs, sys; sys.exit(sound_rs.cli())"


def run_cli(*args):
    return subprocess.run(
        [sys.executable, "-c", CLI, *map(str, args)],
        capture_output=True,
        text=True,
        timeout=60,
    )


class CliTests(unittest.TestCase):
    def test_info_json(self):
        result = run_cli("info", FIXTURES / "tone.wav", "--json")
        self.assertEqual(result.returncode, 0, result.stderr)
        data = json.loads(result.stdout)
        self.assertEqual(
            set(data),
            {
                "file",
                "sample_rate",
                "channels",
                "duration_seconds",
                "frames",
                "codec",
                "bit_depth",
            },
        )
        self.assertEqual((data["sample_rate"], data["channels"]), (44100, 2))
        self.assertEqual((data["codec"], data["bit_depth"]), ("pcm_s16le", 16))
        self.assertGreater(data["duration_seconds"], 0)

    def test_convert_writes_readable_wav(self):
        with tempfile.TemporaryDirectory() as directory:
            output = pathlib.Path(directory) / "out.wav"
            result = run_cli(
                "convert", FIXTURES / "tone.mp3", output, "--subtype", "pcm24"
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            audio, rate = sound_rs.load(output)
            self.assertEqual((rate, audio.shape[1]), (44100, 2))
            self.assertGreater(len(audio), 0)

    def test_convert_resamples_and_folds_to_mono(self):
        with tempfile.TemporaryDirectory() as directory:
            output = pathlib.Path(directory) / "mono.wav"
            result = run_cli(
                "convert",
                FIXTURES / "tone.wav",
                output,
                "--sample-rate",
                "22050",
                "--mono",
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            audio, rate = sound_rs.load(output)
            self.assertEqual((rate, audio.shape[1]), (22050, 1))
            self.assertAlmostEqual(len(audio) / rate, 0.25, places=2)

    def test_levels_json_and_human_output(self):
        result = run_cli("levels", FIXTURES / "tone.wav", "--json")
        self.assertEqual(result.returncode, 0, result.stderr)
        data = json.loads(result.stdout)
        self.assertEqual(
            set(data),
            {
                "file",
                "sample_rate",
                "channels",
                "frames",
                "duration_seconds",
                "peak",
                "rms",
                "peak_db",
                "rms_db",
            },
        )
        self.assertEqual((data["sample_rate"], data["channels"]), (44100, 2))
        self.assertEqual(data["frames"], 11025)
        self.assertAlmostEqual(data["duration_seconds"], 0.25, places=6)
        self.assertGreater(data["peak"], 0)
        self.assertGreater(data["rms"], 0)
        self.assertAlmostEqual(data["peak_db"], 20 * math.log10(data["peak"]), places=9)
        self.assertAlmostEqual(data["rms_db"], 20 * math.log10(data["rms"]), places=9)

        human = run_cli("levels", FIXTURES / "tone.wav")
        self.assertEqual(human.returncode, 0, human.stderr)
        self.assertIn("sample rate  44100 Hz", human.stdout)
        self.assertIn("frames       11025", human.stdout)
        self.assertIn("peak", human.stdout)
        self.assertIn("rms", human.stdout)

    def test_levels_zero_frame_json_reports_nulls(self):
        with tempfile.TemporaryDirectory() as directory:
            empty = pathlib.Path(directory) / "empty.wav"
            with wave.open(str(empty), "wb") as output:
                output.setnchannels(2)
                output.setsampwidth(2)
                output.setframerate(44100)
                output.writeframes(b"")
            result = run_cli("levels", empty, "--json")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertNotIn("NaN", result.stdout)
            self.assertNotIn("Infinity", result.stdout)
            data = json.loads(result.stdout)
            self.assertEqual((data["sample_rate"], data["channels"]), (44100, 2))
            self.assertEqual(data["frames"], 0)
            self.assertEqual(data["duration_seconds"], 0.0)
            self.assertEqual(data["peak"], 0.0)
            self.assertEqual(data["rms"], 0.0)
            self.assertIsNone(data["peak_db"])
            self.assertIsNone(data["rms_db"])
            for key in ("duration_seconds", "peak", "rms"):
                self.assertTrue(math.isfinite(data[key]), (key, data[key]))

    def test_convert_failure_leaves_no_temp_files(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = pathlib.Path(directory)
            bad = directory / "nonfinite.wav"
            data = struct.pack("<f", float("nan"))
            header = struct.pack(
                "<4sI4s4sIHHIIHH4sI",
                b"RIFF",
                36 + len(data),
                b"WAVE",
                b"fmt ",
                16,
                3,
                1,
                8000,
                32000,
                4,
                32,
                b"data",
                len(data),
            )
            bad.write_bytes(header + data)
            output = directory / "out.wav"
            output.write_bytes(b"existing")
            result = run_cli("convert", bad, output)
            self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
            self.assertIn("finite", result.stderr)
            self.assertEqual(output.read_bytes(), b"existing")
            self.assertEqual(list(directory.glob("*.tmp")), [])

    def test_edit_writes_trimmed_faded_normalized_wav(self):
        with tempfile.TemporaryDirectory() as directory:
            output = pathlib.Path(directory) / "edited.wav"
            result = run_cli(
                "edit",
                FIXTURES / "tone.mp3",
                output,
                "--start", "0.05",
                "--end", "0.2",
                "--fade-in", "0.02",
                "--fade-out", "0.02",
                "--gain", "-6",
                "--normalize", "0.8",
                "--subtype", "pcm24",
                "--json",
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            summary = json.loads(result.stdout)
            self.assertEqual(
                set(summary),
                {
                    "input", "output", "subtype", "sample_rate", "channels",
                    "frames", "duration_seconds", "peak", "rms", "bytes",
                },
            )
            self.assertEqual(summary["frames"], 6615)
            self.assertEqual((summary["sample_rate"], summary["channels"]), (44100, 2))
            self.assertEqual(summary["subtype"], "pcm24")
            self.assertAlmostEqual(summary["duration_seconds"], 0.15, places=9)
            self.assertAlmostEqual(summary["peak"], 0.8, places=3)
            self.assertGreater(summary["rms"], 0)
            self.assertEqual(summary["bytes"], output.stat().st_size)
            audio, rate = sound_rs.load(output)
            self.assertEqual((rate, audio.shape), (44100, (6615, 2)))
            self.assertLess(float(abs(audio[0]).max()), 1e-3)
            self.assertLess(float(abs(audio[-1]).max()), 1e-3)

            human = run_cli("edit", FIXTURES / "tone.wav", pathlib.Path(directory) / "h.wav")
            self.assertEqual(human.returncode, 0, human.stderr)
            self.assertTrue(human.stdout.startswith("wrote "))

    def test_edit_bad_usage_exits_two(self):
        for bad in (
            ("edit",),
            ("edit", FIXTURES / "tone.wav"),
            ("edit", "a.wav", "b.wav", "--normalize", "0"),
            ("edit", "a.wav", "b.wav", "--start", "0.2", "--end", "0.1"),
            ("edit", "a.wav", "b.wav", "--gain", "NaN"),
            ("edit", "a.wav", "b.wav", "--nope"),
        ):
            result = run_cli(*bad)
            self.assertEqual(result.returncode, 2, (bad, result.stderr))
            self.assertTrue(result.stderr.startswith("soundrs:"), result.stderr)

    def test_bad_usage_exits_two(self):
        result = run_cli("convert", FIXTURES / "tone.wav")
        self.assertEqual(result.returncode, 2)
        self.assertIn("convert needs", result.stderr)

        result = run_cli(
            "convert", FIXTURES / "tone.wav", "out.wav", "--subtype", "mp3"
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("Unknown subtype", result.stderr)

        result = run_cli(
            "convert", FIXTURES / "tone.wav", "out.wav", "--sample-rate", "0"
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("--sample-rate", result.stderr)

        result = run_cli("levels")
        self.assertEqual(result.returncode, 2)
        self.assertIn("levels needs", result.stderr)

    def test_bad_destination_extension_is_rejected_before_decoding(self):
        with tempfile.TemporaryDirectory() as directory:
            missing = pathlib.Path(directory) / "missing.flac"
            output = pathlib.Path(directory) / "out.mp3"
            for command in ("convert", "edit"):
                result = run_cli(command, missing, output)
                self.assertEqual(result.returncode, 1, (command, result.stderr))
                self.assertIn("Only .wav", result.stderr)
                self.assertNotIn("Cannot open", result.stderr)
                self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
