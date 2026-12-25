"""MCP stdio regression: initialize, tools/list and tools/call."""

import json
import math
import pathlib
import subprocess
import sys
import tempfile
import unittest

import sound_rs

FIXTURES = pathlib.Path(__file__).parent / "fixtures"
CLI = "import sound_rs, sys; sys.exit(sound_rs.cli())"


def run_mcp(requests):
    payload = "".join(json.dumps(request) + "\n" for request in requests)
    return subprocess.run(
        [sys.executable, "-c", CLI, "mcp"],
        input=payload,
        capture_output=True,
        text=True,
        timeout=60,
    )


class McpTests(unittest.TestCase):
    def test_initialize_and_list_tools(self):
        result = run_mcp(
            [
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {"protocolVersion": "2025-06-18"},
                },
                {"jsonrpc": "2.0", "method": "notifications/initialized"},
                {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            ]
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        responses = [json.loads(line) for line in result.stdout.splitlines()]
        self.assertEqual(responses[0]["result"]["serverInfo"]["name"], "sound_rs")
        instructions = responses[0]["result"]["instructions"]
        for name in ("audio_info", "audio_levels", "convert", "edit_audio"):
            self.assertIn(name, instructions)
        self.assertEqual(
            [tool["name"] for tool in responses[1]["result"]["tools"]],
            ["audio_info", "audio_levels", "convert", "edit_audio"],
        )

    def test_tools_call_info_and_convert(self):
        with tempfile.TemporaryDirectory() as directory:
            output = pathlib.Path(directory) / "out.wav"
            result = run_mcp(
                [
                    {
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "tools/call",
                        "params": {
                            "name": "audio_info",
                            "arguments": {"path": str(FIXTURES / "tone.wav")},
                        },
                    },
                    {
                        "jsonrpc": "2.0",
                        "id": 2,
                        "method": "tools/call",
                        "params": {
                            "name": "convert",
                            "arguments": {
                                "input": str(FIXTURES / "tone.mp3"),
                                "output": str(output),
                                "subtype": "pcm24",
                            },
                        },
                    },
                ]
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            responses = [json.loads(line) for line in result.stdout.splitlines()]
            info = json.loads(responses[0]["result"]["content"][0]["text"])
            self.assertEqual((info["sample_rate"], info["channels"]), (44100, 2))
            self.assertEqual((info["codec"], info["bit_depth"]), ("pcm_s16le", 16))
            self.assertEqual(info["frames"], 11025)
            self.assertAlmostEqual(info["duration_seconds"], 0.25, places=3)
            converted = json.loads(responses[1]["result"]["content"][0]["text"])
            self.assertTrue(output.is_file())
            self.assertGreater(converted["bytes"], 0)

    def test_edit_audio_trims_fades_and_normalizes(self):
        with tempfile.TemporaryDirectory() as directory:
            output = pathlib.Path(directory) / "edited.wav"
            result = run_mcp(
                [
                    {
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "tools/call",
                        "params": {
                            "name": "edit_audio",
                            "arguments": {
                                "input": str(FIXTURES / "tone.wav"),
                                "output": str(output),
                                "subtype": "float32",
                                "start_seconds": 0.05,
                                "end_seconds": 0.15,
                                "gain_db": -3.0,
                                "fade_in_seconds": 0.01,
                                "fade_out_seconds": 0.01,
                                "normalize_peak": 0.5,
                            },
                        },
                    }
                ]
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            response = json.loads(result.stdout)
            self.assertFalse(response["result"]["isError"])
            summary = json.loads(response["result"]["content"][0]["text"])
            self.assertEqual(summary["frames"], 4410)
            self.assertEqual(summary["channels"], 2)
            self.assertEqual(summary["subtype"], "float32")
            self.assertAlmostEqual(summary["duration_seconds"], 0.1, places=9)
            self.assertAlmostEqual(summary["peak"], 0.5, places=6)
            self.assertGreater(summary["rms"], 0)
            self.assertEqual(summary["bytes"], output.stat().st_size)
            audio, rate = sound_rs.load(output)
            self.assertEqual((rate, audio.shape), (44100, (4410, 2)))

    def test_audio_levels_returns_levels(self):
        result = run_mcp(
            [
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {
                        "name": "audio_levels",
                        "arguments": {"path": str(FIXTURES / "tone.wav")},
                    },
                }
            ]
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        response = json.loads(result.stdout)
        self.assertFalse(response["result"]["isError"])
        levels = json.loads(response["result"]["content"][0]["text"])
        self.assertEqual(levels["sample_rate"], 44100)
        self.assertEqual(levels["channels"], 2)
        self.assertEqual(levels["frames"], 11025)
        self.assertAlmostEqual(levels["duration_seconds"], 0.25, places=6)
        self.assertGreater(levels["peak"], 0)
        self.assertGreater(levels["rms"], 0)
        self.assertAlmostEqual(
            levels["peak_db"], 20 * math.log10(levels["peak"]), places=9
        )
        self.assertAlmostEqual(levels["rms_db"], 20 * math.log10(levels["rms"]), places=9)

    def test_convert_resamples_and_folds_to_mono(self):
        with tempfile.TemporaryDirectory() as directory:
            output = pathlib.Path(directory) / "mono.wav"
            result = run_mcp(
                [
                    {
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "tools/call",
                        "params": {
                            "name": "convert",
                            "arguments": {
                                "input": str(FIXTURES / "tone.wav"),
                                "output": str(output),
                                "sample_rate": 22050,
                                "mono": True,
                                "subtype": "pcm16",
                            },
                        },
                    }
                ]
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            response = json.loads(result.stdout)
            self.assertFalse(response["result"]["isError"])
            summary = json.loads(response["result"]["content"][0]["text"])
            self.assertEqual(summary["sample_rate"], 22050)
            self.assertEqual(summary["channels"], 1)
            self.assertEqual(summary["subtype"], "pcm16")
            self.assertEqual(summary["bytes"], output.stat().st_size)
            audio, rate = sound_rs.load(output)
            self.assertEqual((rate, audio.shape[1]), (22050, 1))
            self.assertEqual(audio.shape[0], summary["frames"])
            self.assertAlmostEqual(summary["frames"] / 22050, 0.25, places=2)

    def test_rejects_non_string_subtype_unknown_arguments_and_bad_extension(self):
        with tempfile.TemporaryDirectory() as directory:
            output = pathlib.Path(directory) / "out.wav"
            requests = [
                {
                    "name": "convert",
                    "arguments": {
                        "input": str(FIXTURES / "tone.wav"),
                        "output": str(output),
                        "subtype": 123,
                    },
                },
                {
                    "name": "edit_audio",
                    "arguments": {
                        "input": str(FIXTURES / "tone.wav"),
                        "output": str(output),
                        "subtype": 123,
                    },
                },
                {
                    "name": "convert",
                    "arguments": {
                        "input": str(FIXTURES / "tone.wav"),
                        "output": str(output),
                        "bogus": 1,
                    },
                },
                {
                    "name": "convert",
                    "arguments": {
                        "input": str(FIXTURES / "tone.wav"),
                        "output": str(output),
                        "sample_rate": 0,
                    },
                },
                {
                    "name": "convert",
                    "arguments": {
                        "input": str(FIXTURES / "tone.wav"),
                        "output": str(output),
                        "mono": "yes",
                    },
                },
                {
                    "name": "edit_audio",
                    "arguments": {
                        "input": str(pathlib.Path(directory) / "missing.flac"),
                        "output": str(pathlib.Path(directory) / "out.mp3"),
                    },
                },
            ]
            result = run_mcp(
                [
                    {
                        "jsonrpc": "2.0",
                        "id": index + 1,
                        "method": "tools/call",
                        "params": request,
                    }
                    for index, request in enumerate(requests)
                ]
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            responses = [json.loads(line) for line in result.stdout.splitlines()]
            self.assertEqual(len(responses), len(requests))
            for response in responses:
                self.assertTrue(response["result"]["isError"])
            texts = [r["result"]["content"][0]["text"] for r in responses]
            self.assertIn("subtype", texts[0])
            self.assertIn("subtype", texts[1])
            self.assertIn("bogus", texts[2])
            self.assertIn("sample_rate", texts[3])
            self.assertIn("mono", texts[4])
            self.assertIn("Only .wav", texts[5])
            self.assertNotIn("Cannot open", texts[5])

    def test_edit_audio_reports_bad_arguments(self):
        result = run_mcp(
            [
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {
                        "name": "edit_audio",
                        "arguments": {
                            "input": str(FIXTURES / "tone.wav"),
                            "output": "x.wav",
                            "normalize_peak": "loud",
                        },
                    },
                }
            ]
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        response = json.loads(result.stdout)
        self.assertTrue(response["result"]["isError"])
        self.assertIn("normalize_peak", response["result"]["content"][0]["text"])


if __name__ == "__main__":
    unittest.main()
