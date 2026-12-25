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
        for name in ("audio_info", "audio_levels", "convert", "edit_audio", "mix_audio"):
            self.assertIn(name, instructions)
        tools = responses[1]["result"]["tools"]
        self.assertEqual(
            [tool["name"] for tool in tools],
            ["audio_info", "audio_levels", "convert", "edit_audio", "mix_audio"],
        )
        mix = next(tool for tool in tools if tool["name"] == "mix_audio")
        self.assertEqual(mix["inputSchema"]["properties"]["inputs"]["minItems"], 2)
        self.assertEqual(mix["inputSchema"]["properties"]["inputs"]["type"], "array")
        self.assertEqual(mix["inputSchema"]["required"], ["inputs", "output"])
        self.assertFalse(mix["inputSchema"]["additionalProperties"])
        edit = next(tool for tool in tools if tool["name"] == "edit_audio")
        self.assertIn("normalize_lufs", edit["inputSchema"]["properties"])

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
        self.assertIsInstance(levels["lufs"], float)
        self.assertTrue(math.isfinite(levels["lufs"]))
        self.assertLess(levels["lufs"], 0)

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
            self.assertIn("Unsupported output format", texts[5])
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
                },
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {
                        "name": "edit_audio",
                        "arguments": {
                            "input": str(pathlib.Path("/missing/missing.wav")),
                            "output": "x.wav",
                            "normalize_lufs": 1.0,
                        },
                    },
                },
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {
                        "name": "edit_audio",
                        "arguments": {
                            "input": str(pathlib.Path("/missing/missing.wav")),
                            "output": "x.flac",
                            "subtype": "float32",
                        },
                    },
                },
            ]
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        responses = [json.loads(line) for line in result.stdout.splitlines()]
        self.assertEqual(len(responses), 3)
        self.assertTrue(responses[0]["result"]["isError"])
        self.assertIn("normalize_peak", responses[0]["result"]["content"][0]["text"])
        self.assertTrue(responses[1]["result"]["isError"])
        text = responses[1]["result"]["content"][0]["text"]
        self.assertIn("normalize_lufs", text)
        self.assertNotIn("Cannot open", text)
        self.assertTrue(responses[2]["result"]["isError"])
        text = responses[2]["result"]["content"][0]["text"]
        self.assertIn("FLAC", text)
        self.assertNotIn("Cannot open", text)

    def test_convert_and_edit_and_mix_write_flac_and_aiff(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = pathlib.Path(directory)
            flac = directory / "converted.flac"
            aiff = directory / "converted.aiff"
            edited_flac = directory / "edited.flac"
            edited_aiff = directory / "edited.aiff"
            mixed_flac = directory / "mix.flac"
            mixed_aiff = directory / "mix.aiff"
            requests = [
                {
                    "name": "convert",
                    "arguments": {
                        "input": str(FIXTURES / "tone.wav"),
                        "output": str(flac),
                        "subtype": "pcm24",
                    },
                },
                {
                    "name": "convert",
                    "arguments": {
                        "input": str(FIXTURES / "tone.wav"),
                        "output": str(aiff),
                        "subtype": "float32",
                    },
                },
                {
                    "name": "edit_audio",
                    "arguments": {
                        "input": str(FIXTURES / "tone.wav"),
                        "output": str(edited_flac),
                        "subtype": "pcm24",
                        "normalize_lufs": -20.0,
                    },
                },
                {
                    "name": "edit_audio",
                    "arguments": {
                        "input": str(FIXTURES / "tone.wav"),
                        "output": str(edited_aiff),
                        "subtype": "float32",
                        "start_seconds": 0.05,
                        "end_seconds": 0.15,
                        "gain_db": -3.0,
                    },
                },
                {
                    "name": "mix_audio",
                    "arguments": {
                        "inputs": [
                            str(FIXTURES / "tone.wav"),
                            str(FIXTURES / "tone.flac"),
                        ],
                        "output": str(mixed_flac),
                        "gains_db": [-6.0, 0.0],
                        "normalize": True,
                        "subtype": "pcm24",
                    },
                },
                {
                    "name": "mix_audio",
                    "arguments": {
                        "inputs": [
                            str(FIXTURES / "tone.wav"),
                            str(FIXTURES / "tone.flac"),
                        ],
                        "output": str(mixed_aiff),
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
                self.assertFalse(response["result"]["isError"], response)

            converted_flac = json.loads(responses[0]["result"]["content"][0]["text"])
            self.assertEqual(converted_flac["subtype"], "pcm24")
            self.assertEqual(converted_flac["bytes"], flac.stat().st_size)
            audio, rate = sound_rs.load(flac)
            self.assertEqual((rate, audio.shape), (44100, (11025, 2)))

            converted_aiff = json.loads(responses[1]["result"]["content"][0]["text"])
            self.assertEqual(converted_aiff["subtype"], "float32")
            audio, rate = sound_rs.load(aiff)
            self.assertEqual((rate, audio.shape), (44100, (11025, 2)))

            edit_flac = json.loads(responses[2]["result"]["content"][0]["text"])
            self.assertEqual(edit_flac["frames"], 11025)
            self.assertEqual(edit_flac["subtype"], "pcm24")
            self.assertEqual(edit_flac["bytes"], edited_flac.stat().st_size)
            audio, rate = sound_rs.load(edited_flac)
            self.assertEqual((rate, audio.shape), (44100, (11025, 2)))

            edit_aiff = json.loads(responses[3]["result"]["content"][0]["text"])
            self.assertEqual(edit_aiff["frames"], 4410)
            self.assertEqual(edit_aiff["subtype"], "float32")
            audio, rate = sound_rs.load(edited_aiff)
            self.assertEqual((rate, audio.shape), (44100, (4410, 2)))

            mix_flac = json.loads(responses[4]["result"]["content"][0]["text"])
            self.assertEqual(
                set(mix_flac),
                {
                    "output", "inputs", "subtype", "sample_rate", "channels",
                    "frames", "duration_seconds", "peak", "rms", "bytes",
                },
            )
            self.assertEqual(mix_flac["subtype"], "pcm24")
            self.assertEqual(
                (mix_flac["sample_rate"], mix_flac["channels"], mix_flac["frames"]),
                (44100, 2, 11025),
            )
            self.assertAlmostEqual(mix_flac["duration_seconds"], 0.25, places=9)
            self.assertAlmostEqual(mix_flac["peak"], 1.0, places=3)
            self.assertGreater(mix_flac["rms"], 0)
            self.assertEqual(mix_flac["bytes"], mixed_flac.stat().st_size)
            self.assertEqual(mix_flac["inputs"][0], str(FIXTURES / "tone.wav"))
            audio, rate = sound_rs.load(mixed_flac)
            self.assertEqual((rate, audio.shape), (44100, (11025, 2)))

            mix_aiff = json.loads(responses[5]["result"]["content"][0]["text"])
            self.assertEqual(mix_aiff["subtype"], "pcm16")
            self.assertEqual(mix_aiff["frames"], 11025)
            audio, rate = sound_rs.load(mixed_aiff)
            self.assertEqual((rate, audio.shape), (44100, (11025, 2)))

            levels = run_mcp(
                [
                    {
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "tools/call",
                        "params": {
                            "name": "audio_levels",
                            "arguments": {"path": str(edited_flac)},
                        },
                    }
                ]
            )
            self.assertEqual(levels.returncode, 0, levels.stderr)
            response = json.loads(levels.stdout)
            self.assertFalse(response["result"]["isError"])
            measured = json.loads(response["result"]["content"][0]["text"])["lufs"]
            self.assertAlmostEqual(measured, -20.0, places=1)

    def test_mix_audio_rejects_bad_arguments_before_decoding(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = pathlib.Path(directory)
            output = directory / "out.wav"
            output.write_bytes(b"keep")
            missing = str(directory / "missing.wav")
            bad_cases = [
                ("inputs", {"inputs": [missing], "output": str(output)}),
                ("inputs", {"inputs": "nope", "output": str(output)}),
                ("inputs", {"inputs": [missing, 7], "output": str(output)}),
                ("output", {"inputs": [missing, missing]}),
                ("gains_db", {"inputs": [missing, missing], "output": str(output), "gains_db": [0.0]}),
                ("gains_db", {"inputs": [missing, missing], "output": str(output), "gains_db": [0.0, "loud"]}),
                ("gains_db", {"inputs": [missing, missing], "output": str(output), "gains_db": 3}),
                ("normalize", {"inputs": [missing, missing], "output": str(output), "normalize": "yes"}),
                ("subtype", {"inputs": [missing, missing], "output": str(output), "subtype": 3}),
                ("bogus", {"inputs": [missing, missing], "output": str(output), "bogus": 1}),
                ("output", {"inputs": [missing, missing], "output": str(directory / "out.mp3")}),
                ("subtype", {"inputs": [missing, missing], "output": str(directory / "out.flac"), "subtype": "float32"}),
            ]
            result = run_mcp(
                [
                    {
                        "jsonrpc": "2.0",
                        "id": index + 1,
                        "method": "tools/call",
                        "params": {"name": "mix_audio", "arguments": arguments},
                    }
                    for index, (_, arguments) in enumerate(bad_cases)
                ]
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            responses = [json.loads(line) for line in result.stdout.splitlines()]
            self.assertEqual(len(responses), len(bad_cases))
            for (key, arguments), response in zip(bad_cases, responses):
                self.assertTrue(response["result"]["isError"], arguments)
                text = response["result"]["content"][0]["text"]
                self.assertIn(key, text, (key, arguments, text))
                self.assertNotIn("Cannot open", text, (key, arguments, text))
            self.assertEqual(output.read_bytes(), b"keep")
            self.assertFalse((directory / "out.mp3").exists())
            self.assertFalse((directory / "out.flac").exists())

    def test_audio_levels_zero_frame_reports_null_lufs(self):
        with tempfile.TemporaryDirectory() as directory:
            import wave

            empty = pathlib.Path(directory) / "empty.wav"
            with wave.open(str(empty), "wb") as output:
                output.setnchannels(2)
                output.setsampwidth(2)
                output.setframerate(44100)
                output.writeframes(b"")
            result = run_mcp(
                [
                    {
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "tools/call",
                        "params": {
                            "name": "audio_levels",
                            "arguments": {"path": str(empty)},
                        },
                    }
                ]
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            response = json.loads(result.stdout)
            self.assertFalse(response["result"]["isError"])
            levels = json.loads(response["result"]["content"][0]["text"])
            self.assertEqual(levels["frames"], 0)
            self.assertIsNone(levels["lufs"])
            self.assertIsNone(levels["peak_db"])
            self.assertIsNone(levels["rms_db"])


if __name__ == "__main__":
    unittest.main()
