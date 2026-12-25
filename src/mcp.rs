//! Minimal Model Context Protocol server over stdio.
//!
//! Exposes metadata and WAV conversion as MCP tools. No audio device is opened,
//! so it is safe in headless containers. One JSON-RPC message per line.

use serde_json::{json, Value};
use std::io::{BufRead, Write};

const PROTOCOL_VERSION: &str = "2024-11-05";
const SERVER_NAME: &str = "sound_rs";

pub(crate) fn run() -> i32 {
    let stdin = std::io::stdin();
    let mut stdout = std::io::stdout().lock();
    for line in stdin.lock().lines() {
        let line = match line {
            Ok(line) => line,
            Err(error) => {
                eprintln!("soundrs mcp: {error}");
                return 1;
            }
        };
        if line.trim().is_empty() {
            continue;
        }
        if let Some(response) = handle_line(&line) {
            if serde_json::to_writer(&mut stdout, &response).is_err() {
                return 1;
            }
            if stdout.write_all(b"\n").is_err() || stdout.flush().is_err() {
                return 1;
            }
        }
    }
    0
}

fn handle_line(line: &str) -> Option<Value> {
    let request: Value = match serde_json::from_str(line) {
        Ok(request) => request,
        Err(error) => {
            return Some(error_response(
                Value::Null,
                -32700,
                &format!("Parse error: {error}"),
            ))
        }
    };
    let id = request.get("id").cloned();
    let method = request.get("method").and_then(Value::as_str).unwrap_or("");
    match method {
        "initialize" => {
            let requested = request
                .pointer("/params/protocolVersion")
                .and_then(Value::as_str)
                .unwrap_or(PROTOCOL_VERSION);
            Some(result_response(
                id,
                json!({
                    "protocolVersion": requested,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": SERVER_NAME, "version": env!("CARGO_PKG_VERSION")},
                    "instructions": "Use audio_info for metadata (rate, channels, duration, frames, codec, bit depth), audio_levels for peak, RMS, dB and ITU-R BS.1770 LUFS levels, convert to write WAV, FLAC or AIFF files (optionally resampled or mono), edit_audio to trim, gain, fade, peak-normalize or LUFS-normalize into WAV, FLAC or AIFF, and mix_audio to mix two or more files with optional per-input gains and peak normalization. Paths are local; no audio device is opened."
                }),
            ))
        }
        "notifications/initialized" | "notifications/cancelled" | "exit" => None,
        "ping" => Some(result_response(id, json!({}))),
        "shutdown" => Some(result_response(id, Value::Null)),
        "tools/list" => Some(result_response(id, json!({"tools": tools()}))),
        "tools/call" => Some(call_tool(id, &request)),
        _ => {
            if id.is_some() {
                Some(error_response(
                    id.unwrap_or(Value::Null),
                    -32601,
                    &format!("Method not found: {method}"),
                ))
            } else {
                None
            }
        }
    }
}

fn tools() -> Value {
    json!([
        {
            "name": "audio_info",
            "description": "Read sample rate, channel count, duration, frame count, codec and bit depth from an audio file without decoding the whole file unless the header lacks those fields.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Local audio file path"}
                },
                "required": ["path"],
                "additionalProperties": false
            }
        },
        {
            "name": "audio_levels",
            "description": "Measure peak, RMS, decibel and ITU-R BS.1770-4 integrated LUFS levels across an audio file in a single pass. Files below 8000 Hz, silence and empty audio report lufs as null.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Local audio file path"}
                },
                "required": ["path"],
                "additionalProperties": false
            }
        },
        {
            "name": "convert",
            "description": "Decode any supported audio file and write a WAV, FLAC or AIFF file (by output extension), optionally resampling and/or downmixing to mono. FLAC accepts pcm16 and pcm24 only.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "input": {"type": "string", "description": "Local input path"},
                    "output": {"type": "string", "description": "Destination .wav, .flac or .aiff path"},
                    "subtype": {
                        "type": "string",
                        "enum": ["pcm16", "pcm24", "float32"],
                        "default": "pcm16"
                    },
                    "sample_rate": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "Resample output to this rate in Hz; default keeps the input rate"
                    },
                    "mono": {
                        "type": "boolean",
                        "default": false,
                        "description": "Downmix all channels to mono"
                    }
                },
                "required": ["input", "output"],
                "additionalProperties": false
            }
        },
        {
            "name": "edit_audio",
            "description": "Decode an audio file, apply edit operations in the fixed order trim -> gain (dB) -> linear fade -> normalize -> normalize_lufs, and write a WAV, FLAC or AIFF file (by output extension). Times are seconds; returns a JSON summary with frames, duration_seconds, peak and rms.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "input": {"type": "string", "description": "Local input path"},
                    "output": {"type": "string", "description": "Destination .wav, .flac or .aiff path"},
                    "subtype": {
                        "type": "string",
                        "enum": ["pcm16", "pcm24", "float32"],
                        "default": "pcm16"
                    },
                    "start_seconds": {"type": "number", "minimum": 0, "default": 0, "description": "Trim start in seconds"},
                    "end_seconds": {"type": "number", "minimum": 0, "description": "Trim end in seconds; default is the file end"},
                    "gain_db": {"type": "number", "description": "Amplitude gain in dB: 10 ** (db / 20)"},
                    "fade_in_seconds": {"type": "number", "minimum": 0, "default": 0, "description": "Linear fade-in length in seconds"},
                    "fade_out_seconds": {"type": "number", "minimum": 0, "default": 0, "description": "Linear fade-out length in seconds"},
                    "normalize_peak": {"type": "number", "exclusiveMinimum": 0, "description": "Linear target peak amplitude, e.g. 0.9"},
                    "normalize_lufs": {"type": "number", "minimum": -100, "maximum": 0, "description": "Integrated loudness target in LUFS (-100..0), applied after peak normalize"}
                },
                "required": ["input", "output"],
                "additionalProperties": false
            }
        },
        {
            "name": "mix_audio",
            "description": "Decode two or more audio files, resample mismatched sample rates to the first input's rate, mix with optional per-input gains (dB) and optional peak normalization, and write a WAV, FLAC or AIFF file (by output extension). FLAC accepts pcm16 and pcm24 only; returns a JSON summary.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "inputs": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": 2,
                        "description": "Input audio file paths in mix order"
                    },
                    "output": {"type": "string", "description": "Destination .wav, .flac or .aiff path"},
                    "gains_db": {
                        "type": "array",
                        "items": {"type": "number"},
                        "description": "Optional per-input gain in dB; length must match inputs"
                    },
                    "normalize": {
                        "type": "boolean",
                        "default": false,
                        "description": "Normalize the mixed output peak to 1.0"
                    },
                    "subtype": {
                        "type": "string",
                        "enum": ["pcm16", "pcm24", "float32"],
                        "default": "pcm16"
                    }
                },
                "required": ["inputs", "output"],
                "additionalProperties": false
            }
        }
    ])
}

fn optional_number(args: &Value, key: &str) -> Result<Option<f64>, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_f64()
            .map(Some)
            .ok_or_else(|| format!("'{key}' must be a number")),
    }
}

fn parse_subtype(args: &Value) -> Result<crate::writer::Subtype, String> {
    let name = match args.get("subtype") {
        None | Some(Value::Null) => "pcm16",
        Some(Value::String(value)) => value.as_str(),
        Some(_) => return Err("'subtype' must be a string".to_string()),
    };
    crate::writer::Subtype::parse(Some(name))
}

fn optional_positive_u32(args: &Value, key: &str) -> Result<Option<u32>, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => match value.as_u64() {
            Some(number) if (1..=u32::MAX as u64).contains(&number) => Ok(Some(number as u32)),
            _ => Err(format!("'{key}' must be a positive integer")),
        },
    }
}

fn optional_bool(args: &Value, key: &str) -> Result<Option<bool>, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(value)) => Ok(Some(*value)),
        Some(_) => Err(format!("'{key}' must be a boolean")),
    }
}

fn allowed_arguments(name: &str) -> Option<&'static [&'static str]> {
    match name {
        "audio_info" | "audio_levels" => Some(&["path"]),
        "convert" => Some(&["input", "output", "subtype", "sample_rate", "mono"]),
        "edit_audio" => Some(&[
            "input",
            "output",
            "subtype",
            "start_seconds",
            "end_seconds",
            "gain_db",
            "fade_in_seconds",
            "fade_out_seconds",
            "normalize_peak",
            "normalize_lufs",
        ]),
        "mix_audio" => Some(&["inputs", "output", "gains_db", "normalize", "subtype"]),
        _ => None,
    }
}

fn call_tool(id: Option<Value>, request: &Value) -> Value {
    let name = request
        .pointer("/params/name")
        .and_then(Value::as_str)
        .unwrap_or("");
    let Some(allowed) = allowed_arguments(name) else {
        return tool_error(id, &format!("Unknown tool '{name}'"));
    };
    let empty = Value::Object(serde_json::Map::new());
    let args = match request.pointer("/params/arguments") {
        None => &empty,
        Some(value @ Value::Object(_)) => value,
        Some(_) => return tool_error(id, "Tool arguments must be a JSON object"),
    };
    if let Some(map) = args.as_object() {
        for key in map.keys() {
            if !allowed.contains(&key.as_str()) {
                return tool_error(id, &format!("Unknown argument '{key}' for tool '{name}'"));
            }
        }
    }
    match name {
        "audio_info" => {
            let Some(path) = args.get("path").and_then(Value::as_str) else {
                return tool_error(id, "audio_info requires a string 'path'");
            };
            match crate::audio::details(path) {
                Ok(details) => tool_text(
                    id,
                    &json!({
                        "file": path,
                        "sample_rate": details.sample_rate,
                        "channels": details.channels,
                        "duration_seconds": details.duration_seconds,
                        "frames": details.frames,
                        "codec": details.codec,
                        "bit_depth": details.bit_depth
                    })
                    .to_string(),
                ),
                Err(message) => tool_error(id, &message),
            }
        }
        "audio_levels" => {
            let Some(path) = args.get("path").and_then(Value::as_str) else {
                return tool_error(id, "audio_levels requires a string 'path'");
            };
            match crate::cli::stream_levels(path) {
                Ok(levels) => tool_text(
                    id,
                    &json!({
                        "file": path,
                        "sample_rate": levels.sample_rate,
                        "channels": levels.channels,
                        "frames": levels.frames,
                        "duration_seconds": levels.duration_seconds,
                        "peak": levels.peak,
                        "rms": levels.rms,
                        "peak_db": levels.peak_db,
                        "rms_db": levels.rms_db,
                        "lufs": levels.lufs
                    })
                    .to_string(),
                ),
                Err(message) => tool_error(id, &message),
            }
        }
        "convert" => {
            let (Some(input), Some(output)) = (
                args.get("input").and_then(Value::as_str),
                args.get("output").and_then(Value::as_str),
            ) else {
                return tool_error(id, "convert requires string 'input' and 'output'");
            };
            let format = match parse_subtype(args) {
                Ok(format) => format,
                Err(message) => return tool_error(id, &message),
            };
            let sample_rate = match optional_positive_u32(args, "sample_rate") {
                Ok(rate) => rate,
                Err(message) => return tool_error(id, &message),
            };
            let mono = match optional_bool(args, "mono") {
                Ok(mono) => mono.unwrap_or(false),
                Err(message) => return tool_error(id, &message),
            };
            match crate::cli::stream_convert(input, output, format, sample_rate, mono) {
                Ok(summary) => tool_text(
                    id,
                    &json!({
                        "input": input,
                        "output": output,
                        "subtype": format.name(),
                        "sample_rate": summary.sample_rate,
                        "channels": summary.channels,
                        "frames": summary.frames,
                        "bytes": summary.bytes
                    })
                    .to_string(),
                ),
                Err(message) => tool_error(id, &message),
            }
        }
        "edit_audio" => {
            let (Some(input), Some(output)) = (
                args.get("input").and_then(Value::as_str),
                args.get("output").and_then(Value::as_str),
            ) else {
                return tool_error(id, "edit_audio requires string 'input' and 'output'");
            };
            let format = match parse_subtype(args) {
                Ok(format) => format,
                Err(message) => return tool_error(id, &message),
            };
            let options = (|| -> Result<crate::edit::FileEditOptions, String> {
                Ok(crate::edit::FileEditOptions {
                    start_seconds: optional_number(args, "start_seconds")?.unwrap_or(0.0),
                    end_seconds: optional_number(args, "end_seconds")?,
                    gain_db: optional_number(args, "gain_db")?,
                    fade_in_seconds: optional_number(args, "fade_in_seconds")?.unwrap_or(0.0),
                    fade_out_seconds: optional_number(args, "fade_out_seconds")?.unwrap_or(0.0),
                    normalize_peak: optional_number(args, "normalize_peak")?,
                })
            })();
            let options = match options {
                Ok(options) => options,
                Err(message) => return tool_error(id, &message),
            };
            let normalize_lufs = match optional_number(args, "normalize_lufs") {
                Ok(Some(value)) if !value.is_finite() || !(-100.0..=0.0).contains(&value) => {
                    return tool_error(id, "'normalize_lufs' must be finite and between -100 and 0")
                }
                Ok(value) => value,
                Err(message) => return tool_error(id, &message),
            };
            match crate::cli::edit_file(input, output, format, &options, normalize_lufs) {
                Ok(result) => tool_text(
                    id,
                    &json!({
                        "input": input,
                        "output": output,
                        "subtype": format.name(),
                        "sample_rate": result.sample_rate,
                        "channels": result.channels,
                        "frames": result.frames,
                        "duration_seconds": result.duration_seconds,
                        "peak": result.peak,
                        "rms": result.rms,
                        "bytes": result.bytes
                    })
                    .to_string(),
                ),
                Err(message) => tool_error(id, &message),
            }
        }
        "mix_audio" => {
            let inputs = match args.get("inputs") {
                Some(Value::Array(items)) if items.len() >= 2 => {
                    let mut paths = Vec::with_capacity(items.len());
                    for item in items {
                        let Some(path) = item.as_str() else {
                            return tool_error(id, "'inputs' must contain only strings");
                        };
                        paths.push(path.to_string());
                    }
                    paths
                }
                Some(Value::Array(_)) => {
                    return tool_error(id, "'inputs' must contain at least 2 file paths")
                }
                _ => return tool_error(id, "'inputs' must be an array of strings"),
            };
            let Some(output) = args.get("output").and_then(Value::as_str) else {
                return tool_error(id, "mix_audio requires a string 'output'");
            };
            let format = match parse_subtype(args) {
                Ok(format) => format,
                Err(message) => return tool_error(id, &message),
            };
            let normalize = match optional_bool(args, "normalize") {
                Ok(normalize) => normalize.unwrap_or(false),
                Err(message) => return tool_error(id, &message),
            };
            let gains_db = match args.get("gains_db") {
                None | Some(Value::Null) => vec![0.0; inputs.len()],
                Some(Value::Array(values)) => {
                    if values.len() != inputs.len() {
                        return tool_error(
                            id,
                            &format!(
                                "'gains_db' must have the same length as 'inputs' ({} != {})",
                                values.len(),
                                inputs.len()
                            ),
                        );
                    }
                    let mut gains = Vec::with_capacity(values.len());
                    for value in values {
                        let Some(gain) = value.as_f64() else {
                            return tool_error(id, "'gains_db' must contain only numbers");
                        };
                        if !gain.is_finite() {
                            return tool_error(id, "'gains_db' values must be finite");
                        }
                        gains.push(gain);
                    }
                    gains
                }
                Some(_) => return tool_error(id, "'gains_db' must be an array of numbers"),
            };
            match crate::cli::mix_files(output, &inputs, &gains_db, normalize, format) {
                Ok(summary) => tool_text(
                    id,
                    &json!({
                        "output": output,
                        "inputs": inputs,
                        "subtype": format.name(),
                        "sample_rate": summary.sample_rate,
                        "channels": summary.channels,
                        "frames": summary.frames,
                        "duration_seconds": summary.duration_seconds,
                        "peak": summary.peak,
                        "rms": summary.rms,
                        "bytes": summary.bytes
                    })
                    .to_string(),
                ),
                Err(message) => tool_error(id, &message),
            }
        }
        _ => tool_error(id, &format!("Unknown tool '{name}'")),
    }
}

fn result_response(id: Option<Value>, result: Value) -> Value {
    json!({"jsonrpc": "2.0", "id": id.unwrap_or(Value::Null), "result": result})
}

fn error_response(id: Value, code: i64, message: &str) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": {"code": code, "message": message}
    })
}

fn tool_text(id: Option<Value>, text: &str) -> Value {
    result_response(
        id,
        json!({"content": [{"type": "text", "text": text}], "isError": false}),
    )
}

fn tool_error(id: Option<Value>, message: &str) -> Value {
    result_response(
        id,
        json!({"content": [{"type": "text", "text": message}], "isError": true}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(name: &str) -> String {
        format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"))
    }

    fn temp_dir(label: &str) -> std::path::PathBuf {
        let directory =
            std::env::temp_dir().join(format!("sound_rs_mcp_{label}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&directory);
        std::fs::create_dir_all(&directory).unwrap();
        directory
    }

    #[test]
    fn initialize_reports_tools() {
        let response = handle_line(r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18"}}"#)
            .unwrap();
        assert_eq!(response["result"]["protocolVersion"], "2025-06-18");
        assert_eq!(response["result"]["capabilities"]["tools"], json!({}));
        assert_eq!(response["result"]["serverInfo"]["name"], "sound_rs");
        let instructions = response["result"]["instructions"].as_str().unwrap();
        for name in [
            "audio_info",
            "audio_levels",
            "convert",
            "edit_audio",
            "mix_audio",
        ] {
            assert!(instructions.contains(name), "{instructions}");
        }
    }

    #[test]
    fn tools_list_contains_all_tools() {
        let response = handle_line(r#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#).unwrap();
        let tools = response["result"]["tools"].as_array().unwrap();
        let names: Vec<_> = tools
            .iter()
            .map(|tool| tool["name"].as_str().unwrap())
            .collect();
        assert_eq!(
            names,
            [
                "audio_info",
                "audio_levels",
                "convert",
                "edit_audio",
                "mix_audio"
            ]
        );
        let levels = tools
            .iter()
            .find(|tool| tool["name"] == "audio_levels")
            .unwrap();
        assert_eq!(
            levels["inputSchema"]["properties"]["path"]["type"],
            "string"
        );
        let convert = tools.iter().find(|tool| tool["name"] == "convert").unwrap();
        assert_eq!(
            convert["inputSchema"]["properties"]["sample_rate"]["type"],
            "integer"
        );
        assert_eq!(
            convert["inputSchema"]["properties"]["mono"]["type"],
            "boolean"
        );
        let edit = tools
            .iter()
            .find(|tool| tool["name"] == "edit_audio")
            .unwrap();
        assert_eq!(
            edit["inputSchema"]["properties"]["normalize_lufs"]["type"],
            "number"
        );
        let mix = tools
            .iter()
            .find(|tool| tool["name"] == "mix_audio")
            .unwrap();
        assert_eq!(mix["inputSchema"]["properties"]["inputs"]["type"], "array");
        assert_eq!(mix["inputSchema"]["properties"]["inputs"]["minItems"], 2);
        assert_eq!(
            mix["inputSchema"]["properties"]["gains_db"]["type"],
            "array"
        );
        assert_eq!(
            mix["inputSchema"]["properties"]["normalize"]["type"],
            "boolean"
        );
        assert_eq!(mix["inputSchema"]["required"], json!(["inputs", "output"]));
        assert_eq!(mix["inputSchema"]["additionalProperties"], false);
    }

    #[test]
    fn audio_info_reads_the_fixture() {
        let path = format!("{}/tests/fixtures/tone.wav", env!("CARGO_MANIFEST_DIR"));
        let request = json!({
            "jsonrpc": "2.0", "id": 3, "method": "tools/call",
            "params": {"name": "audio_info", "arguments": {"path": path}}
        });
        let response = handle_line(&request.to_string()).unwrap();
        assert_eq!(response["result"]["isError"], false);
        let text = response["result"]["content"][0]["text"].as_str().unwrap();
        let info: Value = serde_json::from_str(text).unwrap();
        assert_eq!(info["sample_rate"], 44100);
        assert_eq!(info["channels"], 2);
    }

    #[test]
    fn convert_writes_a_wav() {
        let directory = std::env::temp_dir().join(format!("sound_rs_mcp_{}", std::process::id()));
        std::fs::create_dir_all(&directory).unwrap();
        let input = format!("{}/tests/fixtures/tone.mp3", env!("CARGO_MANIFEST_DIR"));
        let output = directory.join("out.wav");
        let request = json!({
            "jsonrpc": "2.0", "id": 4, "method": "tools/call",
            "params": {"name": "convert", "arguments": {"input": input, "output": output, "subtype": "pcm24"}}
        });
        let response = handle_line(&request.to_string()).unwrap();
        assert_eq!(response["result"]["isError"], false);
        assert!(output.is_file());
        let info = crate::audio::info_or_decode(output.to_str().unwrap()).unwrap();
        assert_eq!((info.0, info.1), (44100, 2));
        std::fs::remove_dir_all(&directory).ok();
    }

    #[test]
    fn edit_audio_writes_trimmed_normalized_wav() {
        let directory =
            std::env::temp_dir().join(format!("sound_rs_mcp_edit_{}", std::process::id()));
        std::fs::create_dir_all(&directory).unwrap();
        let input = format!("{}/tests/fixtures/tone.wav", env!("CARGO_MANIFEST_DIR"));
        let output = directory.join("edited.wav");
        let request = json!({
            "jsonrpc": "2.0", "id": 6, "method": "tools/call",
            "params": {
                "name": "edit_audio",
                "arguments": {
                    "input": input,
                    "output": output,
                    "subtype": "float32",
                    "start_seconds": 0.05,
                    "end_seconds": 0.15,
                    "gain_db": -3.0,
                    "fade_in_seconds": 0.01,
                    "fade_out_seconds": 0.01,
                    "normalize_peak": 0.5
                }
            }
        });
        let response = handle_line(&request.to_string()).unwrap();
        assert_eq!(response["result"]["isError"], false);
        let summary: Value =
            serde_json::from_str(response["result"]["content"][0]["text"].as_str().unwrap())
                .unwrap();
        assert_eq!(summary["frames"], 4410);
        assert_eq!(summary["subtype"], "float32");
        assert!((summary["duration_seconds"].as_f64().unwrap() - 0.1).abs() < 1e-9);
        assert!((summary["peak"].as_f64().unwrap() - 0.5).abs() < 1e-6);
        let audio = crate::audio::decode(output.to_str().unwrap()).unwrap();
        assert_eq!((audio.channels, audio.sample_rate), (2, 44_100));
        assert_eq!(audio.samples.len(), 4410 * 2);
        std::fs::remove_dir_all(&directory).ok();
    }

    #[test]
    fn audio_levels_reads_the_fixture() {
        let path = fixture("tone.wav");
        let request = json!({
            "jsonrpc": "2.0", "id": 7, "method": "tools/call",
            "params": {"name": "audio_levels", "arguments": {"path": path}}
        });
        let response = handle_line(&request.to_string()).unwrap();
        assert_eq!(response["result"]["isError"], false);
        let levels: Value =
            serde_json::from_str(response["result"]["content"][0]["text"].as_str().unwrap())
                .unwrap();
        let audio = crate::audio::decode(&path).unwrap();
        let peak = crate::edit::peak(&audio.samples).unwrap();
        let rms = crate::edit::rms(&audio.samples).unwrap();
        let frames = (audio.samples.len() / audio.channels as usize) as u64;
        assert_eq!(levels["file"], path);
        assert_eq!(levels["sample_rate"], 44_100);
        assert_eq!(levels["channels"], 2);
        assert_eq!(levels["frames"], frames);
        assert!((levels["duration_seconds"].as_f64().unwrap() - 0.25).abs() < 1e-9);
        assert!((levels["peak"].as_f64().unwrap() - peak).abs() < 1e-12);
        assert!((levels["rms"].as_f64().unwrap() - rms).abs() < 1e-12);
        assert!((levels["peak_db"].as_f64().unwrap() - 20.0 * peak.log10()).abs() < 1e-9);
        assert!((levels["rms_db"].as_f64().unwrap() - 20.0 * rms.log10()).abs() < 1e-9);
        let expected_lufs =
            crate::dsp::lufs(&audio.samples, audio.channels as usize, audio.sample_rate).unwrap();
        assert!(expected_lufs.is_finite());
        assert!((levels["lufs"].as_f64().unwrap() - expected_lufs).abs() < 1e-12);
    }

    #[test]
    fn convert_applies_sample_rate_and_mono() {
        let directory = temp_dir("convert_options");
        let output = directory.join("out.wav");
        let request = json!({
            "jsonrpc": "2.0", "id": 8, "method": "tools/call",
            "params": {
                "name": "convert",
                "arguments": {
                    "input": fixture("tone.wav"),
                    "output": output,
                    "sample_rate": 22_050,
                    "mono": true,
                    "subtype": "pcm16"
                }
            }
        });
        let response = handle_line(&request.to_string()).unwrap();
        assert_eq!(response["result"]["isError"], false);
        let summary: Value =
            serde_json::from_str(response["result"]["content"][0]["text"].as_str().unwrap())
                .unwrap();
        assert_eq!(summary["sample_rate"], 22_050);
        assert_eq!(summary["channels"], 1);
        assert_eq!(summary["subtype"], "pcm16");
        let frames = summary["frames"].as_u64().unwrap();
        assert!((frames as i64 - 5513).abs() <= 2, "{frames}");
        assert_eq!(summary["bytes"], std::fs::metadata(&output).unwrap().len());
        let audio = crate::audio::decode(output.to_str().unwrap()).unwrap();
        assert_eq!((audio.sample_rate, audio.channels), (22_050, 1));
        assert_eq!(audio.samples.len() as u64, frames);
        std::fs::remove_dir_all(&directory).ok();
    }

    #[test]
    fn rejects_non_string_subtype_and_unknown_arguments() {
        let directory = temp_dir("hygiene");
        let input = fixture("tone.wav");
        let output = directory.join("out.wav");
        let bad_arguments = [
            (
                "convert",
                json!({"input": input, "output": output, "subtype": 123}),
            ),
            (
                "edit_audio",
                json!({"input": input, "output": output, "subtype": 123}),
            ),
            (
                "convert",
                json!({"input": input, "output": output, "bogus": 1}),
            ),
            (
                "edit_audio",
                json!({"input": input, "output": output, "bogus": 1}),
            ),
            ("audio_info", json!({"path": input, "bogus": true})),
            ("audio_levels", json!({"path": input, "bogus": true})),
            (
                "convert",
                json!({"input": input, "output": output, "sample_rate": 0}),
            ),
            (
                "convert",
                json!({"input": input, "output": output, "sample_rate": "high"}),
            ),
            (
                "convert",
                json!({"input": input, "output": output, "mono": "yes"}),
            ),
        ];
        for (name, arguments) in bad_arguments {
            let request = json!({
                "jsonrpc": "2.0", "id": 9, "method": "tools/call",
                "params": {"name": name, "arguments": arguments}
            });
            let response = handle_line(&request.to_string()).unwrap();
            assert_eq!(response["result"]["isError"], true, "{name}: {arguments}");
            let text = response["result"]["content"][0]["text"].as_str().unwrap();
            assert!(!text.is_empty(), "{name}: {arguments}");
            if arguments.get("subtype").is_some() {
                assert!(text.contains("subtype"), "{name}: {text}");
            }
            if let Some(key) = ["bogus", "sample_rate", "mono"]
                .into_iter()
                .find(|key| arguments.get(*key).is_some())
            {
                assert!(text.contains(key), "{name}: {text}");
            }
        }

        let non_object = json!({
            "jsonrpc": "2.0", "id": 10, "method": "tools/call",
            "params": {"name": "convert", "arguments": ["input", "output"]}
        });
        let response = handle_line(&non_object.to_string()).unwrap();
        assert_eq!(response["result"]["isError"], true);
        let text = response["result"]["content"][0]["text"].as_str().unwrap();
        assert!(text.contains("object"), "{text}");
        std::fs::remove_dir_all(&directory).ok();
    }

    #[test]
    fn rejects_bad_destination_extension_before_decoding() {
        let directory = temp_dir("bad_extension");
        let output = directory.join("out.mp3");
        for name in ["convert", "edit_audio"] {
            let request = json!({
                "jsonrpc": "2.0", "id": 11, "method": "tools/call",
                "params": {
                    "name": name,
                    "arguments": {
                        "input": directory.join("missing.flac"),
                        "output": output
                    }
                }
            });
            let response = handle_line(&request.to_string()).unwrap();
            assert_eq!(response["result"]["isError"], true, "{name}");
            let text = response["result"]["content"][0]["text"].as_str().unwrap();
            assert!(text.contains("Unsupported output format"), "{name}: {text}");
            assert!(!text.contains("Cannot open"), "{name}: {text}");
        }
        assert!(!output.exists());
        std::fs::remove_dir_all(&directory).ok();
    }

    #[test]
    fn convert_and_edit_write_flac_and_aiff_and_normalize_lufs() {
        let directory = temp_dir("formats");
        let flac = directory.join("converted.flac");
        let request = json!({
            "jsonrpc": "2.0", "id": 12, "method": "tools/call",
            "params": {"name": "convert", "arguments": {
                "input": fixture("tone.wav"), "output": flac, "subtype": "pcm24"
            }}
        });
        let response = handle_line(&request.to_string()).unwrap();
        assert_eq!(response["result"]["isError"], false);
        let summary: Value =
            serde_json::from_str(response["result"]["content"][0]["text"].as_str().unwrap())
                .unwrap();
        assert_eq!(summary["subtype"], "pcm24");
        assert_eq!(summary["bytes"], std::fs::metadata(&flac).unwrap().len());
        let audio = crate::audio::decode(flac.to_str().unwrap()).unwrap();
        assert_eq!((audio.sample_rate, audio.channels), (44_100, 2));
        assert_eq!(
            audio.samples.len() as u64,
            summary["frames"].as_u64().unwrap() * 2
        );

        let aiff = directory.join("converted.aiff");
        let request = json!({
            "jsonrpc": "2.0", "id": 13, "method": "tools/call",
            "params": {"name": "convert", "arguments": {
                "input": fixture("tone.wav"), "output": aiff, "subtype": "float32"
            }}
        });
        let response = handle_line(&request.to_string()).unwrap();
        assert_eq!(response["result"]["isError"], false);
        let decoded = crate::audio::decode(aiff.to_str().unwrap()).unwrap();
        assert_eq!((decoded.sample_rate, decoded.channels), (44_100, 2));
        assert_eq!(decoded.samples.len(), 11_025 * 2);

        let edited_flac = directory.join("edited.flac");
        let request = json!({
            "jsonrpc": "2.0", "id": 14, "method": "tools/call",
            "params": {"name": "edit_audio", "arguments": {
                "input": fixture("tone.wav"),
                "output": edited_flac,
                "subtype": "pcm24",
                "normalize_lufs": -20.0
            }}
        });
        let response = handle_line(&request.to_string()).unwrap();
        assert_eq!(response["result"]["isError"], false);
        let summary: Value =
            serde_json::from_str(response["result"]["content"][0]["text"].as_str().unwrap())
                .unwrap();
        assert_eq!(summary["frames"], 11_025);
        assert_eq!(summary["sample_rate"], 44_100);
        assert_eq!(summary["channels"], 2);
        assert_eq!(
            summary["bytes"],
            std::fs::metadata(&edited_flac).unwrap().len()
        );
        let decoded = crate::audio::decode(edited_flac.to_str().unwrap()).unwrap();
        let loudness = crate::dsp::lufs(&decoded.samples, 2, 44_100).unwrap();
        assert!((loudness + 20.0).abs() < 0.05, "{loudness}");
        assert!(
            (summary["peak"].as_f64().unwrap() - crate::edit::peak(&decoded.samples).unwrap())
                .abs()
                < 1e-4
        );
        assert!(
            (summary["rms"].as_f64().unwrap() - crate::edit::rms(&decoded.samples).unwrap()).abs()
                < 1e-4
        );

        let edited_aiff = directory.join("edited.aiff");
        let request = json!({
            "jsonrpc": "2.0", "id": 15, "method": "tools/call",
            "params": {"name": "edit_audio", "arguments": {
                "input": fixture("tone.wav"),
                "output": edited_aiff,
                "subtype": "float32",
                "start_seconds": 0.05,
                "end_seconds": 0.15,
                "gain_db": -3.0
            }}
        });
        let response = handle_line(&request.to_string()).unwrap();
        assert_eq!(response["result"]["isError"], false);
        let summary: Value =
            serde_json::from_str(response["result"]["content"][0]["text"].as_str().unwrap())
                .unwrap();
        assert_eq!(summary["frames"], 4_410);
        let decoded = crate::audio::decode(edited_aiff.to_str().unwrap()).unwrap();
        assert_eq!(decoded.samples.len(), 4_410 * 2);

        let bad_flac = directory.join("bad.flac");
        for (name, arguments) in [
            (
                "convert",
                json!({"input": directory.join("missing.wav"), "output": bad_flac, "subtype": "float32"}),
            ),
            (
                "edit_audio",
                json!({"input": directory.join("missing.wav"), "output": bad_flac, "subtype": "float32"}),
            ),
            (
                "mix_audio",
                json!({
                    "inputs": [directory.join("missing1.wav"), directory.join("missing2.wav")],
                    "output": bad_flac,
                    "subtype": "float32"
                }),
            ),
        ] {
            let request = json!({
                "jsonrpc": "2.0", "id": 16, "method": "tools/call",
                "params": {"name": name, "arguments": arguments}
            });
            let response = handle_line(&request.to_string()).unwrap();
            assert_eq!(response["result"]["isError"], true, "{name}");
            let text = response["result"]["content"][0]["text"].as_str().unwrap();
            assert!(text.contains("FLAC"), "{name}: {text}");
            assert!(!text.contains("Cannot open"), "{name}: {text}");
        }
        assert!(!bad_flac.exists());
        std::fs::remove_dir_all(&directory).ok();
    }

    #[test]
    fn mix_audio_resamples_mixes_and_validates_arguments() {
        let directory = temp_dir("mix_audio");
        let mono = directory.join("mono.wav");
        let mono_samples: Vec<f32> = (0..5_513)
            .map(|index| (index as f32 * 0.05).sin() * 0.25)
            .collect();
        crate::writer::write(
            mono.to_str().unwrap(),
            &mono_samples,
            1,
            22_050,
            crate::writer::Subtype::Pcm16,
        )
        .unwrap();
        let output = directory.join("mix.flac");
        let request = json!({
            "jsonrpc": "2.0", "id": 17, "method": "tools/call",
            "params": {"name": "mix_audio", "arguments": {
                "inputs": [fixture("tone.wav"), mono],
                "output": output,
                "gains_db": [-6.0, 0.0],
                "normalize": true,
                "subtype": "pcm24"
            }}
        });
        let response = handle_line(&request.to_string()).unwrap();
        assert_eq!(response["result"]["isError"], false);
        let summary: Value =
            serde_json::from_str(response["result"]["content"][0]["text"].as_str().unwrap())
                .unwrap();
        assert_eq!(
            summary["output"].as_str().unwrap(),
            output.to_str().unwrap()
        );
        assert_eq!(summary["inputs"].as_array().unwrap().len(), 2);
        assert_eq!(summary["subtype"], "pcm24");
        assert_eq!(summary["sample_rate"], 44_100);
        assert_eq!(summary["channels"], 2);
        assert_eq!(summary["frames"], 11_026);
        assert!(
            (summary["duration_seconds"].as_f64().unwrap() - 11_026.0 / 44_100.0).abs() < 1e-12
        );
        assert_eq!(summary["bytes"], std::fs::metadata(&output).unwrap().len());
        assert!((summary["peak"].as_f64().unwrap() - 1.0).abs() < 1e-3);
        assert!(summary["rms"].as_f64().unwrap() > 0.0);
        let decoded = crate::audio::decode(output.to_str().unwrap()).unwrap();
        assert_eq!((decoded.sample_rate, decoded.channels), (44_100, 2));
        assert_eq!(decoded.samples.len(), 11_026 * 2);

        let aiff = directory.join("mix.aiff");
        let request = json!({
            "jsonrpc": "2.0", "id": 18, "method": "tools/call",
            "params": {"name": "mix_audio", "arguments": {
                "inputs": [fixture("tone.wav"), mono],
                "output": aiff
            }}
        });
        let response = handle_line(&request.to_string()).unwrap();
        assert_eq!(response["result"]["isError"], false);
        let summary: Value =
            serde_json::from_str(response["result"]["content"][0]["text"].as_str().unwrap())
                .unwrap();
        assert_eq!(summary["subtype"], "pcm16");
        assert_eq!(summary["frames"], 11_026);
        let decoded = crate::audio::decode(aiff.to_str().unwrap()).unwrap();
        assert_eq!(decoded.samples.len(), 11_026 * 2);

        let existing = directory.join("keep.wav");
        std::fs::write(&existing, b"keep").unwrap();
        let bad_cases = [
            (
                "inputs",
                json!({"inputs": [fixture("tone.wav")], "output": existing}),
            ),
            ("inputs", json!({"inputs": "nope", "output": existing})),
            (
                "inputs",
                json!({"inputs": [fixture("tone.wav"), 7], "output": existing}),
            ),
            (
                "output",
                json!({"inputs": [fixture("tone.wav"), fixture("tone.wav")]}),
            ),
            (
                "gains_db",
                json!({
                    "inputs": [fixture("tone.wav"), fixture("tone.wav")],
                    "output": existing,
                    "gains_db": [0.0]
                }),
            ),
            (
                "gains_db",
                json!({
                    "inputs": [fixture("tone.wav"), fixture("tone.wav")],
                    "output": existing,
                    "gains_db": [0.0, "loud"]
                }),
            ),
            (
                "gains_db",
                json!({
                    "inputs": [fixture("tone.wav"), fixture("tone.wav")],
                    "output": existing,
                    "gains_db": 3
                }),
            ),
            (
                "normalize",
                json!({
                    "inputs": [fixture("tone.wav"), fixture("tone.wav")],
                    "output": existing,
                    "normalize": "yes"
                }),
            ),
            (
                "subtype",
                json!({
                    "inputs": [fixture("tone.wav"), fixture("tone.wav")],
                    "output": existing,
                    "subtype": 3
                }),
            ),
            (
                "bogus",
                json!({
                    "inputs": [fixture("tone.wav"), fixture("tone.wav")],
                    "output": existing,
                    "bogus": 1
                }),
            ),
        ];
        for (key, arguments) in bad_cases {
            let request = json!({
                "jsonrpc": "2.0", "id": 19, "method": "tools/call",
                "params": {"name": "mix_audio", "arguments": arguments}
            });
            let response = handle_line(&request.to_string()).unwrap();
            assert_eq!(response["result"]["isError"], true, "{key}: {arguments}");
            let text = response["result"]["content"][0]["text"].as_str().unwrap();
            assert!(text.contains(key), "{key}: {text}");
        }
        assert_eq!(std::fs::read(&existing).unwrap(), b"keep");
        std::fs::remove_dir_all(&directory).ok();
    }

    #[test]
    fn edit_audio_validates_normalize_lufs_before_decoding() {
        let directory = temp_dir("edit_lufs");
        let output = directory.join("out.wav");
        for value in [json!(3.0), json!(-101.0), json!("loud")] {
            let request = json!({
                "jsonrpc": "2.0", "id": 20, "method": "tools/call",
                "params": {"name": "edit_audio", "arguments": {
                    "input": directory.join("missing.wav"),
                    "output": output,
                    "normalize_lufs": value
                }}
            });
            let response = handle_line(&request.to_string()).unwrap();
            assert_eq!(response["result"]["isError"], true, "{value}");
            let text = response["result"]["content"][0]["text"].as_str().unwrap();
            assert!(text.contains("normalize_lufs"), "{value}: {text}");
            assert!(!text.contains("Cannot open"), "{value}: {text}");
        }
        assert!(!output.exists());
        std::fs::remove_dir_all(&directory).ok();
    }

    #[test]
    fn audio_levels_reports_null_lufs_for_empty_silent_and_low_rate() {
        let directory = temp_dir("levels_null");
        let empty = directory.join("empty.wav");
        crate::writer::write(
            empty.to_str().unwrap(),
            &[],
            2,
            44_100,
            crate::writer::Subtype::Pcm16,
        )
        .unwrap();
        let silent = directory.join("silent.wav");
        crate::writer::write(
            silent.to_str().unwrap(),
            &[0.0; 100],
            1,
            8_000,
            crate::writer::Subtype::Pcm16,
        )
        .unwrap();
        let low = directory.join("low.wav");
        let samples: Vec<f32> = (0..1_000)
            .map(|index| (index as f32 * 0.2).sin() * 0.5)
            .collect();
        crate::writer::write(
            low.to_str().unwrap(),
            &samples,
            1,
            4_000,
            crate::writer::Subtype::Pcm16,
        )
        .unwrap();
        for (index, path) in [&empty, &silent, &low].into_iter().enumerate() {
            let request = json!({
                "jsonrpc": "2.0", "id": 21 + index, "method": "tools/call",
                "params": {"name": "audio_levels", "arguments": {"path": path}}
            });
            let response = handle_line(&request.to_string()).unwrap();
            assert_eq!(response["result"]["isError"], false);
            let levels: Value =
                serde_json::from_str(response["result"]["content"][0]["text"].as_str().unwrap())
                    .unwrap();
            assert!(levels["lufs"].is_null(), "{levels}");
        }
        std::fs::remove_dir_all(&directory).ok();
    }

    #[test]
    fn unknown_tool_is_a_tool_error() {
        let response = handle_line(
            r#"{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"nope","arguments":{}}}"#,
        )
        .unwrap();
        assert_eq!(response["result"]["isError"], true);
    }

    #[test]
    fn notifications_have_no_response() {
        assert!(handle_line(r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#).is_none());
    }
}
