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
                    "instructions": "Use audio_info for metadata (rate, channels, duration, frames, codec, bit depth), audio_levels for streaming peak and RMS levels, convert to write WAV files (optionally resampled or mono), and edit_audio to trim, gain, fade, and normalize into WAV. Paths are local; no audio device is opened."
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
            "description": "Measure peak, RMS and decibel levels across an audio file in a single streaming pass with bounded memory.",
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
            "description": "Decode any supported audio file and write a WAV file, optionally resampling and/or downmixing to mono.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "input": {"type": "string", "description": "Local input path"},
                    "output": {"type": "string", "description": "Destination .wav path"},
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
            "description": "Decode an audio file, apply edit operations in the fixed order trim -> gain (dB) -> linear fade -> normalize, and write a WAV file. Times are seconds; returns a JSON summary with frames, duration_seconds, peak and rms.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "input": {"type": "string", "description": "Local input path"},
                    "output": {"type": "string", "description": "Destination .wav path"},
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
                    "normalize_peak": {"type": "number", "exclusiveMinimum": 0, "description": "Linear target peak amplitude, e.g. 0.9"}
                },
                "required": ["input", "output"],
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
        ]),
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
                        "rms_db": levels.rms_db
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
            if let Err(message) = crate::cli::validate_wav_output(output) {
                return tool_error(id, &message);
            }
            let mut audio = match crate::audio::decode(input) {
                Ok(audio) => audio,
                Err(message) => return tool_error(id, &message),
            };
            let summary = match crate::edit::apply_options(
                &mut audio.samples,
                audio.channels,
                audio.sample_rate,
                &options,
            ) {
                Ok(summary) => summary,
                Err(message) => return tool_error(id, &message),
            };
            match crate::writer::write(
                output,
                &audio.samples,
                audio.channels,
                audio.sample_rate,
                format,
            ) {
                Ok(()) => {
                    let bytes = std::fs::metadata(output)
                        .map(|meta| meta.len())
                        .unwrap_or(0);
                    tool_text(
                        id,
                        &json!({
                            "input": input,
                            "output": output,
                            "subtype": format.name(),
                            "sample_rate": audio.sample_rate,
                            "channels": audio.channels,
                            "frames": summary.frames,
                            "duration_seconds": summary.duration_seconds,
                            "peak": summary.peak,
                            "rms": summary.rms,
                            "bytes": bytes
                        })
                        .to_string(),
                    )
                }
                Err(error) => tool_error(id, &error.to_string()),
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
        for name in ["audio_info", "audio_levels", "convert", "edit_audio"] {
            assert!(instructions.contains(name), "{instructions}");
        }
    }

    #[test]
    fn tools_list_contains_info_levels_convert_and_edit() {
        let response = handle_line(r#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#).unwrap();
        let tools = response["result"]["tools"].as_array().unwrap();
        let names: Vec<_> = tools
            .iter()
            .map(|tool| tool["name"].as_str().unwrap())
            .collect();
        assert_eq!(
            names,
            ["audio_info", "audio_levels", "convert", "edit_audio"]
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
            assert!(text.contains("Only .wav"), "{name}: {text}");
            assert!(!text.contains("Cannot open"), "{name}: {text}");
        }
        assert!(!output.exists());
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
