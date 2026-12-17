//! The `soundrs` console command.
//!
//! Deliberately tiny: a hand-written argument parser with no dependency. The
//! point is that someone who just ran `pip install sound_rs` can type
//! `soundrs --help` and find the documentation without reading the source.

use pyo3::prelude::*;

use crate::audio;
use crate::edit;
use crate::player::Player;
use crate::writer;

pub(crate) const DOCS: &str = "https://neksand.github.io/sound_rs/";
const SOURCE: &str = "https://github.com/Neksand/sound_rs";
const VERSION: &str = env!("CARGO_PKG_VERSION");

const HELP: &str = "\
sound_rs — audio for Python

Usage
  soundrs <command> [options]
  soundrs play <file> [--device <name>] [--volume <0-4>]
  soundrs info <file> [--json]
  soundrs convert <input> <output.wav> [--subtype pcm16|pcm24|float32]
  soundrs edit <input> <output.wav> [edit options]
  soundrs devices
  soundrs docs
  soundrs mcp
  soundrs --version
  soundrs --help

Commands
  play     Play a file and wait until it ends.
           --device <name>   output device, see `soundrs devices`
           --volume <number> 0 to 4, default 1
  info     Sample rate, channels and duration.
           Reads the header when complete; decodes only when duration/format info is missing.
           --json            one line of JSON instead of the human output
  convert  Decode any supported file and write it as WAV.
           --subtype pcm16|pcm24|float32   sample format, default pcm16
  edit     Trim, gain, fade and normalize, then write WAV.
           --start <s> --end <s>            trim window in seconds (end defaults to file end)
           --gain <db>                      amplitude gain in dB (10 ** (db / 20))
           --fade-in <s> --fade-out <s>     linear fades in seconds
           --normalize <peak>               scale absolute peak to this linear amplitude
           --subtype pcm16|pcm24|float32    sample format, default pcm16
           --json                           print one JSON summary line
           Order: trim, gain, fade, normalize.
  devices  Output devices, one per line.
  docs     Print the documentation link.
  mcp      Run the Model Context Protocol stdio server (audio_info, convert, edit_audio).

Links
  Documentation  {docs}
  Source         {source}
";

#[derive(Debug, PartialEq)]
pub(crate) enum Command {
    Help,
    Version,
    Docs,
    Devices,
    Mcp,
    Info {
        path: String,
        json: bool,
    },
    Convert {
        input: String,
        output: String,
        subtype: writer::Subtype,
    },
    Edit {
        input: String,
        output: String,
        subtype: writer::Subtype,
        options: edit::FileEditOptions,
        json: bool,
    },
    Play {
        path: String,
        device: Option<String>,
        volume: f32,
    },
    Fail(String),
}

pub(crate) fn parse(args: &[String]) -> Command {
    let Some(first) = args.first().map(String::as_str) else {
        return Command::Help;
    };

    match first {
        "-h" | "--help" | "help" => Command::Help,
        "-V" | "--version" | "version" => Command::Version,
        "docs" => Command::Docs,
        "devices" => Command::Devices,
        "mcp" => Command::Mcp,
        "info" => {
            let Some(path) = args.get(1).filter(|p| !p.starts_with("--")) else {
                return Command::Fail("info needs a file path".to_string());
            };
            let mut json = false;
            for arg in &args[2..] {
                match arg.as_str() {
                    "--json" => json = true,
                    other => return Command::Fail(format!("unknown option '{other}'")),
                }
            }
            Command::Info {
                path: path.clone(),
                json,
            }
        }
        "convert" => {
            let Some(input) = args.get(1).filter(|p| !p.starts_with("--")) else {
                return Command::Fail("convert needs an input and an output path".to_string());
            };
            let Some(output) = args.get(2).filter(|p| !p.starts_with("--")) else {
                return Command::Fail("convert needs an input and an output path".to_string());
            };
            let mut subtype = writer::Subtype::Pcm16;
            let mut index = 3;
            while index < args.len() {
                match args[index].as_str() {
                    "--subtype" => match args.get(index + 1) {
                        Some(name) => match writer::Subtype::parse(Some(name)) {
                            Ok(parsed) => {
                                subtype = parsed;
                                index += 2;
                            }
                            Err(message) => return Command::Fail(message),
                        },
                        None => return Command::Fail("--subtype needs a value".to_string()),
                    },
                    other => return Command::Fail(format!("unknown option '{other}'")),
                }
            }
            Command::Convert {
                input: input.clone(),
                output: output.clone(),
                subtype,
            }
        }
        "edit" => match parse_edit(args) {
            Ok(command) => command,
            Err(message) => Command::Fail(message),
        },
        "play" => {
            let Some(path) = args.get(1).filter(|p| !p.starts_with("--")) else {
                return Command::Fail("play needs a file path".to_string());
            };
            let mut device = None;
            let mut volume = 1.0f32;
            let mut index = 2;
            while index < args.len() {
                match args[index].as_str() {
                    "--device" => match args.get(index + 1) {
                        Some(name) => {
                            device = Some(name.clone());
                            index += 2;
                        }
                        None => return Command::Fail("--device needs a name".to_string()),
                    },
                    "--volume" => match args.get(index + 1).map(|v| v.parse::<f32>()) {
                        Some(Ok(value)) if value.is_finite() => {
                            volume = value.clamp(0.0, 4.0);
                            index += 2;
                        }
                        _ => return Command::Fail("--volume needs a finite number".to_string()),
                    },
                    other => return Command::Fail(format!("unknown option '{other}'")),
                }
            }
            Command::Play {
                path: path.clone(),
                device,
                volume,
            }
        }
        other => Command::Fail(format!("unknown command '{other}'")),
    }
}

fn option_value<'a>(args: &'a [String], index: usize, name: &str) -> Result<&'a str, String> {
    args.get(index + 1)
        .map(String::as_str)
        .ok_or_else(|| format!("{name} needs a value"))
}

fn parse_nonneg(raw: &str, option: &str) -> Result<f64, String> {
    match raw.parse::<f64>() {
        Ok(value) if value.is_finite() && value >= 0.0 => Ok(value),
        _ => Err(format!("{option} needs a finite non-negative number")),
    }
}

fn parse_finite(raw: &str, option: &str) -> Result<f64, String> {
    match raw.parse::<f64>() {
        Ok(value) if value.is_finite() => Ok(value),
        _ => Err(format!("{option} needs a finite number")),
    }
}

fn parse_positive(raw: &str, option: &str) -> Result<f64, String> {
    match raw.parse::<f64>() {
        Ok(value) if value.is_finite() && value > 0.0 => Ok(value),
        _ => Err(format!("{option} needs a finite positive number")),
    }
}

fn parse_edit(args: &[String]) -> Result<Command, String> {
    let missing = || "edit needs an input and an output path".to_string();
    let input = args
        .get(1)
        .filter(|path| !path.starts_with("--"))
        .ok_or_else(missing)?
        .clone();
    let output = args
        .get(2)
        .filter(|path| !path.starts_with("--"))
        .ok_or_else(missing)?
        .clone();
    let mut subtype = writer::Subtype::Pcm16;
    let mut options = edit::FileEditOptions::default();
    let mut json = false;
    let mut index = 3;
    while index < args.len() {
        match args[index].as_str() {
            "--subtype" => {
                subtype = writer::Subtype::parse(Some(option_value(args, index, "--subtype")?))?;
                index += 2;
            }
            "--start" => {
                options.start_seconds =
                    parse_nonneg(option_value(args, index, "--start")?, "--start")?;
                index += 2;
            }
            "--end" => {
                options.end_seconds =
                    Some(parse_nonneg(option_value(args, index, "--end")?, "--end")?);
                index += 2;
            }
            "--gain" => {
                options.gain_db = Some(parse_finite(
                    option_value(args, index, "--gain")?,
                    "--gain",
                )?);
                index += 2;
            }
            "--fade-in" => {
                options.fade_in_seconds =
                    parse_nonneg(option_value(args, index, "--fade-in")?, "--fade-in")?;
                index += 2;
            }
            "--fade-out" => {
                options.fade_out_seconds =
                    parse_nonneg(option_value(args, index, "--fade-out")?, "--fade-out")?;
                index += 2;
            }
            "--normalize" => {
                options.normalize_peak = Some(parse_positive(
                    option_value(args, index, "--normalize")?,
                    "--normalize",
                )?);
                index += 2;
            }
            "--json" => {
                json = true;
                index += 1;
            }
            other => return Err(format!("unknown option '{other}'")),
        }
    }
    if options
        .end_seconds
        .is_some_and(|end| end < options.start_seconds)
    {
        return Err("--end must be greater than or equal to --start".to_string());
    }
    Ok(Command::Edit {
        input,
        output,
        subtype,
        options,
        json,
    })
}

/// Entry point for the `soundrs` console script. The wrapper calls this with no
/// arguments, so the command line has to be read from `sys.argv`: under a
/// shebang the process arguments still carry the interpreter and script paths.
#[pyfunction]
pub(crate) fn cli(py: Python<'_>) -> PyResult<i32> {
    let argv: Vec<String> = py.import("sys")?.getattr("argv")?.extract()?;
    let args: Vec<String> = argv.into_iter().skip(1).collect();
    Ok(run(py, parse(&args)))
}

fn run(py: Python<'_>, command: Command) -> i32 {
    match command {
        Command::Help => {
            println!(
                "{}",
                HELP.replace("{docs}", DOCS).replace("{source}", SOURCE)
            );
            0
        }
        Command::Version => {
            println!("soundrs {VERSION}");
            0
        }
        Command::Docs => {
            println!("{DOCS}");
            0
        }
        Command::Mcp => crate::mcp::run(),
        Command::Devices => match crate::devices() {
            Ok(list) if list.is_empty() => {
                eprintln!("No output devices found.");
                1
            }
            Ok(list) => {
                for (index, name, is_default) in list {
                    println!("{index}\t{}{name}", if is_default { "* " } else { "  " });
                }
                0
            }
            Err(message) => fail(message),
        },
        Command::Info { path, json } => {
            if json {
                match py.detach(|| audio::details(&path)) {
                    Ok(details) => {
                        println!(
                            "{}",
                            serde_json::json!({
                                "file": path,
                                "sample_rate": details.sample_rate,
                                "channels": details.channels,
                                "duration_seconds": details.duration_seconds,
                                "frames": details.frames,
                                "codec": details.codec,
                                "bit_depth": details.bit_depth
                            })
                        );
                        0
                    }
                    Err(message) => fail(message),
                }
            } else {
                match py.detach(|| audio::info_or_decode(&path)) {
                    Ok((rate, channels, seconds)) => {
                        println!("file         {path}");
                        println!("sample rate  {rate} Hz");
                        println!("channels     {channels}");
                        println!("duration     {} ({seconds:.3} s)", clock(seconds));
                        0
                    }
                    Err(message) => fail(message),
                }
            }
        }
        Command::Convert {
            input,
            output,
            subtype,
        } => match py.detach(|| audio::decode(&input)) {
            Ok(samples) => {
                let write = py.detach(|| {
                    writer::write(
                        &output,
                        &samples.samples,
                        samples.channels,
                        samples.sample_rate,
                        subtype,
                    )
                });
                match write {
                    Ok(()) => 0,
                    Err(err) => fail(err.to_string()),
                }
            }
            Err(message) => fail(message),
        },
        Command::Edit {
            input,
            output,
            subtype,
            options,
            json,
        } => {
            let mut audio = match py.detach(|| audio::decode(&input)) {
                Ok(audio) => audio,
                Err(message) => return fail(message),
            };
            let summary = match py.detach(|| {
                edit::apply_options(
                    &mut audio.samples,
                    audio.channels,
                    audio.sample_rate,
                    &options,
                )
            }) {
                Ok(summary) => summary,
                Err(message) => return fail(message),
            };
            if let Err(err) = py.detach(|| {
                writer::write(
                    &output,
                    &audio.samples,
                    audio.channels,
                    audio.sample_rate,
                    subtype,
                )
            }) {
                return fail(err.to_string());
            }
            let bytes = std::fs::metadata(&output)
                .map(|meta| meta.len())
                .unwrap_or(0);
            if json {
                println!(
                    "{}",
                    serde_json::json!({
                        "input": input,
                        "output": output,
                        "subtype": subtype.name(),
                        "sample_rate": audio.sample_rate,
                        "channels": audio.channels,
                        "frames": summary.frames,
                        "duration_seconds": summary.duration_seconds,
                        "peak": summary.peak,
                        "rms": summary.rms,
                        "bytes": bytes
                    })
                );
            } else {
                println!(
                    "wrote {output}: {} frames ({:.3} s), {} Hz, {} ch, peak {:.4}, rms {:.4} ({bytes} bytes)",
                    summary.frames,
                    summary.duration_seconds,
                    audio.sample_rate,
                    audio.channels,
                    summary.peak,
                    summary.rms
                );
            }
            0
        }
        Command::Play {
            path,
            device,
            volume,
        } => {
            let mut player = match Player::new(device) {
                Ok(player) => player,
                Err(err) => return fail(err.to_string()),
            };
            if let Err(err) = player.set_volume(volume) {
                return fail(err.to_string());
            }
            if let Err(err) = player.play_file(py, path.into()) {
                return fail(err.to_string());
            }
            match player.wait(py) {
                Ok(()) => 0,
                Err(err) => fail(err.to_string()),
            }
        }
        Command::Fail(message) => {
            eprintln!("soundrs: {message}");
            eprintln!("Try `soundrs --help`.");
            2
        }
    }
}

fn fail(message: String) -> i32 {
    eprintln!("soundrs: {message}");
    1
}

/// 213.4 seconds -> "3:33.4".
fn clock(seconds: f32) -> String {
    // Round to tenths first so 59.96 becomes "1:00.0", not "0:60.0".
    let tenths = (seconds.max(0.0) * 10.0).round() as u64;
    let minutes = tenths / 600;
    let rest = (tenths % 600) as f32 / 10.0;
    format!("{minutes}:{rest:04.1}")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn no_arguments_prints_help() {
        assert_eq!(parse(&args(&[])), Command::Help);
        assert_eq!(parse(&args(&["--help"])), Command::Help);
        assert_eq!(parse(&args(&["-h"])), Command::Help);
    }

    #[test]
    fn version_flags() {
        assert_eq!(parse(&args(&["--version"])), Command::Version);
        assert_eq!(parse(&args(&["-V"])), Command::Version);
    }

    #[test]
    fn mcp_command_parses() {
        assert_eq!(parse(&args(&["mcp"])), Command::Mcp);
    }

    #[test]
    fn play_parses_device_and_volume() {
        assert_eq!(
            parse(&args(&[
                "play", "a.flac", "--device", "Speakers", "--volume", "0.5"
            ])),
            Command::Play {
                path: "a.flac".to_string(),
                device: Some("Speakers".to_string()),
                volume: 0.5
            }
        );
        assert_eq!(
            parse(&args(&["play", "a.flac"])),
            Command::Play {
                path: "a.flac".to_string(),
                device: None,
                volume: 1.0
            }
        );
    }

    #[test]
    fn play_clamps_volume() {
        match parse(&args(&["play", "a.flac", "--volume", "9"])) {
            Command::Play { volume, .. } => assert_eq!(volume, 4.0),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn bad_input_fails_with_a_message() {
        for bad in [
            args(&["play"]),
            args(&["play", "a.flac", "--volume"]),
            args(&["play", "a.flac", "--volume", "NaN"]),
            args(&["play", "a.flac", "--volume", "inf"]),
            args(&["play", "a.flac", "--volume", "-inf"]),
            args(&["play", "a.flac", "--nope"]),
            args(&["sing"]),
            args(&["info"]),
        ] {
            match parse(&bad) {
                Command::Fail(message) => assert!(!message.is_empty()),
                other => panic!("{bad:?} parsed as {other:?}"),
            }
        }
    }

    #[test]
    fn info_parses_optional_json() {
        assert_eq!(
            parse(&args(&["info", "a.flac"])),
            Command::Info {
                path: "a.flac".to_string(),
                json: false
            }
        );
        assert_eq!(
            parse(&args(&["info", "a.flac", "--json"])),
            Command::Info {
                path: "a.flac".to_string(),
                json: true
            }
        );
    }

    #[test]
    fn convert_parses_subtype() {
        assert_eq!(
            parse(&args(&["convert", "a.flac", "b.wav"])),
            Command::Convert {
                input: "a.flac".to_string(),
                output: "b.wav".to_string(),
                subtype: writer::Subtype::Pcm16
            }
        );
        assert_eq!(
            parse(&args(&[
                "convert",
                "a.flac",
                "b.wav",
                "--subtype",
                "float32"
            ])),
            Command::Convert {
                input: "a.flac".to_string(),
                output: "b.wav".to_string(),
                subtype: writer::Subtype::Float32
            }
        );
    }

    #[test]
    fn info_and_convert_reject_bad_arguments() {
        for bad in [
            args(&["info"]),
            args(&["info", "a.flac", "--json", "--nope"]),
            args(&["convert"]),
            args(&["convert", "a.flac"]),
            args(&["convert", "a.flac", "b.wav", "--subtype"]),
            args(&["convert", "a.flac", "b.wav", "--subtype", "mp3"]),
            args(&["convert", "a.flac", "b.wav", "--nope"]),
        ] {
            match parse(&bad) {
                Command::Fail(message) => assert!(!message.is_empty()),
                other => panic!("{bad:?} parsed as {other:?}"),
            }
        }
    }

    #[test]
    fn edit_parses_defaults_and_full_options() {
        assert_eq!(
            parse(&args(&["edit", "a.wav", "b.wav"])),
            Command::Edit {
                input: "a.wav".to_string(),
                output: "b.wav".to_string(),
                subtype: writer::Subtype::Pcm16,
                options: crate::edit::FileEditOptions::default(),
                json: false,
            }
        );
        assert_eq!(
            parse(&args(&[
                "edit",
                "a.mp3",
                "b.wav",
                "--subtype",
                "float32",
                "--start",
                "0.5",
                "--end",
                "2",
                "--gain",
                "-3",
                "--fade-in",
                "0.1",
                "--fade-out",
                "0.2",
                "--normalize",
                "0.9",
                "--json",
            ])),
            Command::Edit {
                input: "a.mp3".to_string(),
                output: "b.wav".to_string(),
                subtype: writer::Subtype::Float32,
                options: crate::edit::FileEditOptions {
                    start_seconds: 0.5,
                    end_seconds: Some(2.0),
                    gain_db: Some(-3.0),
                    fade_in_seconds: 0.1,
                    fade_out_seconds: 0.2,
                    normalize_peak: Some(0.9),
                },
                json: true,
            }
        );
    }

    #[test]
    fn edit_rejects_bad_arguments() {
        let bad_cases: &[&[&str]] = &[
            &["edit"],
            &["edit", "a.wav"],
            &["edit", "a.wav", "b.wav", "--start", "-1"],
            &["edit", "a.wav", "b.wav", "--start", "0.2", "--end", "0.1"],
            &["edit", "a.wav", "b.wav", "--gain", "NaN"],
            &["edit", "a.wav", "b.wav", "--gain", "inf"],
            &["edit", "a.wav", "b.wav", "--normalize", "0"],
            &["edit", "a.wav", "b.wav", "--fade-in", "-0.1"],
            &["edit", "a.wav", "b.wav", "--start"],
            &["edit", "a.wav", "b.wav", "--subtype", "mp3"],
            &["edit", "a.wav", "b.wav", "--nope"],
        ];
        for bad in bad_cases {
            match parse(&args(bad)) {
                Command::Fail(message) => assert!(!message.is_empty(), "{bad:?}"),
                other => panic!("{bad:?} parsed as {other:?}"),
            }
        }
    }

    #[test]
    fn clock_formats_minutes() {
        assert_eq!(clock(0.0), "0:00.0");
        assert_eq!(clock(213.4), "3:33.4");
        assert_eq!(clock(59.96), "1:00.0");
        assert_eq!(clock(-5.0), "0:00.0");
    }

    #[test]
    fn help_mentions_the_docs_url() {
        assert!(HELP.contains("{docs}"));
    }
}
