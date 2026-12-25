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
  soundrs levels <file> [--json]
  soundrs convert <input> <output.wav> [--subtype pcm16|pcm24|float32] [--sample-rate <hz>] [--mono]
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
  levels   Measure peak, RMS and decibel levels in a streaming pass.
           --json            one line of JSON instead of the human output
  convert  Decode any supported file and write it as WAV.
           --subtype pcm16|pcm24|float32   sample format, default pcm16
           --sample-rate <hz>              resample to this rate
           --mono                          downmix to mono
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
  mcp      Run the Model Context Protocol stdio server (audio_info, audio_levels, convert, edit_audio).

Links
  Documentation  {docs}
  Source         {source}
";

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ConvertSummary {
    pub sample_rate: u32,
    pub channels: u16,
    pub frames: u64,
    pub bytes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Levels {
    pub sample_rate: u32,
    pub channels: u16,
    pub frames: u64,
    pub duration_seconds: f64,
    pub peak: f64,
    pub rms: f64,
    pub peak_db: Option<f64>,
    pub rms_db: Option<f64>,
}

pub(crate) fn validate_wav_output(path: &str) -> Result<(), String> {
    let extension = std::path::Path::new(path)
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if extension != "wav" {
        return Err(format!(
            "Only .wav can be written so far (got '.{extension}'); save as WAV or convert afterwards"
        ));
    }
    Ok(())
}

fn temp_wav_path(path: &str) -> String {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|elapsed| elapsed.as_nanos())
        .unwrap_or(0);
    format!(
        "{path}.{}.{}.{}.tmp",
        std::process::id(),
        nanos,
        NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    )
}

fn create_temp_wav_with(
    path: &str,
    mut candidate: impl FnMut() -> String,
) -> Result<(String, std::fs::File), String> {
    for _ in 0..64 {
        let temp = candidate();
        match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temp)
        {
            Ok(file) => return Ok((temp, file)),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(format!("Cannot create '{temp}': {error}")),
        }
    }
    Err(format!(
        "Cannot create a temporary file next to '{path}': too many filename collisions"
    ))
}

fn create_temp_wav(path: &str) -> Result<(String, std::fs::File), String> {
    create_temp_wav_with(path, || temp_wav_path(path))
}

fn replace_file(temp: &str, path: &str) -> Result<(), String> {
    match std::fs::rename(temp, path) {
        Ok(()) => Ok(()),
        // Windows rename cannot replace an existing destination; fall back to
        // remove-then-rename there. Unix errors never remove the destination.
        Err(first)
            if cfg!(windows)
                && matches!(
                    first.kind(),
                    std::io::ErrorKind::AlreadyExists | std::io::ErrorKind::PermissionDenied
                )
                && std::path::Path::new(temp).exists()
                && std::path::Path::new(path).exists() =>
        {
            std::fs::remove_file(path)
                .map_err(|e| format!("Cannot replace '{path}': {first}; remove failed: {e}"))?;
            std::fs::rename(temp, path)
                .map_err(|e| format!("Cannot rename '{temp}' to '{path}': {e}"))
        }
        Err(first) => Err(format!("Cannot rename '{temp}' to '{path}': {first}")),
    }
}

struct TempCleanup {
    path: String,
    keep: bool,
}

impl TempCleanup {
    fn new(path: String) -> Self {
        Self { path, keep: false }
    }

    fn keep(&mut self) {
        self.keep = true;
    }
}

impl Drop for TempCleanup {
    fn drop(&mut self) {
        if !self.keep {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

/// Decodes in streaming chunks while writing a temporary WAV next to the
/// destination, then renames it into place only after finalizing.
pub(crate) fn stream_convert(
    input: &str,
    output: &str,
    subtype: writer::Subtype,
    sample_rate: Option<u32>,
    mono: bool,
) -> Result<ConvertSummary, String> {
    validate_wav_output(output)?;
    if sample_rate == Some(0) {
        return Err("sample_rate must be positive".to_string());
    }

    let mut source = audio::Stream::open(input)?;
    let mut skip = source.delay_frames();
    let mut chunk = source.next_chunk(&mut skip)?;

    // Wait for the first packet before fixing the layout: containers like AAC
    // in MP4 only reveal channels (and possibly the rate) when decoding.
    let source_rate = source.sample_rate;
    let source_channels = source.channels;
    if source_channels == 0 {
        return Err("Unknown channel layout".to_string());
    }
    let target_rate = sample_rate.unwrap_or(source_rate);
    let target_channels = if mono && source_channels > 1 {
        1
    } else {
        source_channels
    };
    let mut resampler = if target_rate != source_rate {
        let resampler = audio::Resampler::new(source_rate, target_rate, target_channels as usize);
        if !resampler.is_active() {
            return Err(format!(
                "Cannot resample from {source_rate} Hz to {target_rate} Hz"
            ));
        }
        Some(resampler)
    } else {
        None
    };

    let (temp, file) = create_temp_wav(output)?;
    let mut cleanup = TempCleanup::new(temp.clone());
    let inner = std::io::BufWriter::with_capacity(64 * 1024, file);
    let mut encoder = writer::WavStream::new(inner, target_channels, target_rate, subtype)
        .map_err(|error| error.to_string())?;

    while let Some(samples) = chunk.take() {
        let folded = if mono && source_channels > 1 {
            audio::convert_channels(&samples, source_channels, target_channels)
        } else {
            samples
        };
        let converted = match &mut resampler {
            Some(resampler) => resampler.process(&folded),
            None => folded,
        };
        encoder
            .append(&converted)
            .map_err(|error| error.to_string())?;
        chunk = source.next_chunk(&mut skip)?;
    }
    if let Some(resampler) = &mut resampler {
        let tail = resampler.flush();
        encoder.append(&tail).map_err(|error| error.to_string())?;
    }
    drop(source);
    encoder.finalize().map_err(|error| error.to_string())?;
    let frames = encoder.frames();
    drop(encoder);
    let bytes = std::fs::metadata(&temp)
        .map(|metadata| metadata.len())
        .unwrap_or(0);
    replace_file(&temp, output)?;
    cleanup.keep();
    Ok(ConvertSummary {
        sample_rate: target_rate,
        channels: target_channels,
        frames,
        bytes,
    })
}

/// Measures peak and RMS levels in one streaming pass, never holding the whole
/// decoded file in memory.
pub(crate) fn stream_levels(path: &str) -> Result<Levels, String> {
    let mut source = audio::Stream::open(path)?;
    let mut skip = source.delay_frames();
    let mut peak = 0.0_f32;
    let mut sum_squares = 0.0_f64;
    let mut sample_count = 0_u64;
    while let Some(chunk) = source.next_chunk(&mut skip)? {
        for &sample in &chunk {
            if !sample.is_finite() {
                return Err("Audio samples must be finite (no NaN or infinity)".to_string());
            }
            peak = peak.max(sample.abs());
            let value = sample as f64;
            sum_squares += value * value;
        }
        sample_count += chunk.len() as u64;
    }
    let channels = source.channels;
    let sample_rate = source.sample_rate;
    if channels == 0 {
        return Err("Unknown channel layout".to_string());
    }
    if sample_rate == 0 {
        return Err("Unknown sample rate".to_string());
    }
    let frames = sample_count / channels as u64;
    let rms = if sample_count == 0 {
        0.0
    } else {
        (sum_squares / sample_count as f64).sqrt()
    };
    if !rms.is_finite() {
        return Err("RMS is not representable in float64".to_string());
    }
    let peak = peak as f64;
    Ok(Levels {
        sample_rate,
        channels,
        frames,
        duration_seconds: frames as f64 / sample_rate as f64,
        peak,
        rms,
        peak_db: (peak > 0.0).then(|| 20.0 * peak.log10()),
        rms_db: (rms > 0.0).then(|| 20.0 * rms.log10()),
    })
}

fn format_db(db: Option<f64>) -> String {
    match db {
        Some(value) => format!("{value:.2} dB"),
        None => "silent".to_string(),
    }
}

fn levels_output(path: &str, levels: &Levels, json: bool) -> String {
    if json {
        serde_json::json!({
            "file": path,
            "sample_rate": levels.sample_rate,
            "channels": levels.channels,
            "frames": levels.frames,
            "duration_seconds": levels.duration_seconds,
            "peak": levels.peak,
            "rms": levels.rms,
            "peak_db": levels.peak_db,
            "rms_db": levels.rms_db,
        })
        .to_string()
    } else {
        format!(
            "file         {path}\n\
             sample rate  {} Hz\n\
             channels     {}\n\
             frames       {}\n\
             duration     {} ({:.3} s)\n\
             peak         {:.6} ({})\n\
             rms          {:.6} ({})",
            levels.sample_rate,
            levels.channels,
            levels.frames,
            clock(levels.duration_seconds as f32),
            levels.duration_seconds,
            levels.peak,
            format_db(levels.peak_db),
            levels.rms,
            format_db(levels.rms_db),
        )
    }
}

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
    Levels {
        path: String,
        json: bool,
    },
    Convert {
        input: String,
        output: String,
        subtype: writer::Subtype,
        sample_rate: Option<u32>,
        mono: bool,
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
        "levels" => {
            let Some(path) = args.get(1).filter(|p| !p.starts_with("--")) else {
                return Command::Fail("levels needs a file path".to_string());
            };
            let mut json = false;
            for arg in &args[2..] {
                match arg.as_str() {
                    "--json" => json = true,
                    other => return Command::Fail(format!("unknown option '{other}'")),
                }
            }
            Command::Levels {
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
            let mut sample_rate = None;
            let mut mono = false;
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
                    "--sample-rate" => match option_value(args, index, "--sample-rate") {
                        Ok(raw) => match raw.parse::<u32>() {
                            Ok(rate) if rate > 0 => {
                                sample_rate = Some(rate);
                                index += 2;
                            }
                            _ => {
                                return Command::Fail(
                                    "--sample-rate needs a positive integer".to_string(),
                                )
                            }
                        },
                        Err(message) => return Command::Fail(message),
                    },
                    "--mono" => {
                        mono = true;
                        index += 1;
                    }
                    other => return Command::Fail(format!("unknown option '{other}'")),
                }
            }
            Command::Convert {
                input: input.clone(),
                output: output.clone(),
                subtype,
                sample_rate,
                mono,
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
        Command::Mcp => py.detach(crate::mcp::run),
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
        Command::Levels { path, json } => match py.detach(|| stream_levels(&path)) {
            Ok(levels) => {
                println!("{}", levels_output(&path, &levels, json));
                0
            }
            Err(message) => fail(message),
        },
        Command::Convert {
            input,
            output,
            subtype,
            sample_rate,
            mono,
        } => match py.detach(|| stream_convert(&input, &output, subtype, sample_rate, mono)) {
            Ok(_) => 0,
            Err(message) => fail(message),
        },
        Command::Edit {
            input,
            output,
            subtype,
            options,
            json,
        } => {
            if let Err(message) = validate_wav_output(&output) {
                return fail(message);
            }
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

    fn fixture(name: &str) -> String {
        format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"))
    }

    fn temp_dir(label: &str) -> std::path::PathBuf {
        let directory =
            std::env::temp_dir().join(format!("sound_rs_cli_{label}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&directory);
        std::fs::create_dir_all(&directory).unwrap();
        directory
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
    fn convert_parses_subtype_rate_and_mono() {
        assert_eq!(
            parse(&args(&["convert", "a.flac", "b.wav"])),
            Command::Convert {
                input: "a.flac".to_string(),
                output: "b.wav".to_string(),
                subtype: writer::Subtype::Pcm16,
                sample_rate: None,
                mono: false,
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
                subtype: writer::Subtype::Float32,
                sample_rate: None,
                mono: false,
            }
        );
        assert_eq!(
            parse(&args(&[
                "convert",
                "a.flac",
                "b.wav",
                "--sample-rate",
                "48000",
                "--mono"
            ])),
            Command::Convert {
                input: "a.flac".to_string(),
                output: "b.wav".to_string(),
                subtype: writer::Subtype::Pcm16,
                sample_rate: Some(48_000),
                mono: true,
            }
        );
    }

    #[test]
    fn levels_parses_optional_json() {
        assert_eq!(
            parse(&args(&["levels", "a.wav"])),
            Command::Levels {
                path: "a.wav".to_string(),
                json: false,
            }
        );
        assert_eq!(
            parse(&args(&["levels", "a.wav", "--json"])),
            Command::Levels {
                path: "a.wav".to_string(),
                json: true,
            }
        );
    }

    #[test]
    fn info_levels_and_convert_reject_bad_arguments() {
        for bad in [
            args(&["info"]),
            args(&["info", "a.flac", "--json", "--nope"]),
            args(&["levels"]),
            args(&["levels", "a.wav", "--nope"]),
            args(&["convert"]),
            args(&["convert", "a.flac"]),
            args(&["convert", "a.flac", "b.wav", "--subtype"]),
            args(&["convert", "a.flac", "b.wav", "--subtype", "mp3"]),
            args(&["convert", "a.flac", "b.wav", "--sample-rate", "0"]),
            args(&["convert", "a.flac", "b.wav", "--sample-rate", "-1"]),
            args(&["convert", "a.flac", "b.wav", "--sample-rate", "abc"]),
            args(&["convert", "a.flac", "b.wav", "--sample-rate"]),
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
    fn stream_convert_resamples_and_folds_channels() {
        let directory = temp_dir("convert");
        let output = directory.join("out.wav");
        let summary = stream_convert(
            &fixture("tone.wav"),
            output.to_str().unwrap(),
            writer::Subtype::Pcm16,
            Some(22_050),
            true,
        )
        .unwrap();
        assert_eq!((summary.sample_rate, summary.channels), (22_050, 1));
        let source = audio::decode(&fixture("tone.wav")).unwrap();
        let source_frames = (source.samples.len() / source.channels as usize) as i64;
        let expected = source_frames * 22_050 / 44_100;
        assert!(
            (summary.frames as i64 - expected).abs() <= 2,
            "{} vs {expected}",
            summary.frames
        );
        assert_eq!(summary.bytes, std::fs::metadata(&output).unwrap().len());
        let decoded = audio::decode(output.to_str().unwrap()).unwrap();
        assert_eq!((decoded.sample_rate, decoded.channels), (22_050, 1));
        assert_eq!(decoded.samples.len() as u64, summary.frames);
        std::fs::remove_dir_all(&directory).ok();
    }

    #[test]
    fn stream_convert_mono_matches_full_decode() {
        let directory = temp_dir("convert_mono");
        let output = directory.join("mono.wav");
        let summary = stream_convert(
            &fixture("tone.wav"),
            output.to_str().unwrap(),
            writer::Subtype::Float32,
            None,
            true,
        )
        .unwrap();
        let expected = audio::decode_with_options(
            &fixture("tone.wav"),
            audio::LoadOptions {
                mono: true,
                ..Default::default()
            },
        )
        .unwrap();
        let decoded = audio::decode(output.to_str().unwrap()).unwrap();
        assert_eq!((decoded.sample_rate, decoded.channels), (44_100, 1));
        assert_eq!(decoded.samples, expected.samples);
        assert_eq!(summary.frames, expected.samples.len() as u64);
        std::fs::remove_dir_all(&directory).ok();
    }

    #[test]
    fn stream_convert_aac_mp4_trims_to_playable_frames() {
        let directory = temp_dir("convert_m4a");
        let output = directory.join("out.wav");
        let summary = stream_convert(
            &fixture("tone.m4a"),
            output.to_str().unwrap(),
            writer::Subtype::Float32,
            None,
            false,
        )
        .unwrap();
        let expected = audio::decode(&fixture("tone.m4a")).unwrap();
        let decoded = audio::decode(output.to_str().unwrap()).unwrap();
        assert_eq!(
            (decoded.sample_rate, decoded.channels),
            (expected.sample_rate, expected.channels)
        );
        assert_eq!(summary.frames, 11_025);
        assert_eq!(
            decoded.samples.len() as u64,
            summary.frames * decoded.channels as u64
        );
        assert_eq!(decoded.samples, expected.samples[..decoded.samples.len()]);
        std::fs::remove_dir_all(&directory).ok();
    }

    #[test]
    fn stream_convert_writes_empty_and_silent_wavs() {
        let directory = temp_dir("convert_empty");
        let empty = directory.join("empty.wav");
        writer::write(
            empty.to_str().unwrap(),
            &[],
            2,
            44_100,
            writer::Subtype::Pcm16,
        )
        .unwrap();
        let output = directory.join("out.wav");
        let summary = stream_convert(
            empty.to_str().unwrap(),
            output.to_str().unwrap(),
            writer::Subtype::Pcm16,
            None,
            false,
        )
        .unwrap();
        assert_eq!(
            (
                summary.sample_rate,
                summary.channels,
                summary.frames,
                summary.bytes
            ),
            (44_100, 2, 0, 44)
        );
        let bytes = std::fs::read(&output).unwrap();
        assert_eq!(bytes.len(), 44);
        assert_eq!(&bytes[..4], b"RIFF");
        assert_eq!(&bytes[8..12], b"WAVE");

        let levels = stream_levels(empty.to_str().unwrap()).unwrap();
        assert_eq!(
            (levels.sample_rate, levels.channels, levels.frames),
            (44_100, 2, 0)
        );
        assert_eq!((levels.peak, levels.rms), (0.0, 0.0));
        assert_eq!((levels.peak_db, levels.rms_db), (None, None));

        let silent = directory.join("silent.wav");
        writer::write(
            silent.to_str().unwrap(),
            &[0.0; 100],
            1,
            8_000,
            writer::Subtype::Pcm16,
        )
        .unwrap();
        let levels = stream_levels(silent.to_str().unwrap()).unwrap();
        assert_eq!(levels.frames, 100);
        assert_eq!((levels.peak, levels.rms), (0.0, 0.0));
        assert_eq!((levels.peak_db, levels.rms_db), (None, None));
        let json: serde_json::Value =
            serde_json::from_str(&levels_output("silent.wav", &levels, true)).unwrap();
        assert!(json["peak_db"].is_null());
        assert!(json["rms_db"].is_null());
        std::fs::remove_dir_all(&directory).ok();
    }

    #[test]
    fn create_temp_wav_skips_existing_collision_without_overwriting() {
        let directory = temp_dir("temp_collision");
        let base = directory.join("out.wav");
        let base = base.to_str().unwrap().to_string();
        let occupied = format!("{base}.occupied.tmp");
        std::fs::write(&occupied, b"occupied").unwrap();

        let candidates = [occupied.clone(), format!("{base}.fresh.tmp")];
        let mut index = 0;
        let (temp, file) = create_temp_wav_with(&base, || {
            let candidate = candidates[index].clone();
            index += 1;
            candidate
        })
        .unwrap();
        drop(file);
        assert_eq!(temp, candidates[1]);
        assert_eq!(std::fs::read(&occupied).unwrap(), b"occupied");
        assert!(std::path::Path::new(&temp).is_file());

        let error = create_temp_wav_with(&base, || occupied.clone()).unwrap_err();
        assert!(error.contains("collisions"), "{error}");
        assert_eq!(std::fs::read(&occupied).unwrap(), b"occupied");
        std::fs::remove_dir_all(&directory).ok();
    }

    #[test]
    fn stream_convert_failure_cleans_temp_and_preserves_destination() {
        let directory = temp_dir("convert_cleanup");
        let bad = directory.join("nonfinite.wav");
        let mut bytes = writer::wav_bytes(&[0.0], 1, 8_000, writer::Subtype::Float32).unwrap();
        bytes[44..48].copy_from_slice(&f32::NAN.to_le_bytes());
        std::fs::write(&bad, bytes).unwrap();
        let destination = directory.join("keep.wav");
        std::fs::write(&destination, b"existing").unwrap();

        let error = stream_convert(
            bad.to_str().unwrap(),
            destination.to_str().unwrap(),
            writer::Subtype::Pcm16,
            None,
            false,
        )
        .unwrap_err();
        assert!(error.contains("finite"), "{error}");
        assert_eq!(std::fs::read(&destination).unwrap(), b"existing");
        let leftovers: Vec<_> = std::fs::read_dir(&directory)
            .unwrap()
            .filter_map(|entry| entry.ok())
            .filter(|entry| entry.file_name().to_string_lossy().ends_with(".tmp"))
            .collect();
        assert!(
            leftovers.is_empty(),
            "temp files left behind: {leftovers:?}"
        );

        let missing = directory.join("missing").join("out.wav");
        let error = stream_convert(
            &fixture("tone.wav"),
            missing.to_str().unwrap(),
            writer::Subtype::Pcm16,
            None,
            false,
        )
        .unwrap_err();
        assert!(error.contains("Cannot create"), "{error}");
        assert!(!missing.parent().unwrap().exists());
        std::fs::remove_dir_all(&directory).ok();
    }

    #[test]
    fn stream_levels_reports_zero_frames_without_nan() {
        let directory = temp_dir("levels_empty");
        let empty = directory.join("empty.wav");
        writer::write(
            empty.to_str().unwrap(),
            &[],
            2,
            44_100,
            writer::Subtype::Pcm16,
        )
        .unwrap();
        let levels = stream_levels(empty.to_str().unwrap()).unwrap();
        assert_eq!((levels.sample_rate, levels.channels), (44_100, 2));
        assert_eq!(levels.frames, 0);
        assert_eq!(levels.duration_seconds, 0.0);
        assert_eq!(levels.peak, 0.0);
        assert_eq!(levels.rms, 0.0);
        assert_eq!(levels.peak_db, None);
        assert_eq!(levels.rms_db, None);
        assert!(levels.duration_seconds.is_finite());
        assert!(levels.peak.is_finite());
        assert!(levels.rms.is_finite());

        let json: serde_json::Value =
            serde_json::from_str(&levels_output("empty.wav", &levels, true)).unwrap();
        assert_eq!(json["frames"].as_u64(), Some(0));
        assert_eq!(json["duration_seconds"].as_f64(), Some(0.0));
        assert_eq!(json["peak"].as_f64(), Some(0.0));
        assert_eq!(json["rms"].as_f64(), Some(0.0));
        assert!(json["peak_db"].is_null());
        assert!(json["rms_db"].is_null());
        std::fs::remove_dir_all(&directory).ok();
    }

    #[test]
    fn stream_convert_validates_before_opening_input() {
        let directory = temp_dir("convert_invalid");
        let missing = directory.join("missing.flac");
        let error = stream_convert(
            missing.to_str().unwrap(),
            directory.join("out.mp3").to_str().unwrap(),
            writer::Subtype::Pcm16,
            None,
            false,
        )
        .unwrap_err();
        assert!(error.contains("Only .wav"), "{error}");

        let output = directory.join("out.wav");
        let error = stream_convert(
            missing.to_str().unwrap(),
            output.to_str().unwrap(),
            writer::Subtype::Pcm16,
            Some(0),
            false,
        )
        .unwrap_err();
        assert!(error.contains("sample_rate"), "{error}");
        assert!(!output.exists());

        let destination = directory.join("keep.wav");
        std::fs::write(&destination, b"keep").unwrap();
        let error = stream_convert(
            missing.to_str().unwrap(),
            destination.to_str().unwrap(),
            writer::Subtype::Pcm16,
            None,
            false,
        )
        .unwrap_err();
        assert!(error.contains("Cannot open"), "{error}");
        assert_eq!(std::fs::read(&destination).unwrap(), b"keep");
        std::fs::remove_dir_all(&directory).ok();
    }

    #[test]
    fn levels_measure_and_render_json_and_human() {
        let path = fixture("tone.wav");
        let levels = stream_levels(&path).unwrap();
        let decoded = audio::decode(&path).unwrap();
        let expected_peak = edit::peak(&decoded.samples).unwrap();
        let expected_rms = edit::rms(&decoded.samples).unwrap();
        assert_eq!(levels.peak, expected_peak);
        assert!((levels.rms - expected_rms).abs() < 1e-12);
        let frames = (decoded.samples.len() / decoded.channels as usize) as u64;
        assert_eq!(levels.frames, frames);
        assert_eq!(
            (levels.sample_rate, levels.channels),
            (decoded.sample_rate, decoded.channels)
        );
        assert!((levels.duration_seconds - frames as f64 / 44_100.0).abs() < 1e-12);
        let peak_db = levels.peak_db.unwrap();
        let rms_db = levels.rms_db.unwrap();
        assert!((peak_db - 20.0 * levels.peak.log10()).abs() < 1e-12);
        assert!((rms_db - 20.0 * levels.rms.log10()).abs() < 1e-12);

        let json: serde_json::Value =
            serde_json::from_str(&levels_output(&path, &levels, true)).unwrap();
        assert_eq!(json["file"].as_str().unwrap(), path);
        assert_eq!(json["sample_rate"].as_u64().unwrap(), 44_100);
        assert_eq!(json["channels"].as_u64().unwrap(), 2);
        assert_eq!(json["frames"].as_u64().unwrap(), frames);
        assert!(
            (json["duration_seconds"].as_f64().unwrap() - levels.duration_seconds).abs() < 1e-12
        );
        assert!((json["peak"].as_f64().unwrap() - levels.peak).abs() < 1e-12);
        assert!((json["rms"].as_f64().unwrap() - levels.rms).abs() < 1e-12);
        assert!((json["peak_db"].as_f64().unwrap() - peak_db).abs() < 1e-12);
        assert!((json["rms_db"].as_f64().unwrap() - rms_db).abs() < 1e-12);

        let human = levels_output(&path, &levels, false);
        assert!(human.contains("sample rate  44100 Hz"), "{human}");
        assert!(human.contains(&format!("frames       {frames}")), "{human}");
        assert!(human.contains("peak"), "{human}");
        assert!(human.contains("rms"), "{human}");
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
