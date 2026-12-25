# Command line

Installing the package also installs `soundrs`. It exists so that a minute after `pip install` you can check that audio works and find the docs, without writing Python.

```bash
soundrs --help
```

```text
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
  Documentation  https://neksand.github.io/sound_rs/
  Source         https://github.com/Neksand/sound_rs
```

## Commands

| Command | What it does |
|---|---|
| soundrs play FILE | Plays a file and waits.  --device  picks an output device,  --volume  takes 0…4. |
| soundrs info FILE [--json] | Sample rate, channel count and duration; reads the header when complete and decodes only when duration or format information is missing.  --json  prints one machine-readable line with frames, codec and bit depth. |
| soundrs levels FILE [--json] | Measures peak, RMS and dBFS levels in a bounded-memory streaming pass. |
| soundrs convert IN OUT.wav | Streams any supported input to PCM16, PCM24 or float32 WAV in bounded memory via  --subtype , with optional  --sample-rate  and  --mono . |
| soundrs edit IN OUT.wav [options] | Decodes any supported input, applies trim ( --start / --end  seconds), gain in dB ( --gain ), linear fades in seconds ( --fade-in / --fade-out ) and/or normalize ( --normalize PEAK ) in that fixed order, then writes WAV.  --json  prints one JSON summary with frames, duration, peak, RMS and bytes. |
| soundrs devices | Output devices, the default marked with  * . |
| soundrs mcp | Starts the MCP stdio server with  audio_info ,  audio_levels ,  convert  and  edit_audio  tools. |
| soundrs docs | Prints the documentation URL, for scripts and  open $(soundrs docs) . |
| soundrs --version | Version on one line, safe to parse. |

`sound-rs` is installed as an alias of the same command.

## Examples

```bash
# does audio work at all?
soundrs play ~/Music/test.flac

# which device names can I pass to Player(device=...)?
soundrs devices

# what is this file before writing any code?
soundrs info podcast.m4a

# machine-readable metadata for scripts and agents
soundrs info podcast.m4a --json

# convert any supported input to WAV
soundrs convert voice.mp3 take.wav --subtype pcm24

# trim to 5-20 s, fade 0.3 s in / 1 s out, gain -3 dB, normalize to 0.9 peak
soundrs edit podcast.m4a clip.wav --start 5 --end 20   --fade-in 0.3 --fade-out 1 --gain -3 --normalize 0.9 --subtype pcm24 --json
```

```text
$ soundrs info podcast.m4a
file         podcast.m4a
sample rate  44100 Hz
channels     2
duration     42:13.6 (2533.612 s)

$ soundrs info podcast.m4a --json
{"file":"podcast.m4a","sample_rate":44100,"channels":2,"duration_seconds":2533.612,"frames":111732289,"codec":"aac","bit_depth":null}
```

## MCP server for AI agents

`soundrs mcp` speaks the Model Context Protocol over stdio. It does not open an audio device. Tools:

- `audio_info(path)` — sample rate, channels, duration, frames, codec and bit depth as JSON text.

- `audio_levels(path)` — peak, RMS, dBFS levels, frames and duration measured in a bounded-memory streaming pass.

- `convert(input, output, subtype=, sample_rate=, mono=)` — stream any supported file to WAV with optional resampling and mono downmix.

- `edit_audio(input, output, subtype=, start_seconds=, end_seconds=, gain_db=, fade_in_seconds=, fade_out_seconds=, normalize_peak=)` — decode, apply trim → gain → fade → normalize in seconds/dB/linear peak, write WAV and return a JSON summary with frames, duration, peak, RMS and bytes.

```json
{
  "mcpServers": {
    "sound_rs": {
      "command": "soundrs",
      "args": ["mcp"]
    }
  }
}
```

This works without an audio device, so it is suitable for containers and coding agents. The MCP client launches the server; paths are local to that process.

## Checking an install

After `pip install sound_rs`:

```bash
soundrs --version      # e.g. soundrs 0.9.2
soundrs devices        # a device list means the audio backend loaded
soundrs play test.wav  # actual output
```

If any of these fail with an import or library error, the audio backend did not load — see [Troubleshooting](faq.html). Decoding and `soundrs info` do not need an output device at all.
