//! Decoding, format probing and sample-rate conversion.

use std::fs::File;
use std::path::Path;
use std::sync::OnceLock;
use symphonia::core::codecs::audio::well_known::{
    CODEC_ID_AAC, CODEC_ID_ALAC, CODEC_ID_MP3, CODEC_ID_OPUS, CODEC_ID_VORBIS,
};
use symphonia::core::codecs::audio::{
    AudioCodecId, AudioCodecParameters, AudioDecoder, AudioDecoderOptions,
};
use symphonia::core::codecs::registry::CodecRegistry;
use symphonia::core::codecs::CodecParameters;
use symphonia::core::common::Tier;
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatOptions, FormatReader, SeekMode, SeekTo, Track, TrackType};
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::units::Timestamp;

/// Every codec symphonia ships plus the pure-Rust Opus decoder. Built once:
/// `symphonia::default::get_codecs()` is immutable, and registering Opus needs
/// a registry we own.
fn codec_registry() -> &'static CodecRegistry {
    static REGISTRY: OnceLock<CodecRegistry> = OnceLock::new();
    REGISTRY.get_or_init(|| {
        let mut registry = CodecRegistry::new();
        symphonia::default::register_enabled_codecs(&mut registry);
        registry.register_audio_decoder_at_tier::<symphonia_opus::OpusDecoder>(Tier::Standard);
        registry
    })
}

fn audio_params(track: &Track) -> Result<&AudioCodecParameters, String> {
    track
        .codec_params
        .as_ref()
        .and_then(CodecParameters::audio)
        .ok_or_else(|| "No audio codec parameters".to_string())
}

fn codec_name(codec: AudioCodecId) -> String {
    codec_registry()
        .get_audio_decoder(codec)
        .map(|d| d.codec.info.short_name.to_string())
        .unwrap_or_else(|| format!("{codec:?}").to_ascii_lowercase())
}

/// Symphonia 0.6's MP3 and Vorbis decoders apply the container's per-packet
/// trims themselves. Skipping the encoder delay again would cut real audio.
fn trims_in_decoder(codec: AudioCodecId) -> bool {
    codec == CODEC_ID_MP3 || codec == CODEC_ID_VORBIS
}

/// Opus pre-skip, in 48 kHz frames, from the `OpusHead` extra data. WebM does
/// not publish it as `Track.delay` the way Ogg does.
fn opus_pre_skip(params: &AudioCodecParameters) -> Option<u32> {
    let data = params.extra_data.as_deref()?;
    if data.len() < 12 || &data[..8] != b"OpusHead" {
        return None;
    }
    Some(u32::from(u16::from_le_bytes([data[10], data[11]])))
}

pub(crate) struct Audio {
    pub sample_rate: u32,
    pub channels: u16,
    pub samples: Vec<f32>,
}

impl Audio {
    fn duration(&self) -> f32 {
        self.samples.len() as f32 / self.sample_rate as f32 / self.channels as f32
    }
}

/// Hard ceiling on decoded samples kept in one allocated buffer (~2 GiB at
/// 4 bytes per float). Long files must use `Decoder` or a ranged `load`.
const MAX_DECODE_SAMPLES: usize = 500_000_000;

/// Validates a decoded packet's layout and rejects mid-stream changes so
/// differently strided packets are never concatenated silently.
fn validate_decoded_spec(
    rate: u32,
    channel_count: usize,
    expected_rate: Option<u32>,
    expected_channels: Option<u16>,
    label: &str,
) -> Result<(u32, u16), String> {
    if rate == 0 {
        return Err(format!("Invalid sample rate 0 decoded from '{label}'"));
    }
    if channel_count == 0 {
        return Err(format!(
            "Invalid channel layout: decoded 0 channels from '{label}'"
        ));
    }
    if channel_count > u16::MAX as usize {
        return Err(format!(
            "Unsupported channel layout: decoded {channel_count} channels from '{label}' (maximum {})",
            u16::MAX
        ));
    }
    let channels = channel_count as u16;
    if let Some(expected) = expected_rate {
        if rate != expected {
            return Err(format!(
                "Sample rate changed mid-stream in '{label}': expected {expected} Hz, got {rate} Hz"
            ));
        }
    }
    if let Some(expected) = expected_channels {
        if channels != expected {
            return Err(format!(
                "Channel count changed mid-stream in '{label}': expected {expected}, got {channels}"
            ));
        }
    }
    Ok((rate, channels))
}

/// Reads the optional rate/channel layout from container codec parameters,
/// rejecting zero/overflowing values before they can size a buffer.
fn track_layout(
    params: &AudioCodecParameters,
    label: &str,
) -> Result<(Option<u32>, Option<u16>), String> {
    let rate = params.sample_rate;
    if rate == Some(0) {
        return Err(format!("Invalid sample rate 0 in '{label}' header"));
    }
    let channels = match params.channels.as_ref() {
        Some(channels) => {
            let count = channels.count();
            if count == 0 {
                return Err(format!(
                    "Invalid channel layout: header declares 0 channels in '{label}'"
                ));
            }
            if count > u16::MAX as usize {
                return Err(format!(
                    "Unsupported channel layout: header declares {count} channels in '{label}' (maximum {})",
                    u16::MAX
                ));
            }
            Some(count as u16)
        }
        None => None,
    };
    Ok((rate, channels))
}

/// Reserves room for decoded samples without aborting on allocation failure
/// and enforces an explicit ceiling against corrupt/OOM-bomb headers.
fn reserve_decoded_samples(
    samples: &mut Vec<f32>,
    additional: usize,
    limit: usize,
    label: &str,
) -> Result<(), String> {
    if additional == 0 {
        return Ok(());
    }
    if samples
        .len()
        .checked_add(additional)
        .is_none_or(|total| total > limit)
    {
        return Err(format!(
            "Cannot allocate decoded audio for '{label}': exceeds the {limit} sample limit"
        ));
    }
    samples
        .try_reserve(additional)
        .map_err(|_| format!("Cannot allocate {additional} decoded samples for '{label}'"))
}

/// Opens the container and reports the file size captured from the same
/// descriptor, so the decode preallocator can bound its reservation.
fn open_with_len(path: &str) -> Result<(Box<dyn FormatReader>, Option<u64>), String> {
    let file = File::open(path).map_err(|e| format!("Cannot open '{path}': {e}"))?;
    let source_bytes = file.metadata().ok().map(|m| m.len());
    let mut hint = Hint::new();
    if let Some(ext) = Path::new(path).extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }
    let format = symphonia::default::get_probe()
        .probe(
            &hint,
            MediaSourceStream::new(Box::new(file), Default::default()),
            FormatOptions::default(),
            MetadataOptions::default(),
        )
        .map_err(|e| format!("Unsupported or corrupt audio file '{path}': {e}"))?;
    Ok((format, source_bytes))
}

/// Opens the container. This is also the format check: whatever symphonia can
/// probe is what we support, so there is no extension list to keep in sync.
pub(crate) fn open(path: &str) -> Result<Box<dyn FormatReader>, String> {
    open_with_len(path).map(|(format, _)| format)
}

/// What the container header claims, without touching the audio payload.
pub(crate) struct TrackInfo {
    sample_rate: Option<u32>,
    channels: Option<u16>,
    frames: Option<u64>,
    codec: Option<String>,
    bit_depth: Option<u32>,
}

pub(crate) fn probe_info(path: &str) -> Result<TrackInfo, String> {
    let format = open(path)?;
    let track = format
        .default_track(TrackType::Audio)
        .ok_or("No audio track found")?;
    let params = audio_params(track)?;
    let (sample_rate, channels) = track_layout(params, path)?;
    let delay = if trims_in_decoder(params.codec) {
        0
    } else {
        let pre_skip = if params.codec == CODEC_ID_OPUS {
            opus_pre_skip(params)
        } else {
            None
        };
        track
            .delay
            .or(pre_skip)
            .or_else(|| {
                // Only MP4/M4A AAC/ALAC can carry priming in the edit list;
                // skip the extra open for every other codec.
                if matches!(params.codec, CODEC_ID_AAC | CODEC_ID_ALAC) {
                    mp4_priming(path).map(|f| f.min(u32::MAX as u64) as u32)
                } else {
                    None
                }
            })
            .unwrap_or(0)
    };
    // 0.6 reports the playable count, except Ogg, which still counts the delay.
    let frames = track
        .num_frames
        .map(|frames| frames.saturating_sub(delay as u64));
    Ok(TrackInfo {
        sample_rate,
        channels,
        frames,
        codec: Some(codec_name(params.codec)),
        bit_depth: if params.codec == CODEC_ID_OPUS {
            None
        } else {
            params.bits_per_sample
        },
    })
}

/// Lightweight metadata for `probe()`. Unlike `get_audio_info`, this reports
/// the codec and bit depth, and keeps unknown fields as `None`.
pub(crate) struct Details {
    pub sample_rate: u32,
    pub channels: u16,
    pub duration_seconds: Option<f64>,
    pub frames: Option<u64>,
    pub codec: Option<String>,
    pub bit_depth: Option<u32>,
}

pub(crate) fn details(path: &str) -> Result<Details, String> {
    let info = probe_info(path)?;
    let (mut rate, mut channels) = (info.sample_rate, info.channels);
    if rate.is_none() || channels.is_none() {
        let (sniffed_rate, sniffed_channels) = sniff_spec(path)?;
        rate.get_or_insert(sniffed_rate);
        channels.get_or_insert(sniffed_channels);
    }
    let rate = rate.ok_or("Unknown sample rate")?;
    let channels = channels.ok_or("Unknown channel layout")?;
    let frames = info.frames;
    Ok(Details {
        sample_rate: rate,
        channels,
        duration_seconds: frames.map(|frames| frames as f64 / rate as f64),
        frames,
        codec: info.codec,
        bit_depth: info.bit_depth,
    })
}

/// Samples to reserve up front. When the source size is known, bound the
/// reservation by 64 samples per source byte and the absolute sample ceiling:
/// real files then reserve their exact decoded length once, while a tiny
/// hostile file claiming billions of frames can reserve only a few KiB.
/// Without a source size, keep the one-minute and 32 MiB ceilings so a corrupt
/// header cannot reserve gigabytes.
fn prealloc_capacity(
    frames: Option<u64>,
    channels: Option<u16>,
    rate: Option<u32>,
    source_bytes: Option<u64>,
) -> usize {
    let (Some(frames), Some(channels)) = (frames, channels) else {
        return 0;
    };
    let wanted = frames.saturating_mul(channels as u64);
    let cap = if let Some(bytes) = source_bytes {
        wanted
            .min(bytes.saturating_mul(64))
            .min(MAX_DECODE_SAMPLES as u64)
    } else {
        let rate = rate.unwrap_or(48_000) as u64;
        wanted.min(rate * channels as u64 * 60).min(8 * 1024 * 1024)
    };
    usize::try_from(cap).unwrap_or(0)
}

/// Iterates the child boxes of an ISO-BMFF buffer: `(fourcc, body)` pairs,
/// where `body` excludes the box header.
fn mp4_children(data: &[u8]) -> Vec<(&[u8; 4], &[u8])> {
    let mut children = Vec::new();
    let mut offset = 0usize;
    while data.len() - offset >= 8 {
        let size = u32::from_be_bytes([
            data[offset],
            data[offset + 1],
            data[offset + 2],
            data[offset + 3],
        ]) as usize;
        let kind: &[u8; 4] = data[offset + 4..offset + 8].try_into().unwrap();
        let (header, size) = match size {
            1 => {
                if data.len() - offset < 16 {
                    break;
                }
                let large = u64::from_be_bytes(data[offset + 8..offset + 16].try_into().unwrap());
                let Ok(size) = usize::try_from(large) else {
                    break;
                };
                (16usize, size)
            }
            0 => (8usize, data.len() - offset),
            size => (8usize, size),
        };
        // Compare against the remaining length before adding an untrusted
        // extended size to the offset; the addition itself can overflow.
        if size < header || size > data.len() - offset {
            break;
        }
        children.push((kind, &data[offset + header..offset + size]));
        offset += size;
    }
    children
}

fn mp4_child<'a>(data: &'a [u8], kind: &[u8; 4]) -> Option<&'a [u8]> {
    mp4_children(data)
        .into_iter()
        .find(|(k, _)| *k == kind)
        .map(|(_, body)| body)
}

/// AAC decoders emit priming frames before the real signal, and MP4 edit lists
/// record how many via an `elst` `media_time`. Symphonia parses that box but
/// does not expose it, so read the first audio track's edit list directly.
/// Rejects anything whose first box is not `ftyp`, so no separate format sniff
/// open is needed. Returns `None` for anything that does not look like a sound
/// track edit.
fn mp4_priming(path: &str) -> Option<u64> {
    use std::io::{Read, Seek, SeekFrom};

    let mut file = File::open(path).ok()?;
    let total = file.metadata().ok()?.len();

    // Walk top-level boxes until `moov`, which may sit after a large `mdat`.
    let moov = {
        let mut offset = 0u64;
        loop {
            if total - offset < 8 {
                return None;
            }
            file.seek(SeekFrom::Start(offset)).ok()?;
            let mut header = [0u8; 16];
            file.read_exact(&mut header[..8]).ok()?;
            let mut size = u32::from_be_bytes(header[..4].try_into().ok()?) as u64;
            let kind: [u8; 4] = header[4..8].try_into().ok()?;
            if offset == 0 && &kind != b"ftyp" {
                return None;
            }
            let mut header_len = 8u64;
            if size == 1 {
                file.read_exact(&mut header[8..16]).ok()?;
                size = u64::from_be_bytes(header[8..16].try_into().ok()?);
                header_len = 16;
            } else if size == 0 {
                size = total - offset;
            }
            if size < header_len || size > total - offset {
                return None;
            }
            if &kind == b"moov" {
                // A moov box is metadata; anything this large is not a normal file.
                let payload = size - header_len;
                if payload > 32 * 1024 * 1024 {
                    return None;
                }
                let len = usize::try_from(payload).ok()?;
                let mut buf = Vec::new();
                buf.try_reserve_exact(len).ok()?;
                buf.resize(len, 0);
                file.read_exact(&mut buf).ok()?;
                break buf;
            }
            offset += size;
        }
    };

    priming_from_moov(&moov)
}

/// Same edit-list read as `mp4_priming`, for bytes that are already in memory.
fn mp4_priming_bytes(data: &[u8]) -> Option<u64> {
    priming_from_moov(mp4_child(data, b"moov")?)
}

fn priming_from_moov(moov: &[u8]) -> Option<u64> {
    for (kind, trak) in mp4_children(moov) {
        if kind != b"trak" {
            continue;
        }
        let Some(mdia) = mp4_child(trak, b"mdia") else {
            continue;
        };
        let Some(hdlr) = mp4_child(mdia, b"hdlr") else {
            continue;
        };
        if hdlr.get(8..12) != Some(b"soun") {
            continue;
        }
        let edts = mp4_child(trak, b"edts")?;
        let elst = mp4_child(edts, b"elst")?;
        let version = *elst.first()?;
        let count = u32::from_be_bytes(elst.get(4..8)?.try_into().ok()?);
        if version > 1 || count == 0 {
            return None;
        }
        // Entry: segment_duration, then media_time (in media timescale = frames).
        let media_time = if version == 1 {
            i64::from_be_bytes(elst.get(16..24)?.try_into().ok()?)
        } else {
            i32::from_be_bytes(elst.get(12..16)?.try_into().ok()?) as i64
        };
        return (media_time > 0).then_some(media_time as u64);
    }

    None
}

/// Appends a decoded chunk, skipping the first `skip` samples of the file.
/// Done at append time so the encoder delay never costs a memmove of the whole
/// buffer afterwards. Returns the skip still owed.
fn append_skipping(samples: &mut Vec<f32>, chunk: &[f32], skip: usize) -> usize {
    if skip >= chunk.len() {
        return skip - chunk.len();
    }
    samples.extend_from_slice(&chunk[skip..]);
    0
}

pub(crate) fn decode(path: &str) -> Result<Audio, String> {
    decode_symphonia(path)
}

/// Options for `load`. Defaults reproduce a plain full decode.
#[derive(Default, Clone, Copy)]
pub(crate) struct LoadOptions {
    pub sample_rate: Option<u32>,
    pub mono: bool,
    pub offset: f64,
    pub duration: Option<f64>,
}

/// Decodes a window of a file through the streaming reader, then applies the
/// requested channel fold and sample rate.
pub(crate) fn decode_with_options(path: &str, options: LoadOptions) -> Result<Audio, String> {
    let audio = if options.offset > 0.0 || options.duration.is_some() {
        decode_range(path, options.offset, options.duration)?
    } else {
        decode(path)?
    };
    apply_load_options(audio, options)
}

/// Applies channel folding and resampling after the source window is decoded.
fn apply_load_options(mut audio: Audio, options: LoadOptions) -> Result<Audio, String> {
    if options.mono && audio.channels > 1 {
        audio.samples = convert_channels(&audio.samples, audio.channels, 1);
        audio.channels = 1;
    }

    if let Some(rate) = options.sample_rate {
        if rate != audio.sample_rate {
            audio.samples = resample_all(
                &audio.samples,
                audio.sample_rate,
                rate,
                audio.channels as usize,
            )?;
            audio.sample_rate = rate;
        }
    }

    Ok(audio)
}

fn decode_range(path: &str, offset: f64, duration: Option<f64>) -> Result<Audio, String> {
    let mut stream = Stream::open(path)?;
    decode_stream_range(&mut stream, offset, duration, || {
        sniff_spec(path).map(|(_, channels)| channels)
    })
}

fn decode_stream_range(
    stream: &mut Stream,
    offset: f64,
    duration: Option<f64>,
    fallback_channels: impl FnOnce() -> Result<u16, String>,
) -> Result<Audio, String> {
    if offset > 0.0 {
        let requested = (offset * stream.sample_rate as f64).round();
        let past_known_end = stream
            .trim_frames
            .is_some_and(|frames| requested >= frames as f64);
        if past_known_end || !requested.is_finite() || requested > i64::MAX as f64 {
            // Seeking is intentionally clamped to the last playable frame, so
            // an offset at/past the end must return an empty window here
            // instead of decoding that final frame.
            let channels = if stream.channels == 0 {
                fallback_channels()?
            } else {
                stream.channels
            };
            return Ok(Audio {
                sample_rate: stream.sample_rate,
                channels,
                samples: Vec::new(),
            });
        }
        stream.seek(offset)?;
    }

    let mut skip = if offset > 0.0 {
        0
    } else {
        stream.delay_frames()
    };
    let mut samples = Vec::new();
    let mut frames = 0u64;
    let mut limit: Option<u64> = None;

    while let Some(chunk) = stream.next_chunk(&mut skip)? {
        let channels = stream.channels.max(1) as usize;
        if limit.is_none() {
            limit = duration
                .map(|seconds| (seconds.max(0.0) * stream.sample_rate as f64).round() as u64);
        }
        let available = chunk.len() / channels;
        let take = match limit {
            Some(limit) => {
                let remaining = limit.saturating_sub(frames);
                available.min(usize::try_from(remaining).unwrap_or(usize::MAX))
            }
            None => available,
        };
        let take_samples = take * channels;
        if take_samples > 0 {
            reserve_decoded_samples(&mut samples, take_samples, MAX_DECODE_SAMPLES, "audio data")?;
            samples.extend_from_slice(&chunk[..take_samples]);
        }
        frames += take as u64;
        if limit.is_some_and(|limit| frames >= limit) {
            break;
        }
    }

    // An empty window is a valid request (duration=0, or an offset at the end),
    // not a broken file.
    Ok(Audio {
        sample_rate: stream.sample_rate,
        channels: stream.channels,
        samples,
    })
}

fn probe_bytes(data: &[u8]) -> Result<Box<dyn FormatReader>, String> {
    let mut buffer = Vec::new();
    buffer
        .try_reserve_exact(data.len())
        .map_err(|_| format!("Cannot allocate {} bytes for audio data", data.len()))?;
    buffer.extend_from_slice(data);
    let reader = Box::new(std::io::Cursor::new(buffer));
    let mss = MediaSourceStream::new(reader, Default::default());
    symphonia::default::get_probe()
        .probe(
            &Hint::new(),
            mss,
            FormatOptions::default(),
            MetadataOptions::default(),
        )
        .map_err(|e| format!("Unsupported or corrupt audio data: {e}"))
}

fn decode_bytes_range(data: &[u8], offset: f64, duration: Option<f64>) -> Result<Audio, String> {
    let mut stream = Stream::open_bytes(data)?;
    decode_stream_range(&mut stream, offset, duration, || {
        sniff_spec_bytes(data).map(|(_, channels)| channels)
    })
}

/// Decodes bytes that are already in memory. Used by tests and the decoder
/// fuzz test, which cannot afford a temp file per case.
#[cfg(test)]
pub(crate) fn decode_bytes(data: &[u8]) -> Result<Audio, String> {
    decode_bytes_with_options(data, LoadOptions::default())
}

fn decode_bytes_full(data: &[u8]) -> Result<Audio, String> {
    let format = probe_bytes(data)?;
    decode_format(
        format,
        || mp4_priming_bytes(data),
        Some(data.len() as u64),
        "audio data",
    )
}

/// Same options as `decode_with_options`, for audio bytes already in memory.
pub(crate) fn decode_bytes_with_options(
    data: &[u8],
    options: LoadOptions,
) -> Result<Audio, String> {
    let audio = if options.offset > 0.0 || options.duration.is_some() {
        decode_bytes_range(data, options.offset, options.duration)?
    } else {
        decode_bytes_full(data)?
    };
    apply_load_options(audio, options)
}

fn decode_symphonia(path: &str) -> Result<Audio, String> {
    let (format, source_bytes) = open_with_len(path)?;
    decode_format(format, || mp4_priming(path), source_bytes, path)
}

/// Shared decode loop: a probed container, a lazy MP4 priming source, the
/// source size when known, and a label for error messages.
fn decode_format(
    mut format: Box<dyn FormatReader>,
    priming: impl FnOnce() -> Option<u64>,
    source_bytes: Option<u64>,
    label: &str,
) -> Result<Audio, String> {
    // Codec params are not always complete (AAC in MP4 has no channel layout
    // in the container), so fall back to the first decoded frame's spec.
    let (
        mut sample_rate,
        mut channels,
        n_frames,
        mut delay,
        mut padding,
        codec,
        pre_skip,
        mut decoder,
        track_id,
    ) = {
        let track = format
            .default_track(TrackType::Audio)
            .ok_or("No audio track found")?;
        let params = audio_params(track)?;
        let (sample_rate, channels) = track_layout(params, label)?;
        let decoder = codec_registry()
            .make_audio_decoder(params, &AudioDecoderOptions::default())
            .map_err(|e| format!("Unsupported codec: {e}"))?;
        (
            sample_rate,
            channels,
            track.num_frames,
            track.delay,
            track.padding,
            params.codec,
            if params.codec == CODEC_ID_OPUS {
                opus_pre_skip(params)
            } else {
                None
            },
            decoder,
            track.id,
        )
    };

    // One allocation for the whole file instead of repeated Vec growth.
    // MP3/OGG declare the delay; AAC/ALAC in MP4 only record it in the edit
    // list, so touch the file/bytes again only when no header delay exists.
    if !trims_in_decoder(codec)
        && delay.is_none()
        && pre_skip.is_none()
        && matches!(codec, CODEC_ID_AAC | CODEC_ID_ALAC)
    {
        delay = priming().map(|frames| frames.min(u32::MAX as u64) as u32);
    }
    // Opus in WebM keeps the pre-skip in OpusHead instead of Track.delay.
    delay = delay.or(pre_skip);
    // Symphonia 0.6's MP3/Vorbis decoders already drop delay and padding.
    if trims_in_decoder(codec) {
        delay = None;
        padding = None;
    }

    let mut samples = Vec::new();
    let prealloc = prealloc_capacity(n_frames, channels, sample_rate, source_bytes);
    if prealloc > 0 {
        samples
            .try_reserve_exact(prealloc)
            .map_err(|_| format!("Cannot allocate {prealloc} decoded samples for '{label}'"))?;
    }
    let mut packet_samples: Vec<f32> = Vec::new();
    // Samples still owed to the encoder delay. Resolved once the channel count
    // is known: AAC has no channel layout in the container until the first
    // packet is decoded, and the skip is per channel.
    let mut leading_skip: Option<usize> = None;

    loop {
        let packet = match format.next_packet() {
            Ok(Some(packet)) => packet,
            Ok(None) => break,
            Err(SymphoniaError::IoError(e)) => {
                if e.kind() == std::io::ErrorKind::UnexpectedEof {
                    break;
                }
                return Err(format!("Read error: {e}"));
            }
            Err(SymphoniaError::ResetRequired) => break,
            Err(e) => return Err(format!("Read error: {e}")),
        };
        // Containers can carry video, cover art or extra audio tracks. Only
        // packets for the selected audio track may reach its decoder.
        if packet.track_id != track_id {
            continue;
        }

        let decoded = match decoder.decode(&packet) {
            Ok(decoded) => decoded,
            // A truncated tail is not a reason to throw away the whole file.
            Err(SymphoniaError::IoError(e)) => {
                if e.kind() == std::io::ErrorKind::UnexpectedEof {
                    break;
                }
                return Err(format!("Decode error: {e}"));
            }
            Err(e) => return Err(format!("Decode error: {e}")),
        };

        let spec = decoded.spec();
        let (rate, decoded_channels) = validate_decoded_spec(
            spec.rate(),
            spec.channels().count(),
            sample_rate,
            channels,
            label,
        )?;
        sample_rate.get_or_insert(rate);
        channels.get_or_insert(decoded_channels);

        let ch = channels.unwrap_or(0) as usize;
        let owed =
            *leading_skip.get_or_insert_with(|| (delay.unwrap_or(0) as usize).saturating_mul(ch));
        if owed == 0 {
            // No leading trim left: copy straight into the output buffer so
            // samples are written once instead of staging in `packet_samples`.
            let count = decoded.samples_interleaved();
            reserve_decoded_samples(&mut samples, count, MAX_DECODE_SAMPLES, label)?;
            let start = samples.len();
            samples.resize(start + count, 0.0);
            decoded.copy_to_slice_interleaved::<f32, _>(&mut samples[start..]);
        } else {
            // Symphonia 0.6 converts every sample format to f32 and interleaves
            // while copying; the buffer is reused until the delay is consumed.
            decoded.copy_to_vec_interleaved::<f32>(&mut packet_samples);
            let to_append = packet_samples.len().saturating_sub(owed);
            reserve_decoded_samples(&mut samples, to_append, MAX_DECODE_SAMPLES, label)?;
            leading_skip = Some(append_skipping(&mut samples, &packet_samples, owed));
        }
    }

    if samples.is_empty() {
        // A valid zero-frame file (for example a 44-byte WAV written from an
        // empty edited array) is not corrupt: return its declared layout.
        if n_frames == Some(0) {
            return Ok(Audio {
                sample_rate: sample_rate.ok_or("Unknown sample rate")?,
                channels: channels.ok_or("Unknown channel layout")?,
                samples: Vec::new(),
            });
        }
        return Err(format!("No audio data decoded from '{label}'"));
    }

    let channels = channels.ok_or("Unknown channel layout")?;
    let ch = channels as usize;

    // Trailing padding is dropped from the end, which is free.
    if let Some(padding) = padding {
        let keep = samples
            .len()
            .saturating_sub((padding as usize).saturating_mul(ch));
        samples.truncate(keep);
    }
    if samples.is_empty() {
        return Err(format!(
            "'{label}' contains no audio after trimming encoder padding"
        ));
    }

    Ok(Audio {
        sample_rate: sample_rate.ok_or("Unknown sample rate")?,
        channels,
        samples,
    })
}

/// Converts an interleaved buffer from `src` to `dst` channels. Down-mixing
/// stereo averages both channels; everything else repeats or truncates
/// channels in order, which is what a simple mixer does.
pub(crate) fn convert_channels(samples: &[f32], src: u16, dst: u16) -> Vec<f32> {
    let (src, dst) = (src as usize, dst as usize);
    if src == dst || src == 0 || dst == 0 {
        return samples.to_vec();
    }

    if src == 2 && dst == 1 {
        let mut out = Vec::with_capacity(samples.len() / 2);
        out.extend(
            samples
                .as_chunks::<2>()
                .0
                .iter()
                .map(|frame| (frame[0] + frame[1]) * 0.5),
        );
        return out;
    }

    if src == 1 && dst == 2 {
        let mut out = Vec::with_capacity(samples.len() * 2);
        for &sample in samples {
            out.push(sample);
            out.push(sample);
        }
        return out;
    }

    if dst == 1 && src > 1 {
        // Sum and average every channel. A surround layout would want proper
        // downmix coefficients, but averaging beats silently keeping only the
        // left channel.
        let frames = samples.len() / src;
        let scale = 1.0 / src as f32;
        let mut out = Vec::with_capacity(frames);
        for frame in samples.chunks_exact(src) {
            out.push(frame.iter().sum::<f32>() * scale);
        }
        return out;
    }

    let frames = samples.len() / src;
    let mut out = Vec::with_capacity(frames * dst);
    for frame in 0..frames {
        for channel in 0..dst {
            out.push(samples[frame * src + channel % src]);
        }
    }
    out
}

/// Decodes one audio packet to learn the real sample rate and channel count
/// when the container header does not carry them (AAC in MP4).
fn sniff_spec(path: &str) -> Result<(u32, u16), String> {
    sniff_spec_format(open(path)?, path)
}

fn sniff_spec_bytes(data: &[u8]) -> Result<(u32, u16), String> {
    sniff_spec_format(probe_bytes(data)?, "audio data")
}

fn sniff_spec_format(mut format: Box<dyn FormatReader>, label: &str) -> Result<(u32, u16), String> {
    let (mut decoder, channel_hint, track_id) = {
        let track = format
            .default_track(TrackType::Audio)
            .ok_or("No audio track found")?;
        let params = audio_params(track)?;
        let (_, channels) = track_layout(params, label)?;
        let decoder = codec_registry()
            .make_audio_decoder(params, &AudioDecoderOptions::default())
            .map_err(|e| format!("Unsupported codec: {e}"))?;
        (decoder, channels, track.id)
    };
    let packet = loop {
        match format.next_packet() {
            Ok(Some(packet)) if packet.track_id == track_id => break packet,
            Ok(Some(_)) => continue,
            Ok(None) => return Err("No audio packet".to_string()),
            Err(e) => return Err(format!("Read error: {e}")),
        }
    };
    let decoded = decoder
        .decode(&packet)
        .map_err(|e| format!("Decode error: {e}"))?;
    let spec = decoded.spec();
    let (rate, decoded_channels) = validate_decoded_spec(
        spec.rate(),
        spec.channels().count(),
        None,
        channel_hint,
        label,
    )?;
    Ok((rate, channel_hint.unwrap_or(decoded_channels)))
}

/// Track length in seconds from the header, without decoding.
pub(crate) fn duration_seconds(path: &str) -> Result<Option<f64>, String> {
    let info = probe_info(path)?;
    match (info.sample_rate, info.frames) {
        (Some(rate), Some(frames)) => Ok(Some(frames as f64 / rate as f64)),
        _ => Ok(None),
    }
}

pub(crate) fn info_or_decode(path: &str) -> Result<(u32, u16, f32), String> {
    let info = probe_info(path)?;
    let (mut rate, mut channels) = (info.sample_rate, info.channels);

    if rate.is_none() || channels.is_none() {
        let (sniffed_rate, sniffed_channels) = sniff_spec(path)?;
        rate.get_or_insert(sniffed_rate);
        channels.get_or_insert(sniffed_channels);
    }

    if let (Some(rate), Some(channels), Some(frames)) = (rate, channels, info.frames) {
        return Ok((rate, channels, frames as f32 / rate as f32));
    }

    let audio = decode(path)?;
    Ok((audio.sample_rate, audio.channels, audio.duration()))
}

/// Sample-rate conversion, using rubato's FFT resampler so that downsampling
/// is low-pass filtered instead of aliased.
pub(crate) struct Resampler {
    inner: Option<rubato::Fft<f32>>,
    channels: usize,
    source_rate: u32,
    target_rate: u32,
    input_frames: u64,
    output_frames: u64,
    /// Interleaved input accumulated until the resampler's fixed chunk is full.
    pending: Vec<f32>,
    /// Number of already-consumed samples at the front of `pending`; avoids a
    /// per-chunk drain() memmove when several chunks are processed at once.
    pending_offset: usize,
    /// Frames of filter delay still to drop from the output; without this the
    /// stream starts a few milliseconds of silence late.
    skip_output: usize,
    /// Reusable output buffer for `process_into_buffer`; sized once and reused
    /// on every chunk instead of allocating a new Vec per call.
    scratch: Vec<f32>,
}

/// Chunk size for streaming resampling: 1024 frames keeps the filter sharp
/// while adding ~21 ms of latency at 48 kHz.
const RESAMPLE_CHUNK: usize = 1024;

impl Resampler {
    pub fn new(src_rate: u32, dst_rate: u32, channels: usize) -> Self {
        let inner = if src_rate == dst_rate || channels == 0 {
            None
        } else {
            rubato::Fft::<f32>::new(
                src_rate as usize,
                dst_rate as usize,
                RESAMPLE_CHUNK,
                channels,
                rubato::FixedSync::Input,
            )
            .ok()
        };
        let skip_output = inner
            .as_ref()
            .map(|inner| {
                use rubato::Resampler as _;
                inner.output_delay()
            })
            .unwrap_or(0);
        Self {
            inner,
            channels,
            source_rate: src_rate,
            target_rate: dst_rate,
            input_frames: 0,
            output_frames: 0,
            pending: Vec::new(),
            pending_offset: 0,
            skip_output,
            scratch: Vec::new(),
        }
    }

    pub fn reset(&mut self) {
        if let Some(inner) = &mut self.inner {
            use rubato::Resampler as _;
            inner.reset();
            self.skip_output = inner.output_delay();
        }
        self.pending.clear();
        self.pending_offset = 0;
        self.input_frames = 0;
        self.output_frames = 0;
    }

    /// False when a requested rate conversion could not be constructed. The
    /// caller can then fail loudly instead of receiving unfiltered audio.
    pub fn is_active(&self) -> bool {
        self.inner.is_some()
    }

    /// Drops the consumed prefix of `pending` once it is all consumed or large
    /// enough that keeping it would waste memory or slow down future slices.
    fn compact_pending(&mut self) {
        if self.pending_offset == 0 {
            return;
        }
        if self.pending_offset >= self.pending.len() {
            self.pending.clear();
            self.pending_offset = 0;
            return;
        }
        if self.pending_offset >= 64 * 1024 || self.pending_offset >= self.pending.len() / 2 {
            let keep = self.pending.len() - self.pending_offset;
            self.pending.copy_within(self.pending_offset.., 0);
            self.pending.truncate(keep);
            self.pending_offset = 0;
        }
    }

    /// Drains the filter at end of stream, even when the input ended on a full
    /// chunk. Startup delay and zero-padding are not part of the real audio.
    /// Call `reset` before feeding another stream after this final drain.
    pub fn flush(&mut self) -> Vec<f32> {
        use rubato::Resampler as _;
        let Some(inner) = &mut self.inner else {
            self.pending_offset = 0;
            return std::mem::take(&mut self.pending);
        };
        let channels = self.channels;
        // Integer arithmetic avoids adding a spurious frame when a floating
        // resample ratio lands just above an exact duration (44100 -> 48000).
        let expected = (self.input_frames as u128 * self.target_rate as u128)
            .div_ceil(self.source_rate as u128);
        let mut out = Vec::new();
        while (self.output_frames as u128) < expected {
            let frames = (self.pending.len() - self.pending_offset) / channels;
            let Ok(adapter) = rubato::audioadapter_buffers::direct::InterleavedSlice::new(
                &self.pending[self.pending_offset..],
                channels,
                frames,
            ) else {
                self.pending.clear();
                self.pending_offset = 0;
                break;
            };
            let indexing = rubato::Indexing {
                input_offset: 0,
                output_offset: 0,
                partial_len: Some(frames),
                active_channels_mask: None,
            };
            let out_frames = inner.output_frames_next();
            let out_samples = out_frames * channels;
            if self.scratch.len() < out_samples {
                self.scratch.resize(out_samples, 0.0);
            }
            let produced = {
                let Ok(mut out_adapter) =
                    rubato::audioadapter_buffers::direct::InterleavedSlice::new_mut(
                        &mut self.scratch[..out_samples],
                        channels,
                        out_frames,
                    )
                else {
                    break;
                };
                match inner.process_into_buffer(&adapter, &mut out_adapter, Some(&indexing)) {
                    Ok((_, produced)) => produced.min(out_frames),
                    Err(_) => break,
                }
            };
            // Subsequent iterations pump zeros to release the filter tail.
            self.pending.clear();
            self.pending_offset = 0;
            let data_len = produced * channels;
            let drop = self.skip_output.min(data_len / channels);
            self.skip_output -= drop;
            let remaining = expected - self.output_frames as u128;
            let take = (data_len / channels - drop).min(remaining.min(usize::MAX as u128) as usize);
            out.extend_from_slice(&self.scratch[drop * channels..(drop + take) * channels]);
            self.output_frames += take as u64;
        }
        out
    }

    /// Resamples as much of the input as can be resampled right now. The
    /// leftover stays buffered until the next call.
    pub fn process(&mut self, input: &[f32]) -> Vec<f32> {
        use rubato::Resampler as _;
        let Some(inner) = &mut self.inner else {
            return input.to_vec();
        };
        let channels = self.channels;
        self.input_frames += (input.len() / channels) as u64;
        self.pending.extend_from_slice(input);

        let mut out = Vec::new();
        loop {
            let need = inner.input_frames_next();
            let end = self.pending_offset + need * channels;
            if end > self.pending.len() {
                break;
            }
            let start = self.pending_offset;
            let Ok(adapter) = rubato::audioadapter_buffers::direct::InterleavedSlice::new(
                &self.pending[start..end],
                channels,
                need,
            ) else {
                break;
            };
            let out_frames = inner.output_frames_next();
            let out_samples = out_frames * channels;
            if self.scratch.len() < out_samples {
                self.scratch.resize(out_samples, 0.0);
            }
            let Ok(mut out_adapter) =
                rubato::audioadapter_buffers::direct::InterleavedSlice::new_mut(
                    &mut self.scratch[..out_samples],
                    channels,
                    out_frames,
                )
            else {
                break;
            };
            let produced = match inner.process_into_buffer(&adapter, &mut out_adapter, None) {
                Ok((_, produced)) => produced.min(out_frames),
                Err(_) => break,
            };
            self.pending_offset = end;
            let data_len = produced * channels;
            let skipped = if self.skip_output > 0 {
                let drop = (self.skip_output * channels).min(data_len);
                self.skip_output -= drop / channels.max(1);
                drop
            } else {
                0
            };
            self.output_frames += ((data_len - skipped) / channels) as u64;
            out.extend_from_slice(&self.scratch[skipped..data_len]);
        }
        self.compact_pending();
        out
    }
}

/// Resamples a whole buffer. Uses the resampler's `process_all`, which trims
/// the filter's startup delay so the output lines up with the input. A failed
/// resampler is an error, not a silently mislabeled buffer.
pub(crate) fn resample_all(
    samples: &[f32],
    src_rate: u32,
    dst_rate: u32,
    channels: usize,
) -> Result<Vec<f32>, String> {
    use rubato::Resampler as _;

    if src_rate == dst_rate || channels == 0 {
        return Ok(samples.to_vec());
    }
    let frames = samples.len() / channels;
    if frames == 0 {
        return Ok(Vec::new());
    }

    let mut inner = rubato::Fft::<f32>::new(
        src_rate as usize,
        dst_rate as usize,
        RESAMPLE_CHUNK.max(frames.min(8192)),
        channels,
        rubato::FixedSync::Input,
    )
    .map_err(|e| format!("Cannot create resampler: {e}"))?;

    let Ok(adapter) =
        rubato::audioadapter_buffers::direct::InterleavedSlice::new(samples, channels, frames)
    else {
        return Err("Cannot resample: invalid interleaved buffer".to_string());
    };

    inner
        .process_all(&adapter, frames, None)
        .map(|resampled| resampled.take_data())
        .map_err(|e| format!("Cannot resample: {e}"))
}

/// A file opened for incremental decoding: one packet at a time, keeping only
/// the decoder state, never the whole file.
pub(crate) struct Stream {
    format: Box<dyn FormatReader>,
    decoder: Box<dyn AudioDecoder>,
    packet_samples: Vec<f32>,
    trim_frames: Option<u64>,
    emitted: u64,
    pub sample_rate: u32,
    pub channels: u16,
    pub delay: u32,
    track_id: u32,
    label: String,
    /// Frame the last seek aimed for; the first packet after the seek tells us
    /// where the container actually landed, which is usually earlier.
    seek_target: Option<u64>,
}

impl Stream {
    pub fn open(path: &str) -> Result<Self, String> {
        let format = open(path)?;
        Self::from_format(format, path, || mp4_priming(path))
    }

    fn open_bytes(data: &[u8]) -> Result<Self, String> {
        let format = probe_bytes(data)?;
        Self::from_format(format, "audio data", || mp4_priming_bytes(data))
    }

    fn from_format(
        format: Box<dyn FormatReader>,
        label: &str,
        priming: impl FnOnce() -> Option<u64>,
    ) -> Result<Self, String> {
        let (sample_rate, channels, n_frames, declared_delay, codec, pre_skip, decoder, track_id) = {
            let track = format
                .default_track(TrackType::Audio)
                .ok_or("No audio track found")?;
            let params = audio_params(track)?;
            let (sample_rate, channels) = track_layout(params, label)?;
            let decoder = codec_registry()
                .make_audio_decoder(params, &AudioDecoderOptions::default())
                .map_err(|e| format!("Unsupported codec: {e}"))?;
            (
                sample_rate,
                channels,
                track.num_frames,
                track.delay,
                params.codec,
                if params.codec == CODEC_ID_OPUS {
                    opus_pre_skip(params)
                } else {
                    None
                },
                decoder,
                track.id,
            )
        };

        let delay = if trims_in_decoder(codec) {
            0
        } else {
            declared_delay
                .or(pre_skip)
                .or_else(|| {
                    // Only AAC/ALAC in MP4/M4A carry priming in the edit list.
                    if matches!(codec, CODEC_ID_AAC | CODEC_ID_ALAC) {
                        priming().map(|frames| frames.min(u32::MAX as u64) as u32)
                    } else {
                        None
                    }
                })
                .unwrap_or(0)
        };
        // n_frames is the playable frame count in 0.6. Ogg includes the delay
        // in it, so the delay is subtracted here rather than the padding.
        let trim_frames = n_frames.map(|total| total.saturating_sub(delay as u64));
        let sample_rate = sample_rate.ok_or("Unknown sample rate")?;

        Ok(Self {
            format,
            decoder,
            packet_samples: Vec::new(),
            trim_frames,
            emitted: 0,
            // AAC has no channel layout in the container; the first packet fills it in.
            sample_rate,
            channels: channels.unwrap_or(0),
            delay,
            track_id,
            label: label.to_string(),
            seek_target: None,
        })
    }

    pub fn delay_frames(&self) -> u32 {
        self.delay
    }

    /// Playable duration from the container header, without a second open.
    pub fn duration_seconds(&self) -> Option<f64> {
        let frames = self.trim_frames?;
        (self.sample_rate > 0).then_some(frames as f64 / self.sample_rate as f64)
    }

    /// Playable source frames from the start of the file to the next frame.
    pub fn emitted_frames(&self) -> u64 {
        self.emitted
    }

    /// Decodes the next packet, applying the encoder delay (`skip`) and
    /// stopping before the trailing padding. `None` means end of file.
    pub fn next_chunk(&mut self, skip: &mut u32) -> Result<Option<Vec<f32>>, String> {
        loop {
            let packet = match self.format.next_packet() {
                Ok(Some(packet)) => packet,
                Ok(None) => return Ok(None),
                Err(SymphoniaError::IoError(e))
                    if e.kind() == std::io::ErrorKind::UnexpectedEof =>
                {
                    return Ok(None)
                }
                Err(SymphoniaError::ResetRequired) => return Ok(None),
                Err(e) => return Err(format!("Read error: {e}")),
            };

            // Containers can carry video, cover art or extra audio tracks;
            // ignore packets that do not belong to the selected audio track.
            if packet.track_id != self.track_id {
                continue;
            }

            // Containers seek to a packet, not to a frame: skip the difference.
            if let Some(target) = self.seek_target.take() {
                let landed = packet.pts.get().max(0) as u64;
                let extra = u32::try_from(target.saturating_sub(landed)).unwrap_or(u32::MAX);
                *skip = skip.saturating_add(extra);
            }

            let decoded = match self.decoder.decode(&packet) {
                Ok(decoded) => decoded,
                Err(SymphoniaError::IoError(e))
                    if e.kind() == std::io::ErrorKind::UnexpectedEof =>
                {
                    return Ok(None)
                }
                Err(e) => return Err(format!("Decode error: {e}")),
            };

            let spec = decoded.spec();
            let (rate, decoded_channels) = validate_decoded_spec(
                spec.rate(),
                spec.channels().count(),
                (self.sample_rate != 0).then_some(self.sample_rate),
                (self.channels != 0).then_some(self.channels),
                &self.label,
            )?;
            if self.sample_rate == 0 {
                self.sample_rate = rate;
            }
            if self.channels == 0 {
                self.channels = decoded_channels;
            }

            decoded.copy_to_vec_interleaved::<f32>(&mut self.packet_samples);

            let channels = self.channels as usize;
            let mut chunk: &[f32] = &self.packet_samples;
            if *skip > 0 {
                let drop = (*skip as usize).saturating_mul(channels).min(chunk.len());
                chunk = &chunk[drop..];
                *skip -= (drop / channels.max(1)) as u32;
            }
            if chunk.is_empty() {
                continue;
            }

            let mut frames = (chunk.len() / channels.max(1)) as u64;
            if let Some(limit) = self.trim_frames {
                let room = limit.saturating_sub(self.emitted);
                frames = frames.min(room);
                if frames == 0 {
                    return Ok(None);
                }
            }
            self.emitted += frames;

            return Ok(Some(chunk[..frames as usize * channels.max(1)].to_vec()));
        }
    }

    /// Seeks. Containers seek to a packet boundary rather than a frame, so the
    /// caller is told how many frames to drop via `skip` on the next packet.
    pub fn seek(&mut self, seconds: f64) -> Result<(), String> {
        let rate = self.sample_rate.max(1) as f64;
        let requested =
            ((seconds.max(0.0) * rate).round() as u64).saturating_add(self.delay as u64);
        let limit = self
            .trim_frames
            .map(|frames| frames.saturating_add(self.delay as u64))
            .unwrap_or(u64::MAX);
        let target = requested.min(limit.saturating_sub(1));

        let track_id = self.track_id;
        self.format
            .seek(
                SeekMode::Accurate,
                SeekTo::Timestamp {
                    ts: Timestamp::try_from(target).map_err(|_| "Seek target out of range")?,
                    track_id,
                },
            )
            .map_err(|e| format!("Seek failed: {e}"))?;

        self.decoder.reset();
        // `emitted` counts real audio frames since the start of the file, so a
        // seek must jump it forward instead of restarting the padding budget.
        self.emitted = target.saturating_sub(self.delay as u64);
        self.packet_samples.clear();
        self.seek_target = Some(target);
        Ok(())
    }
}

#[cfg(test)]
mod opus_fuzz {
    /// Corrupt Opus bytes must return an error, never panic across the FFI.
    #[test]
    fn mutated_opus_does_not_panic() {
        for path in [
            concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/tests/fixtures/tone_opus_stereo.opus"
            ),
            concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/tests/fixtures/tone_opus_stereo.webm"
            ),
        ] {
            let base = std::fs::read(path).unwrap();
            let mut state = 0x1234_5678u64;
            let mut panics = Vec::new();
            for round in 0..300 {
                let mut data = base.clone();
                for _ in 0..8 {
                    state = state
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let idx = (state as usize) % data.len();
                    data[idx] ^= (state >> 33) as u8 | 1;
                }
                let result = std::panic::catch_unwind(|| super::decode_bytes(&data));
                if result.is_err() {
                    panics.push(round);
                }
            }
            assert!(panics.is_empty(), "panics on {path}: {panics:?}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resample_all_keeps_duration() {
        let input: Vec<f32> = (0..48_000)
            .map(|i| ((i as f32) * 0.01).sin() * 0.5)
            .collect();
        let out = resample_all(&input, 48_000, 44_100, 1).unwrap();
        let expected = 44_100;
        assert!(
            (out.len() as i64 - expected).abs() <= 2,
            "resampled length {} should be ~{}",
            out.len(),
            expected
        );
    }

    #[test]
    fn resample_all_is_identity_at_same_rate() {
        let input = vec![0.1f32, 0.2, 0.3];
        assert_eq!(resample_all(&input, 44_100, 44_100, 1).unwrap(), input);
    }

    #[test]
    fn decode_range_at_or_past_the_end_is_empty() {
        let wav = format!("{}/tests/fixtures/tone.wav", env!("CARGO_MANIFEST_DIR"));
        let m4a = format!("{}/tests/fixtures/tone.m4a", env!("CARGO_MANIFEST_DIR"));
        for path in [&wav, &m4a] {
            let info = details(path).unwrap();
            let duration = info.duration_seconds.unwrap();
            for offset in [duration, duration + 0.5, 999.0] {
                let audio = decode_with_options(
                    path,
                    LoadOptions {
                        offset,
                        ..Default::default()
                    },
                )
                .unwrap();
                assert_eq!(
                    (audio.sample_rate, audio.channels),
                    (info.sample_rate, info.channels),
                    "offset {offset} on {path}"
                );
                assert!(audio.samples.is_empty(), "offset {offset} on {path}");
            }
        }
        let resampled = decode_with_options(
            &wav,
            LoadOptions {
                offset: 999.0,
                sample_rate: Some(16_000),
                mono: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!((resampled.sample_rate, resampled.channels), (16_000, 1));
        assert!(resampled.samples.is_empty());
    }

    #[test]
    fn zero_frame_wav_decodes_as_empty_with_its_layout() {
        let bytes =
            crate::writer::wav_bytes(&[], 2, 44_100, crate::writer::Subtype::Pcm16).unwrap();
        let audio = decode_bytes(&bytes).unwrap();
        assert_eq!((audio.sample_rate, audio.channels), (44_100, 2));
        assert!(audio.samples.is_empty());

        let bytes =
            crate::writer::wav_bytes(&[], 1, 8_000, crate::writer::Subtype::Float32).unwrap();
        let audio = decode_bytes(&bytes).unwrap();
        assert_eq!((audio.sample_rate, audio.channels), (8_000, 1));
        assert!(audio.samples.is_empty());
    }

    #[test]
    fn stream_resampler_preserves_duration_at_chunk_boundaries() {
        for (src, dst) in [
            (44_100, 48_000),
            (48_000, 44_100),
            (48_000, 16_000),
            (16_000, 48_000),
            (48_000, 48_000),
        ] {
            for frames in [0usize, 1, 100, 1023, 1024, 1025, 2048, 44_100] {
                for channels in [1usize, 2] {
                    let mut stream = Resampler::new(src, dst, channels);
                    let mut out = stream.process(&vec![0.5; frames * channels]);
                    out.extend(stream.flush());
                    let expected = (frames as u64 * dst as u64).div_ceil(src as u64) as usize;
                    assert_eq!(
                        out.len(),
                        expected * channels,
                        "{frames} frames, {channels} channels, {src} -> {dst}"
                    );
                    assert!(stream.flush().is_empty(), "draining twice repeats audio");
                }
            }
        }
    }

    #[test]
    fn stream_resampler_matches_offline_filter_and_keeps_the_tail() {
        use rubato::Resampler as _;

        for (src, dst) in [(44_100, 48_000), (48_000, 44_100), (48_000, 16_000)] {
            for frames in [1usize, 100, 1024, 2048, 3000] {
                let channels = 2;
                let mut input: Vec<f32> = (0..frames * channels)
                    .map(|i| (i as f32 * 0.037).sin() * 0.25)
                    .collect();
                input[0] = 0.75;
                input[frames * channels - 1] = -0.75;
                let adapter = rubato::audioadapter_buffers::direct::InterleavedSlice::new(
                    &input, channels, frames,
                )
                .unwrap();
                let mut offline = rubato::Fft::<f32>::new(
                    src as usize,
                    dst as usize,
                    RESAMPLE_CHUNK,
                    channels,
                    rubato::FixedSync::Input,
                )
                .unwrap();
                let reference = offline
                    .process_all(&adapter, frames, None)
                    .unwrap()
                    .take_data();
                for chunk_frames in [1usize, 17, 300, 1024, 4096] {
                    let mut stream = Resampler::new(src, dst, channels);
                    let mut out = Vec::new();
                    for chunk in input.chunks(chunk_frames * channels) {
                        out.extend(stream.process(chunk));
                    }
                    out.extend(stream.flush());
                    let expected =
                        (frames as u64 * dst as u64).div_ceil(src as u64) as usize * channels;
                    assert_eq!(out.len(), expected);
                    // process_all rounds its floating-point ratio upward; at
                    // integer boundaries it can return one extra frame.
                    assert!(reference.len() >= out.len());
                    for (actual, expected) in out.iter().zip(&reference) {
                        assert!((actual - expected).abs() < 1e-6, "{src}->{dst}, {frames} frames, chunks of {chunk_frames}: {actual} != {expected}");
                    }
                }
            }
        }
    }

    #[test]
    fn stream_resampler_reset_discards_the_old_filter_tail() {
        let mut stream = Resampler::new(44_100, 48_000, 1);
        stream.process(&vec![0.75; 2048]);
        stream.reset();
        let input = vec![-0.25; 100];
        let mut actual = stream.process(&input);
        actual.extend(stream.flush());
        let mut fresh = Resampler::new(44_100, 48_000, 1);
        let mut expected = fresh.process(&input);
        expected.extend(fresh.flush());
        assert_eq!(actual, expected);
        assert_eq!(actual.len(), 109);
    }

    #[test]
    fn resample_all_suppresses_aliasing_on_downsample() {
        // 20 kHz is above the 12 kHz Nyquist of a 24 kHz output. A bare
        // linear resampler folds it to 4 kHz at full amplitude; a filtered one
        // must push it far down.
        let rate = 48_000;
        let input: Vec<f32> = (0..rate)
            .map(|i| (2.0 * std::f32::consts::PI * 20_000.0 * i as f32 / rate as f32).sin())
            .collect();
        let out = resample_all(&input, rate, 24_000, 1).unwrap();
        let rms = |samples: &[f32]| {
            (samples.iter().map(|s| s * s).sum::<f32>() / samples.len().max(1) as f32).sqrt()
        };
        let before = rms(&input);
        let after = rms(&out);
        assert!(
            after < before * 0.1,
            "alias was not filtered: in {before:.3}, out {after:.3}"
        );
    }

    /// Minimal 16-bit PCM WAV whose header claims `frames` but which carries
    /// only `actual_frames` of audio.
    fn write_truncated_wav(path: &std::path::Path, frames: u32, actual_frames: u32, rate: u32) {
        let (channels, bits) = (1u16, 16u16);
        let block = channels * bits / 8;
        let mut buf = Vec::new();
        buf.extend(b"RIFF");
        buf.extend((36 + frames * block as u32).to_le_bytes());
        buf.extend(b"WAVEfmt ");
        buf.extend(16u32.to_le_bytes());
        buf.extend(1u16.to_le_bytes());
        buf.extend(channels.to_le_bytes());
        buf.extend(rate.to_le_bytes());
        buf.extend((rate * block as u32).to_le_bytes());
        buf.extend(block.to_le_bytes());
        buf.extend(bits.to_le_bytes());
        buf.extend(b"data");
        buf.extend((frames * block as u32).to_le_bytes());
        buf.extend(std::iter::repeat_n(
            0u8,
            actual_frames as usize * block as usize,
        ));
        std::fs::write(path, buf).unwrap();
    }

    #[test]
    fn seek_lands_on_the_requested_frame() {
        // 1 second of a ramp at 16 kHz: sample value encodes its frame number,
        // so an inaccurate seek is visible in the first sample.
        let rate = 16_000u32;
        let frames = rate;
        let path = std::env::temp_dir().join(format!("sound_rs_seek_{}.wav", std::process::id()));
        let mut buf = Vec::new();
        buf.extend(b"RIFF");
        buf.extend((36 + frames * 2).to_le_bytes());
        buf.extend(b"WAVEfmt ");
        buf.extend(16u32.to_le_bytes());
        buf.extend(1u16.to_le_bytes());
        buf.extend(1u16.to_le_bytes());
        buf.extend(rate.to_le_bytes());
        buf.extend((rate * 2).to_le_bytes());
        buf.extend(2u16.to_le_bytes());
        buf.extend(16u16.to_le_bytes());
        buf.extend(b"data");
        buf.extend((frames * 2).to_le_bytes());
        for i in 0..frames {
            buf.extend(((i as i16 - 16384).to_le_bytes()) as [u8; 2]);
        }
        std::fs::write(&path, &buf).unwrap();

        let mut stream = Stream::open(path.to_str().unwrap()).unwrap();
        let mut skip = 0u32;
        stream.seek(0.5).unwrap();
        let chunk = stream
            .next_chunk(&mut skip)
            .unwrap()
            .expect("audio after seek");
        std::fs::remove_file(&path).ok();

        let first = chunk[0] * 32768.0 + 16384.0;
        let expected = 0.5 * rate as f32;
        assert!(
            (first - expected).abs() < 32.0,
            "seek landed at frame {first}, expected ~{expected}"
        );
    }

    #[test]
    fn audio_info_reads_header_without_decoding() {
        let path = std::env::temp_dir().join(format!("sound_rs_info_{}.wav", std::process::id()));
        write_truncated_wav(&path, 44_100 * 2, 100, 44_100);
        let (rate, channels, duration) = info_or_decode(path.to_str().unwrap()).unwrap();
        std::fs::remove_file(&path).ok();
        assert_eq!((rate, channels), (44_100, 1));
        assert!(
            (duration - 2.0).abs() < 0.01,
            "duration came from the header, not the decoded tail: {duration}"
        );
    }

    #[test]
    fn prealloc_is_capped_and_overflow_safe() {
        // 2 hours of 44.1k stereo must not reserve the whole file up front.
        let huge = prealloc_capacity(Some(44_100 * 2 * 7200), Some(2), Some(44_100), None);
        assert_eq!(huge, 44_100 * 2 * 60);
        // A short file gets an exact reservation.
        assert_eq!(
            prealloc_capacity(Some(44_100), Some(2), Some(44_100), None),
            44_100 * 2
        );
        // Unknown metadata reserves nothing rather than guessing.
        assert_eq!(prealloc_capacity(None, Some(2), Some(44_100), None), 0);
        // u64::MAX frames must not wrap on 64-bit or panic.
        assert_eq!(
            prealloc_capacity(Some(u64::MAX), Some(2), Some(44_100), None),
            44_100 * 2 * 60
        );
        // A time limit alone trusts the declared sample rate and channel
        // count, allowing corrupt metadata to reserve terabytes up front.
        assert_eq!(
            prealloc_capacity(Some(u64::MAX), Some(u16::MAX), Some(u32::MAX), None),
            8 * 1024 * 1024
        );

        // A tiny hostile file claiming billions of frames reserves only 64
        // samples per source byte instead of the old 32 MiB ceiling.
        assert_eq!(
            prealloc_capacity(Some(u64::MAX), Some(2), Some(44_100), Some(1024)),
            1024 * 64
        );
        // Even a huge file cannot exceed the absolute decode cap.
        assert_eq!(
            prealloc_capacity(Some(u64::MAX), Some(2), Some(44_100), Some(u64::MAX)),
            MAX_DECODE_SAMPLES
        );
        // A real 10-minute stereo WAV reserves its exact final length once,
        // beyond the old one-minute / 8 Mi-sample ceilings.
        let frames_10m = 48_000u64 * 60 * 10;
        let samples_10m = frames_10m * 2;
        let wav_bytes = samples_10m * 2 + 44;
        assert_eq!(
            prealloc_capacity(Some(frames_10m), Some(2), Some(48_000), Some(wav_bytes)),
            samples_10m as usize
        );
        // A large file with a small declared frame count reserves only the
        // declared decoded length, not the byte-scaled ceiling.
        assert_eq!(
            prealloc_capacity(Some(48_000), Some(2), Some(48_000), Some(100 * 1024 * 1024)),
            48_000 * 2
        );
    }

    #[test]
    fn append_skipping_drops_leading_frames_across_chunks() {
        let mut out = Vec::new();
        let mut skip = append_skipping(&mut out, &[1.0, 2.0], 3);
        assert_eq!(skip, 1, "two of three samples consumed");
        assert!(out.is_empty());

        skip = append_skipping(&mut out, &[3.0, 4.0, 5.0, 6.0], skip);
        assert_eq!(skip, 0);
        assert_eq!(out, vec![4.0, 5.0, 6.0], "only the delay is dropped");

        // A delay longer than the file leaves nothing rather than wrapping.
        assert_eq!(append_skipping(&mut out, &[7.0], 5), 4);
    }

    #[test]
    fn mp4_edit_list_priming_is_read() {
        fn boxed(kind: &[u8; 4], body: &[u8]) -> Vec<u8> {
            let mut out = Vec::new();
            out.extend(((8 + body.len()) as u32).to_be_bytes());
            out.extend(kind);
            out.extend(body);
            out
        }

        let mut hdlr = vec![0u8; 4]; // version + flags
        hdlr.extend([0u8; 4]); // predefined
        hdlr.extend(b"soun");
        hdlr.extend([0u8; 12]);

        let mut elst = vec![0u8; 4]; // version 0 + flags
        elst.extend(1u32.to_be_bytes()); // one entry
        elst.extend(2_646_000u32.to_be_bytes()); // segment_duration
        elst.extend(1024u32.to_be_bytes()); // media_time = priming
        elst.extend(0x0001_0000u32.to_be_bytes()); // media_rate

        let mut trak = boxed(b"mdia", &boxed(b"hdlr", &hdlr));
        trak.extend(boxed(b"edts", &boxed(b"elst", &elst)));
        let mut file = boxed(b"ftyp", b"isomisom00");
        file.extend(boxed(b"moov", &boxed(b"trak", &trak)));

        let path = std::env::temp_dir().join(format!("sound_rs_{}.m4a", std::process::id()));
        std::fs::write(&path, &file).unwrap();
        let priming = mp4_priming(path.to_str().unwrap());
        std::fs::remove_file(&path).ok();

        assert_eq!(priming, Some(1024));
    }

    #[test]
    fn mp4_priming_reads_bytes() {
        let Ok(data) = std::fs::read("tests/fixtures/tone.m4a") else {
            return;
        };
        assert_eq!(mp4_priming_bytes(&data), Some(1024));
        let audio = decode_bytes(&data).expect("m4a decodes from bytes");
        assert_eq!(
            audio.samples.len(),
            11264 * 2,
            "bytes decode must trim AAC priming like the file path"
        );
    }

    #[test]
    fn mp4_priming_is_none_for_junk() {
        let path = std::env::temp_dir().join(format!("sound_rs_junk_{}.m4a", std::process::id()));
        std::fs::write(&path, b"not an mp4 file at all").unwrap();
        let priming = mp4_priming(path.to_str().unwrap());
        // A moov box behind a non-ftyp first box is not an MP4 file.
        let mut deceptive = Vec::new();
        deceptive.extend(8u32.to_be_bytes());
        deceptive.extend(b"free");
        deceptive.extend(16u32.to_be_bytes());
        deceptive.extend(b"moov");
        deceptive.extend([0u8; 8]);
        std::fs::write(&path, &deceptive).unwrap();
        let deceptive_priming = mp4_priming(path.to_str().unwrap());
        std::fs::remove_file(&path).ok();
        assert_eq!(priming, None);
        assert_eq!(deceptive_priming, None);
        assert_eq!(mp4_priming("/nonexistent"), None);
    }

    #[test]
    fn probe_info_rejects_zero_rate_and_channel_headers() {
        fn crafted_wav(rate: u32, channels: u16) -> Vec<u8> {
            let mut buf = Vec::new();
            buf.extend(b"RIFF");
            buf.extend(36u32.to_le_bytes());
            buf.extend(b"WAVEfmt ");
            buf.extend(16u32.to_le_bytes());
            buf.extend(1u16.to_le_bytes());
            buf.extend(channels.to_le_bytes());
            buf.extend(rate.to_le_bytes());
            buf.extend(rate.to_le_bytes());
            buf.extend(2u16.to_le_bytes());
            buf.extend(16u16.to_le_bytes());
            buf.extend(b"data");
            buf.extend(0u32.to_le_bytes());
            buf
        }

        let path =
            std::env::temp_dir().join(format!("sound_rs_zero_rate_{}.wav", std::process::id()));
        std::fs::write(&path, crafted_wav(0, 1)).unwrap();
        let path_str = path.to_str().unwrap().to_string();
        let Err(rate_err) = probe_info(&path_str) else {
            panic!("0 Hz header accepted by probe_info");
        };
        let Err(details_err) = details(&path_str) else {
            panic!("0 Hz header accepted by details");
        };
        let Err(duration_err) = duration_seconds(&path_str) else {
            panic!("0 Hz header accepted by duration_seconds");
        };
        let Err(info_err) = info_or_decode(&path_str) else {
            panic!("0 Hz header accepted by info_or_decode");
        };

        std::fs::write(&path, crafted_wav(44_100, 0)).unwrap();
        let Err(channel_err) = probe_info(&path_str) else {
            panic!("0-channel header accepted by probe_info");
        };
        std::fs::remove_file(&path).ok();

        assert!(rate_err.contains("sample rate"), "{rate_err}");
        assert!(details_err.contains("sample rate"), "{details_err}");
        assert!(duration_err.contains("sample rate"), "{duration_err}");
        assert!(info_err.contains("sample rate"), "{info_err}");
        assert!(channel_err.contains("channel"), "{channel_err}");
    }

    #[test]
    fn convert_channels_fast_paths_match_general_behavior() {
        let stereo: Vec<f32> = (0..2048 * 2)
            .map(|i| ((i * 7) as f32 * 0.13).sin() * 0.5)
            .collect();
        let mono = convert_channels(&stereo, 2, 1);
        assert_eq!(mono.len(), 2048);
        for (i, out) in mono.iter().enumerate() {
            let expected = (stereo[2 * i] + stereo[2 * i + 1]) * 0.5;
            assert_eq!(*out, expected, "frame {i}");
        }
        // A trailing partial frame is ignored, matching the general `len / src` rule.
        assert_eq!(convert_channels(&[0.5, -0.25, 9.0], 2, 1), vec![0.125]);

        let mono_src: Vec<f32> = (0..2048).map(|i| (i as f32 * 0.01).sin()).collect();
        let stereo_out = convert_channels(&mono_src, 1, 2);
        assert_eq!(stereo_out.len(), mono_src.len() * 2);
        for (i, &sample) in mono_src.iter().enumerate() {
            assert_eq!(
                &stereo_out[2 * i..2 * i + 2],
                &[sample, sample],
                "frame {i}"
            );
        }
    }

    #[test]
    fn direct_decode_matches_bytes_for_file_formats() {
        for name in [
            "tone.wav",
            "tone.flac",
            "tone.mp3",
            "tone.m4a",
            "tone_alac.m4a",
            "tone_opus_stereo.opus",
            "tone_opus_stereo.webm",
        ] {
            let path = format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"));
            let Ok(bytes) = std::fs::read(&path) else {
                continue;
            };
            let from_file = decode(&path).unwrap_or_else(|e| panic!("{name}: {e}"));
            let from_bytes = decode_bytes(&bytes).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(
                (from_bytes.sample_rate, from_bytes.channels),
                (from_file.sample_rate, from_file.channels),
                "{name}"
            );
            assert_eq!(from_bytes.samples, from_file.samples, "{name}");
        }
    }

    #[test]
    fn mp4_children_reject_extended_sizes_larger_than_the_remaining_buffer() {
        let mut bytes = Vec::new();
        bytes.extend(8u32.to_be_bytes());
        bytes.extend(b"free");
        bytes.extend(1u32.to_be_bytes());
        bytes.extend(b"moov");
        bytes.extend(u64::MAX.to_be_bytes());
        let children = mp4_children(&bytes);
        assert_eq!(children.len(), 1);
        assert_eq!(children[0], (b"free", &[][..]));
        assert_eq!(mp4_priming_bytes(&bytes), None);
    }

    #[test]
    fn mp4_file_scan_rejects_extended_size_overflow() {
        let mut bytes = Vec::new();
        bytes.extend(8u32.to_be_bytes());
        bytes.extend(b"ftyp");
        bytes.extend(1u32.to_be_bytes());
        bytes.extend(b"free");
        bytes.extend(u64::MAX.to_be_bytes());
        let path =
            std::env::temp_dir().join(format!("sound_rs_extended_size_{}.m4a", std::process::id()));
        std::fs::write(&path, bytes).unwrap();
        let result = std::panic::catch_unwind(|| mp4_priming(path.to_str().unwrap()));
        std::fs::remove_file(path).ok();
        assert_eq!(result.unwrap(), None);
    }

    #[test]
    fn mp4_children_validate_box_boundaries() {
        for size in [2u64, 8, 15, 17, u64::MAX] {
            let mut bytes = Vec::new();
            bytes.extend(1u32.to_be_bytes());
            bytes.extend(b"moov");
            bytes.extend(size.to_be_bytes());
            assert!(mp4_children(&bytes).is_empty(), "invalid size {size}");
        }
        let mut valid = Vec::new();
        valid.extend(1u32.to_be_bytes());
        valid.extend(b"free");
        valid.extend(16u64.to_be_bytes());
        valid.extend(0u32.to_be_bytes());
        valid.extend(b"moov");
        valid.extend(b"payload");
        assert_eq!(
            mp4_children(&valid),
            vec![(b"free", &[][..]), (b"moov", &b"payload"[..])]
        );
        assert!(mp4_children(&valid[..15]).is_empty());
    }

    #[test]
    fn convert_mono_to_stereo_duplicates() {
        assert_eq!(
            convert_channels(&[0.5, -0.5], 1, 2),
            vec![0.5, 0.5, -0.5, -0.5]
        );
    }

    #[test]
    fn convert_stereo_to_mono_averages() {
        assert_eq!(
            convert_channels(&[1.0, 0.0, -1.0, -1.0], 2, 1),
            vec![0.5, -1.0]
        );
    }

    #[test]
    fn convert_keeps_frame_count() {
        for (src, dst) in [(1u16, 2u16), (2, 1), (6, 2), (2, 6)] {
            let input: Vec<f32> = (0..src as usize * 10).map(|i| i as f32).collect();
            let out = convert_channels(&input, src, dst);
            assert_eq!(out.len(), dst as usize * 10, "{src}->{dst}");
        }
    }

    #[test]
    fn decoded_spec_rejects_invalid_values_and_midstream_changes() {
        assert!(validate_decoded_spec(0, 2, None, None, "test")
            .unwrap_err()
            .contains("sample rate"));
        assert!(validate_decoded_spec(44_100, 0, None, None, "test")
            .unwrap_err()
            .contains("channel layout"));
        assert!(
            validate_decoded_spec(44_100, u16::MAX as usize + 1, None, None, "test")
                .unwrap_err()
                .contains("Unsupported channel layout")
        );
        let changed_rate =
            validate_decoded_spec(48_000, 2, Some(44_100), Some(2), "test").unwrap_err();
        assert!(changed_rate.contains("Sample rate changed mid-stream"));
        let changed_channels =
            validate_decoded_spec(44_100, 1, Some(44_100), Some(2), "test").unwrap_err();
        assert!(changed_channels.contains("Channel count changed mid-stream"));
        assert_eq!(
            validate_decoded_spec(44_100, 2, None, None, "test").unwrap(),
            (44_100, 2)
        );
        assert_eq!(
            validate_decoded_spec(44_100, 2, Some(44_100), Some(2), "test").unwrap(),
            (44_100, 2)
        );

        let mut params = AudioCodecParameters::new();
        params.sample_rate = Some(0);
        assert!(track_layout(&params, "test")
            .unwrap_err()
            .contains("sample rate"));
        let mut params = AudioCodecParameters::new();
        params.channels = Some(symphonia::core::audio::Channels::None);
        assert!(track_layout(&params, "test")
            .unwrap_err()
            .contains("channel layout"));
    }

    #[test]
    fn reserve_decoded_samples_enforces_limit_and_reports_alloc_failure() {
        let mut samples = vec![0.0f32; 4];
        let err = reserve_decoded_samples(&mut samples, 7, 10, "test").unwrap_err();
        assert!(err.starts_with("Cannot allocate "), "{err}");
        assert_eq!(samples.len(), 4, "rejected reservation must not resize");

        reserve_decoded_samples(&mut samples, 6, 10, "test").unwrap();
        assert!(samples.capacity() >= 10);

        let mut empty: Vec<f32> = Vec::new();
        let err = reserve_decoded_samples(&mut empty, usize::MAX, usize::MAX, "test").unwrap_err();
        assert!(err.starts_with("Cannot allocate "), "{err}");
    }

    #[test]
    fn stream_duration_matches_header_probe() {
        for name in ["tone.wav", "tone.flac", "tone.mp3", "tone.m4a"] {
            let path = format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"));
            if !Path::new(&path).exists() {
                continue;
            }
            let stream = Stream::open(&path).unwrap();
            let expected = duration_seconds(&path).unwrap();
            let actual = stream.duration_seconds();
            match (actual, expected) {
                (Some(actual), Some(expected)) => assert!(
                    (actual - expected).abs() < 1e-12,
                    "{name}: stream reported {actual}, probe {expected}"
                ),
                (actual, expected) => assert_eq!(actual, expected, "{name}"),
            }
        }
    }

    #[test]
    fn decode_bytes_with_options_matches_file_path() {
        for name in ["tone.wav", "tone.m4a"] {
            let path = format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"));
            let Ok(data) = std::fs::read(&path) else {
                continue;
            };
            let cases = [
                LoadOptions::default(),
                LoadOptions {
                    sample_rate: Some(16_000),
                    ..Default::default()
                },
                LoadOptions {
                    mono: true,
                    ..Default::default()
                },
                LoadOptions {
                    offset: 0.1,
                    ..Default::default()
                },
                LoadOptions {
                    offset: 0.05,
                    duration: Some(0.1),
                    sample_rate: Some(16_000),
                    mono: true,
                },
                LoadOptions {
                    offset: 999.0,
                    ..Default::default()
                },
            ];
            for (index, options) in cases.into_iter().enumerate() {
                let from_file = decode_with_options(&path, options).unwrap();
                let from_bytes = decode_bytes_with_options(&data, options).unwrap();
                assert_eq!(
                    (from_bytes.sample_rate, from_bytes.channels),
                    (from_file.sample_rate, from_file.channels),
                    "{name} case {index}"
                );
                assert_eq!(
                    from_bytes.samples.len(),
                    from_file.samples.len(),
                    "{name} case {index}"
                );
                assert!(
                    from_bytes.samples == from_file.samples,
                    "{name} case {index}: bytes and file samples differ"
                );
            }
        }
    }

    #[test]
    fn resampler_cursor_matches_chunked_processing_and_compacts() {
        let channels = 2;
        let frames = 200_000usize;
        let input: Vec<f32> = (0..frames * channels)
            .map(|i| (i as f32 * 0.001).sin() * 0.2)
            .collect();

        let mut bulk = Resampler::new(44_100, 48_000, channels);
        let mut bulk_out = bulk.process(&input);
        assert_eq!(
            bulk.pending_offset, 0,
            "consumed prefix should be compacted after process"
        );
        assert!(
            bulk.pending.len() < RESAMPLE_CHUNK * channels * 2,
            "stale pending prefix was not compacted: {} samples",
            bulk.pending.len()
        );
        bulk_out.extend(bulk.flush());
        assert!(bulk.pending.is_empty());
        assert_eq!(bulk.pending_offset, 0);
        let expected_frames = (frames as u64 * 48_000).div_ceil(44_100) as usize;
        assert_eq!(bulk_out.len(), expected_frames * channels);

        let mut chunked = Resampler::new(44_100, 48_000, channels);
        let mut chunked_out = Vec::new();
        for chunk in input.chunks(333 * channels) {
            chunked_out.extend(chunked.process(chunk));
        }
        chunked_out.extend(chunked.flush());
        assert_eq!(bulk_out, chunked_out);

        bulk.process(&input[..10 * channels]);
        bulk.reset();
        assert!(bulk.pending.is_empty());
        assert_eq!(bulk.pending_offset, 0);
        let sample = vec![0.25f32; 2048 * channels];
        let mut fresh = Resampler::new(44_100, 48_000, channels);
        assert_eq!(bulk.process(&sample), fresh.process(&sample));
        assert_eq!(bulk.flush(), fresh.flush());
    }

    struct ForeignTrackInjector {
        inner: Box<dyn FormatReader>,
        format_info: symphonia::core::formats::FormatInfo,
        media_info: symphonia::core::formats::MediaInfo,
        tracks: Vec<Track>,
        metadata: symphonia::core::meta::MetadataLog,
        foreign_track_id: u32,
        foreign_next: bool,
    }

    impl ForeignTrackInjector {
        fn new(format: Box<dyn FormatReader>) -> Self {
            let foreign_track_id = format
                .default_track(TrackType::Audio)
                .map(|track| track.id.wrapping_add(1))
                .unwrap_or(1);
            Self {
                format_info: *format.format_info(),
                media_info: *format.media_info(),
                tracks: format.tracks().to_vec(),
                metadata: Default::default(),
                foreign_track_id,
                foreign_next: true,
                inner: format,
            }
        }
    }

    impl FormatReader for ForeignTrackInjector {
        fn format_info(&self) -> &symphonia::core::formats::FormatInfo {
            &self.format_info
        }

        fn media_info(&self) -> &symphonia::core::formats::MediaInfo {
            &self.media_info
        }

        fn metadata(&mut self) -> symphonia::core::meta::Metadata<'_> {
            self.metadata.metadata()
        }

        fn seek(
            &mut self,
            mode: SeekMode,
            to: SeekTo,
        ) -> Result<symphonia::core::formats::SeekedTo, SymphoniaError> {
            self.inner.seek(mode, to)
        }

        fn tracks(&self) -> &[Track] {
            &self.tracks
        }

        fn next_packet(
            &mut self,
        ) -> Result<Option<symphonia::core::packet::Packet>, SymphoniaError> {
            if self.foreign_next {
                self.foreign_next = false;
                return Ok(Some(symphonia::core::packet::Packet::new(
                    self.foreign_track_id,
                    Timestamp::new(0),
                    symphonia::core::units::Duration::new(1),
                    vec![0xFFu8; 7],
                )));
            }
            match self.inner.next_packet()? {
                Some(packet) => {
                    self.foreign_next = true;
                    Ok(Some(packet))
                }
                None => Ok(None),
            }
        }

        fn into_inner<'s>(self: Box<Self>) -> MediaSourceStream<'s>
        where
            Self: 's,
        {
            let this = *self;
            this.inner.into_inner()
        }
    }

    #[test]
    fn decode_paths_skip_packets_from_other_tracks() {
        let path = format!("{}/tests/fixtures/tone.wav", env!("CARGO_MANIFEST_DIR"));
        let baseline = decode(&path).unwrap();

        let format = Box::new(ForeignTrackInjector::new(open(&path).unwrap()));
        let decoded = decode_format(format, || None, None, "wrapped").unwrap();
        assert_eq!(
            (decoded.sample_rate, decoded.channels),
            (baseline.sample_rate, baseline.channels)
        );
        assert_eq!(decoded.samples, baseline.samples);

        let format = Box::new(ForeignTrackInjector::new(open(&path).unwrap()));
        let mut stream = Stream::from_format(format, "wrapped", || None).unwrap();
        let mut skip = stream.delay_frames();
        let mut streamed = Vec::new();
        while let Some(chunk) = stream.next_chunk(&mut skip).unwrap() {
            streamed.extend(chunk);
        }
        assert_eq!(streamed, baseline.samples);

        let format = Box::new(ForeignTrackInjector::new(open(&path).unwrap()));
        let (rate, channels) = sniff_spec_format(format, "wrapped").unwrap();
        assert_eq!((rate, channels), (baseline.sample_rate, baseline.channels));
    }
}

#[cfg(test)]
mod fuzz_tests {
    use super::*;

    /// Deterministic xorshift so a failing case is reproducible from the seed.
    fn next(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    fn mutate(input: &[u8], seed: u64) -> Vec<u8> {
        let mut state = seed | 1;
        let mut data = input.to_vec();
        if data.is_empty() {
            return data;
        }
        let flips = 1 + (next(&mut state) % 8) as usize;
        for _ in 0..flips {
            let index = (next(&mut state) as usize) % data.len();
            data[index] ^= (next(&mut state) & 0xff) as u8;
        }
        match next(&mut state) % 4 {
            0 => data.truncate(data.len() / 2),
            1 => data.truncate((next(&mut state) as usize) % data.len() + 1),
            2 => {
                let extra = (next(&mut state) % 512) as usize;
                data.extend(std::iter::repeat_n(0u8, extra));
            }
            _ => {}
        }
        data
    }

    /// A corrupt file must produce an error value, never a panic. Panics in a
    /// test are failures, which is exactly the signal we want.
    #[test]
    fn mutated_fixtures_do_not_panic() {
        let fixtures = [
            "tests/fixtures/tone.wav",
            "tests/fixtures/tone.flac",
            "tests/fixtures/tone.mp3",
            "tests/fixtures/tone.m4a",
            "tests/fixtures/six.wav",
        ];
        let mut errors = 0;
        let mut ok = 0;
        for path in fixtures {
            let Ok(bytes) = std::fs::read(path) else {
                continue; // fixtures missing outside a full checkout
            };
            for seed in 1..200u64 {
                match decode_bytes(&mutate(&bytes, seed)) {
                    Ok(audio) => {
                        ok += 1;
                        assert!(audio.channels > 0, "{path} seed {seed}: zero channels");
                        assert!(
                            audio.samples.iter().all(|s| s.is_finite()),
                            "{path} seed {seed}: non-finite sample"
                        );
                    }
                    Err(message) => {
                        errors += 1;
                        assert!(!message.is_empty());
                    }
                }
            }
        }
        let total = ok + errors;
        assert!(total > 0, "no fixture was found to fuzz");
        assert!(
            errors > 0,
            "mutation never produced an error, fuzz is not biting"
        );
    }

    #[test]
    fn garbage_does_not_panic() {
        for seed in 0..64u64 {
            let mut state = seed | 1;
            let length = (next(&mut state) % 2048) as usize;
            let data: Vec<u8> = (0..length)
                .map(|_| (next(&mut state) & 0xff) as u8)
                .collect();
            assert!(
                decode_bytes(&data).is_err(),
                "random bytes decoded successfully"
            );
        }
        for data in [
            &b""[..],
            b"RIFF",
            b"fLaC",
            b"ID3",
            b"\x00".repeat(4096).as_slice(),
        ] {
            assert!(decode_bytes(data).is_err());
        }
    }
}

#[cfg(test)]
mod property_tests {
    use super::*;
    use proptest::prelude::*;

    fn rate_strategy() -> impl Strategy<Value = u32> {
        prop::sample::select(vec![
            8_000u32, 16_000, 22_050, 32_000, 44_100, 48_000, 96_000,
        ])
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(64))]

        #[test]
        fn resample_length_is_proportional(
            frames in 1usize..5_000,
            channels in 1usize..=2,
            src in rate_strategy(),
            dst in rate_strategy(),
        ) {
            let input = vec![0.0f32; frames * channels];
            let out = resample_all(&input, src, dst, channels).unwrap();
            let expected = frames as f64 * dst as f64 / src as f64;
            let actual = (out.len() / channels) as f64;
            prop_assert!(
                (actual - expected).abs() <= 1.0,
                "{} frames at {} Hz -> {} frames at {} Hz, expected ~{}",
                frames, src, actual, dst, expected
            );
        }

        #[test]
        fn streaming_resample_length_is_independent_of_packet_size(
            frames in 1usize..5_000,
            channels in 1usize..=2,
            packet_frames in 1usize..2_048,
            src in rate_strategy(),
            dst in rate_strategy(),
        ) {
            let input = vec![0.25f32; frames * channels];
            let mut resampler = Resampler::new(src, dst, channels);
            let mut output = Vec::new();
            for packet in input.chunks(packet_frames * channels) {
                output.extend(resampler.process(packet));
            }
            output.extend(resampler.flush());
            let expected = (frames as u64 * dst as u64).div_ceil(src as u64) as usize;
            prop_assert_eq!(output.len(), expected * channels);
            prop_assert!(output.iter().all(|sample| sample.is_finite()));
            prop_assert!(resampler.flush().is_empty());
        }

        #[test]
        fn resample_keeps_dc_and_stays_finite(
            frames in 1usize..2_000,
            channels in 1usize..=2,
            src in rate_strategy(),
            dst in rate_strategy(),
            level in -1.0f32..1.0,
        ) {
            let input = vec![level; frames * channels];
            let out = resample_all(&input, src, dst, channels).unwrap();
            prop_assert!(out.iter().all(|s| s.is_finite()));

            // A band-limited resampler rings at a hard edge (an abrupt DC step),
            // so the edge samples are allowed to overshoot; the bound only
            // catches runaway gain. Steady state must reproduce the level.
            let peak = out.iter().fold(0.0f32, |acc, s| acc.max(s.abs()));
            prop_assert!(
                peak <= level.abs() * 1.6 + 0.05,
                "runaway gain {} for level {}",
                peak,
                level
            );

            let edge = (64 * channels).min(out.len() / 2);
            let steady = &out[edge..out.len() - edge];
            if steady.len() > 8 {
                let mean = steady.iter().sum::<f32>() / steady.len() as f32;
                prop_assert!(
                    (mean - level).abs() < 0.01,
                    "steady-state DC shifted: {} vs {}",
                    mean,
                    level
                );
            }
        }

        #[test]
        fn channel_conversion_keeps_frame_count(
            frames in 1usize..2_000,
            src in 1u16..=6,
            dst in 1u16..=6,
        ) {
            let input = vec![0.25f32; frames * src as usize];
            let out = convert_channels(&input, src, dst);
            prop_assert_eq!(out.len(), frames * dst as usize);
            prop_assert!(out.iter().all(|s| s.is_finite()));
        }

        #[test]
        fn mono_fold_cancels_opposite_channels(gain in 0.0f32..1.0) {
            let input = vec![gain, -gain];
            let out = convert_channels(&input, 2, 1);
            prop_assert_eq!(out.len(), 1);
            prop_assert!(out[0].abs() < 1e-7, "mono fold of +x/-x was {}", out[0]);
        }
    }
}

#[cfg(test)]
mod seek_midstream_test {
    use super::*;

    #[test]
    fn seek_after_eof_lands_on_target() {
        let path = "tests/fixtures/tone.wav";
        let Ok(mut stream) = Stream::open(path) else {
            return;
        };
        let mut skip = 0u32;
        while stream.next_chunk(&mut skip).unwrap().is_some() {}
        stream.seek(0.1).unwrap();
        let mut skip = 0u32;
        let mut frames = 0usize;
        while let Some(chunk) = stream.next_chunk(&mut skip).unwrap() {
            frames += chunk.len() / stream.channels as usize;
        }
        assert!(
            (frames as i64 - 6615).abs() <= 2,
            "after eof+seek got {frames} frames"
        );
    }

    #[test]
    fn seek_after_reading_frames_lands_on_target() {
        let path = "tests/fixtures/tone.wav";
        let Ok(mut stream) = Stream::open(path) else {
            return;
        };
        let mut skip = 0u32;
        let _ = stream.next_chunk(&mut skip).unwrap();
        stream.seek(0.1).unwrap();
        let mut skip = 0u32;
        let mut frames = 0usize;
        while let Some(chunk) = stream.next_chunk(&mut skip).unwrap() {
            frames += chunk.len() / stream.channels as usize;
        }
        // 0.25 s file, seek to 0.1 s -> ~6615 frames left.
        assert!(
            (frames as i64 - 6615).abs() <= 2,
            "after seek got {frames} frames"
        );
    }
}
