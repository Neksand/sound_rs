//! Writing audio to disk.
//!
//! Pure-Rust encoders for WAV, FLAC and AIFF/AIFF-C: no encoder crates, just
//! headers, bit packing and the sample loops.

use std::io::{Seek, SeekFrom, Write};

/// Output container selected by path extension or explicit CLI/MCP option.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OutputFormat {
    Wav,
    Flac,
    Aiff,
}

impl OutputFormat {
    pub(crate) fn from_path(path: &str) -> Result<Self, String> {
        let extension = std::path::Path::new(path)
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        match extension.as_str() {
            "wav" => Ok(Self::Wav),
            "flac" => Ok(Self::Flac),
            "aif" | "aiff" | "aifc" => Ok(Self::Aiff),
            ext => Err(format!(
                "Unsupported output format '.{ext}'. Use .wav, .flac or .aiff"
            )),
        }
    }

    // Called by the CLI/MCP option wiring and the tests below.
    #[allow(dead_code)]
    pub(crate) fn parse(name: Option<&str>) -> Result<Self, String> {
        let Some(name) = name else {
            return Ok(Self::Wav);
        };
        match name.to_ascii_lowercase().as_str() {
            "wav" => Ok(Self::Wav),
            "flac" => Ok(Self::Flac),
            "aiff" | "aif" => Ok(Self::Aiff),
            other => Err(format!(
                "Unknown output format '{other}'. Use wav, flac or aiff"
            )),
        }
    }

    #[allow(dead_code)]
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Wav => "wav",
            Self::Flac => "flac",
            Self::Aiff => "aiff",
        }
    }
}

/// Sample format written into the WAV `fmt ` chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Subtype {
    Pcm16,
    Pcm24,
    Float32,
}

impl Subtype {
    pub fn parse(name: Option<&str>) -> Result<Self, String> {
        match name.unwrap_or("pcm16") {
            "pcm16" | "int16" => Ok(Self::Pcm16),
            "pcm24" | "int24" => Ok(Self::Pcm24),
            "float32" | "f32" => Ok(Self::Float32),
            other => Err(format!(
                "Unknown subtype '{other}'. Use pcm16, pcm24 or float32"
            )),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Pcm16 => "pcm16",
            Self::Pcm24 => "pcm24",
            Self::Float32 => "float32",
        }
    }

    fn bits(self) -> u16 {
        match self {
            Self::Pcm16 => 16,
            Self::Pcm24 => 24,
            Self::Float32 => 32,
        }
    }

    fn format_tag(self) -> u16 {
        // 3 = IEEE float, 1 = integer PCM.
        match self {
            Self::Float32 => 3,
            _ => 1,
        }
    }
}

fn encode_pcm16(samples: &[f32], out: &mut Vec<u8>) {
    let start = out.len();
    out.resize(start + samples.len() * 2, 0);
    let (slots, _) = out[start..].as_chunks_mut::<2>();
    for (sample, dst) in samples.iter().zip(slots) {
        let clamped = sample.clamp(-1.0, 1.0);
        let value = (clamped * i16::MAX as f32).round() as i16;
        *dst = value.to_le_bytes();
    }
}

fn encode_pcm24(samples: &[f32], out: &mut Vec<u8>) {
    let start = out.len();
    out.resize(start + samples.len() * 3, 0);
    let (slots, _) = out[start..].as_chunks_mut::<3>();
    for (sample, dst) in samples.iter().zip(slots) {
        let clamped = sample.clamp(-1.0, 1.0);
        let value = (clamped * 8_388_607.0).round() as i32;
        let bytes = value.to_le_bytes();
        dst.copy_from_slice(&bytes[..3]);
    }
}

fn encode_float32(samples: &[f32], out: &mut Vec<u8>) {
    let start = out.len();
    out.resize(start + samples.len() * 4, 0);
    let (slots, _) = out[start..].as_chunks_mut::<4>();
    for (sample, dst) in samples.iter().zip(slots) {
        let clamped = sample.clamp(-1.0, 1.0);
        *dst = clamped.to_le_bytes();
    }
}

fn encode(samples: &[f32], subtype: Subtype, out: &mut Vec<u8>) {
    match subtype {
        Subtype::Pcm16 => encode_pcm16(samples, out),
        Subtype::Pcm24 => encode_pcm24(samples, out),
        Subtype::Float32 => encode_float32(samples, out),
    }
}

/// Chunked so the compiler can vectorize the finiteness scan on large buffers.
fn all_finite(samples: &[f32]) -> bool {
    let (chunks, remainder) = samples.as_chunks::<64>();
    chunks
        .iter()
        .all(|chunk| chunk.iter().all(|sample| sample.is_finite()))
        && remainder.iter().all(|sample| sample.is_finite())
}

const ENCODE_CHUNK: usize = 64 * 1024;

#[derive(Debug)]
pub(crate) enum WriteError {
    Usage(String),
    Io(String),
}

impl WriteError {
    pub fn code(&self) -> &'static str {
        match self {
            Self::Usage(_) => "usage",
            Self::Io(_) => "io",
        }
    }
}

impl std::fmt::Display for WriteError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Usage(message) | Self::Io(message) => f.write_str(message),
        }
    }
}

struct WavLayout {
    block_align: u16,
    byte_rate: u32,
    data_len: u32,
    riff_len: u32,
    padding: u32,
}

fn wav_header(layout: &WavLayout, channels: u16, rate: u32, subtype: Subtype) -> Vec<u8> {
    let mut header = Vec::with_capacity(44);
    header.extend_from_slice(b"RIFF");
    header.extend_from_slice(&layout.riff_len.to_le_bytes());
    header.extend_from_slice(b"WAVE");
    header.extend_from_slice(b"fmt ");
    header.extend_from_slice(&16u32.to_le_bytes());
    header.extend_from_slice(&subtype.format_tag().to_le_bytes());
    header.extend_from_slice(&channels.to_le_bytes());
    header.extend_from_slice(&rate.to_le_bytes());
    header.extend_from_slice(&layout.byte_rate.to_le_bytes());
    header.extend_from_slice(&layout.block_align.to_le_bytes());
    header.extend_from_slice(&subtype.bits().to_le_bytes());
    header.extend_from_slice(b"data");
    header.extend_from_slice(&layout.data_len.to_le_bytes());
    header
}

// Keep header arithmetic independent of sample storage so size limits can be
// checked before allocating, including files near RIFF's 4 GiB boundary.
fn wav_layout(
    sample_count: usize,
    channels: u16,
    rate: u32,
    subtype: Subtype,
) -> Result<WavLayout, String> {
    if rate == 0 {
        return Err("sample_rate must be positive".to_string());
    }
    if channels == 0 {
        return Err("channels must be positive".to_string());
    }
    if !sample_count.is_multiple_of(channels as usize) {
        return Err("Audio must contain a whole number of interleaved frames".to_string());
    }
    let sample_bytes = subtype.bits() / 8;
    let block_align = channels
        .checked_mul(sample_bytes)
        .ok_or("Channel layout exceeds WAV's 16-bit block alignment limit")?;
    let byte_rate = rate
        .checked_mul(block_align as u32)
        .ok_or("Sample rate and channel layout exceed WAV's 32-bit byte rate limit")?;
    let data_len = sample_count
        .checked_mul(sample_bytes as usize)
        .and_then(|bytes| u32::try_from(bytes).ok())
        .ok_or("Audio exceeds WAV's 32-bit RIFF size limit")?;
    let padding = data_len % 2;
    let riff_len = 36u32
        .checked_add(data_len)
        .and_then(|size| size.checked_add(padding))
        .ok_or("Audio exceeds WAV's 32-bit RIFF size limit")?;
    Ok(WavLayout {
        block_align,
        byte_rate,
        data_len,
        riff_len,
        padding,
    })
}

/// Builds a complete WAV file in memory.
pub(crate) fn wav_bytes(
    samples: &[f32],
    channels: u16,
    rate: u32,
    subtype: Subtype,
) -> Result<Vec<u8>, String> {
    let layout = wav_layout(samples.len(), channels, rate, subtype)?;
    if !all_finite(samples) {
        return Err("Audio samples must be finite (no NaN or infinity)".to_string());
    }

    let capacity = usize::try_from(u64::from(layout.riff_len) + 8)
        .map_err(|_| "WAV file is too large for this platform")?;
    let mut out = Vec::new();
    out.try_reserve_exact(capacity)
        .map_err(|e| format!("Cannot allocate WAV buffer: {e}"))?;
    out.extend_from_slice(&wav_header(&layout, channels, rate, subtype));
    encode(samples, subtype, &mut out);
    // RIFF chunks are word-aligned.
    if layout.padding != 0 {
        out.push(0);
    }
    Ok(out)
}

/// Validates stream header parameters without touching a file.
pub(crate) fn validate_stream(channels: u16, rate: u32, subtype: Subtype) -> Result<(), String> {
    wav_layout(0, channels, rate, subtype).map(|_| ())
}

/// Validates that `samples` interleaved samples fit the classic RIFF header.
pub(crate) fn validate_size(
    samples: usize,
    channels: u16,
    rate: u32,
    subtype: Subtype,
) -> Result<(), String> {
    wav_layout(samples, channels, rate, subtype).map(|_| ())
}

/// Incremental WAV encoder over any seekable writer. The header starts with
/// zero sizes and is rewritten by `finalize`; only a small encode buffer is
/// held in memory, independent of the number of frames written.
pub(crate) struct WavStream<W: Write + Seek> {
    inner: W,
    channels: u16,
    rate: u32,
    subtype: Subtype,
    samples_written: u64,
    finalized: bool,
    encode_buf: Vec<u8>,
}

impl<W: Write + Seek> WavStream<W> {
    pub(crate) fn new(
        mut inner: W,
        channels: u16,
        rate: u32,
        subtype: Subtype,
    ) -> Result<Self, WriteError> {
        let layout = wav_layout(0, channels, rate, subtype).map_err(WriteError::Usage)?;
        let header = wav_header(&layout, channels, rate, subtype);
        inner
            .write_all(&header)
            .map_err(|e| WriteError::Io(format!("Cannot write WAV header: {e}")))?;
        inner
            .flush()
            .map_err(|e| WriteError::Io(format!("Cannot flush WAV header: {e}")))?;
        Ok(Self {
            inner,
            channels,
            rate,
            subtype,
            samples_written: 0,
            finalized: false,
            encode_buf: Vec::with_capacity(ENCODE_CHUNK),
        })
    }

    pub(crate) fn frames(&self) -> u64 {
        self.samples_written / self.channels.max(1) as u64
    }

    #[cfg(test)]
    pub(crate) fn is_finalized(&self) -> bool {
        self.finalized
    }

    /// Appends complete interleaved frames. Validates all samples and the RIFF
    /// size limit before writing anything.
    pub(crate) fn append(&mut self, samples: &[f32]) -> Result<(), WriteError> {
        if self.finalized {
            return Err(WriteError::Usage("WAV writer is closed".to_string()));
        }
        let channels = self.channels as usize;
        if !samples.len().is_multiple_of(channels) {
            return Err(WriteError::Usage(
                "Audio must contain a whole number of interleaved frames".to_string(),
            ));
        }
        if samples.is_empty() {
            return Ok(());
        }
        if !all_finite(samples) {
            return Err(WriteError::Usage(
                "Audio samples must be finite (no NaN or infinity)".to_string(),
            ));
        }
        let new_samples = self
            .samples_written
            .checked_add(samples.len() as u64)
            .ok_or_else(|| {
                WriteError::Usage("Audio exceeds WAV's 32-bit RIFF size limit".to_string())
            })?;
        let sample_count = usize::try_from(new_samples).map_err(|_| {
            WriteError::Usage("Audio exceeds WAV's 32-bit RIFF size limit".to_string())
        })?;
        wav_layout(sample_count, self.channels, self.rate, self.subtype)
            .map_err(WriteError::Usage)?;

        let sample_bytes = self.subtype.bits() as usize / 8;
        let chunk_samples = (ENCODE_CHUNK / sample_bytes).max(1);
        self.encode_buf.clear();
        for chunk in samples.chunks(chunk_samples) {
            encode(chunk, self.subtype, &mut self.encode_buf);
            let result = self
                .inner
                .write_all(&self.encode_buf)
                .map_err(|e| WriteError::Io(format!("Cannot write WAV data: {e}")));
            self.encode_buf.clear();
            result?;
        }
        self.samples_written = new_samples;
        Ok(())
    }

    /// Writes alignment padding if needed and rewrites the RIFF/data sizes.
    pub(crate) fn finalize(&mut self) -> Result<(), WriteError> {
        if self.finalized {
            return Ok(());
        }
        let sample_count = usize::try_from(self.samples_written).map_err(|_| {
            WriteError::Usage("Audio exceeds WAV's 32-bit RIFF size limit".to_string())
        })?;
        let layout = wav_layout(sample_count, self.channels, self.rate, self.subtype)
            .map_err(WriteError::Usage)?;
        if layout.padding != 0 {
            self.inner
                .write_all(&[0])
                .map_err(|e| WriteError::Io(format!("Cannot finalize WAV padding: {e}")))?;
        }
        self.inner
            .flush()
            .map_err(|e| WriteError::Io(format!("Cannot flush WAV data: {e}")))?;
        let header = wav_header(&layout, self.channels, self.rate, self.subtype);
        self.inner
            .seek(SeekFrom::Start(0))
            .map_err(|e| WriteError::Io(format!("Cannot seek to update WAV header: {e}")))?;
        self.inner
            .write_all(&header)
            .map_err(|e| WriteError::Io(format!("Cannot update WAV header: {e}")))?;
        self.inner
            .flush()
            .map_err(|e| WriteError::Io(format!("Cannot flush WAV header: {e}")))?;
        self.finalized = true;
        Ok(())
    }
}

// ---------- AIFF / AIFF-C ----------

struct AiffLayout {
    ssnd_len: u32,
    form_size: u32,
    frames: u32,
    padding: u32,
}

fn aiff_layout(
    sample_count: usize,
    channels: u16,
    rate: u32,
    subtype: Subtype,
) -> Result<AiffLayout, String> {
    if rate == 0 {
        return Err("sample_rate must be positive".to_string());
    }
    if channels == 0 {
        return Err("channels must be positive".to_string());
    }
    if !sample_count.is_multiple_of(channels as usize) {
        return Err("Audio must contain a whole number of interleaved frames".to_string());
    }
    let too_large = || "Audio exceeds AIFF's 32-bit IFF size limit".to_string();
    let sample_bytes = u64::from(subtype.bits()) / 8;
    let data_len = (sample_count as u64)
        .checked_mul(sample_bytes)
        .ok_or_else(too_large)?;
    // SSND chunk payload: 8 bytes of offset/blockSize plus the samples.
    let ssnd_len = data_len.checked_add(8).ok_or_else(too_large)?;
    let padding = data_len & 1;
    // FVER (12) + extended COMM (44) for AIFF-C floats, plain COMM (26) otherwise.
    let metadata_chunks: u64 = match subtype {
        Subtype::Float32 => 56,
        _ => 26,
    };
    let form_size = 4u64
        .checked_add(metadata_chunks)
        .and_then(|size| size.checked_add(8))
        .and_then(|size| size.checked_add(ssnd_len))
        .and_then(|size| size.checked_add(padding))
        .ok_or_else(too_large)?;
    if form_size > u64::from(u32::MAX) {
        return Err(too_large());
    }
    let frames = u32::try_from(sample_count / channels as usize)
        .map_err(|_| "Audio exceeds AIFF's 32-bit frame count limit".to_string())?;
    Ok(AiffLayout {
        ssnd_len: ssnd_len as u32,
        form_size: form_size as u32,
        frames,
        padding: padding as u32,
    })
}

/// IEEE 754 80-bit extended float, big-endian, as used by AIFF `COMM`.
fn sample_rate_extended(rate: u32) -> [u8; 10] {
    debug_assert!(rate > 0);
    let exponent = 31 - rate.leading_zeros();
    let mantissa = u64::from(rate) << (63 - exponent);
    let exponent_field = 16_383u16 + exponent as u16;
    let mut bytes = [0u8; 10];
    bytes[..2].copy_from_slice(&exponent_field.to_be_bytes());
    bytes[2..].copy_from_slice(&mantissa.to_be_bytes());
    bytes
}

fn encode_pcm16_be(samples: &[f32], out: &mut Vec<u8>) {
    let start = out.len();
    out.resize(start + samples.len() * 2, 0);
    let (slots, _) = out[start..].as_chunks_mut::<2>();
    for (sample, dst) in samples.iter().zip(slots) {
        let clamped = sample.clamp(-1.0, 1.0);
        let value = (clamped * i16::MAX as f32).round() as i16;
        *dst = value.to_be_bytes();
    }
}

fn encode_pcm24_be(samples: &[f32], out: &mut Vec<u8>) {
    let start = out.len();
    out.resize(start + samples.len() * 3, 0);
    let (slots, _) = out[start..].as_chunks_mut::<3>();
    for (sample, dst) in samples.iter().zip(slots) {
        let clamped = sample.clamp(-1.0, 1.0);
        let value = (clamped * 8_388_607.0).round() as i32;
        let bytes = value.to_be_bytes();
        dst.copy_from_slice(&bytes[1..]);
    }
}

fn encode_float32_be(samples: &[f32], out: &mut Vec<u8>) {
    let start = out.len();
    out.resize(start + samples.len() * 4, 0);
    let (slots, _) = out[start..].as_chunks_mut::<4>();
    for (sample, dst) in samples.iter().zip(slots) {
        let clamped = sample.clamp(-1.0, 1.0);
        *dst = clamped.to_be_bytes();
    }
}

/// Builds a complete AIFF (PCM) or AIFF-C (`fl32`) file in memory.
pub(crate) fn aiff_bytes(
    samples: &[f32],
    channels: u16,
    rate: u32,
    subtype: Subtype,
) -> Result<Vec<u8>, String> {
    let layout = aiff_layout(samples.len(), channels, rate, subtype)?;
    if !all_finite(samples) {
        return Err("Audio samples must be finite (no NaN or infinity)".to_string());
    }
    let capacity = usize::try_from(u64::from(layout.form_size) + 8)
        .map_err(|_| "AIFF file is too large for this platform".to_string())?;
    let mut out = Vec::new();
    out.try_reserve_exact(capacity)
        .map_err(|e| format!("Cannot allocate AIFF buffer: {e}"))?;

    let aifc = subtype == Subtype::Float32;
    out.extend_from_slice(b"FORM");
    out.extend_from_slice(&layout.form_size.to_be_bytes());
    out.extend_from_slice(if aifc { b"AIFC" } else { b"AIFF" });
    if aifc {
        out.extend_from_slice(b"FVER");
        out.extend_from_slice(&4u32.to_be_bytes());
        out.extend_from_slice(&0xA280_5140u32.to_be_bytes());
    }

    out.extend_from_slice(b"COMM");
    let comm_len: u32 = if aifc { 36 } else { 18 };
    out.extend_from_slice(&comm_len.to_be_bytes());
    out.extend_from_slice(&channels.to_be_bytes());
    out.extend_from_slice(&layout.frames.to_be_bytes());
    out.extend_from_slice(&subtype.bits().to_be_bytes());
    out.extend_from_slice(&sample_rate_extended(rate));
    if aifc {
        out.extend_from_slice(b"fl32");
        // Pascal string length 12 plus the name; total 14 bytes with the pad.
        out.push(0x0C);
        out.extend_from_slice(b"IEEE 32-bit ");
        out.push(0);
    }

    out.extend_from_slice(b"SSND");
    out.extend_from_slice(&layout.ssnd_len.to_be_bytes());
    out.extend_from_slice(&0u32.to_be_bytes());
    out.extend_from_slice(&0u32.to_be_bytes());
    match subtype {
        Subtype::Pcm16 => encode_pcm16_be(samples, &mut out),
        Subtype::Pcm24 => encode_pcm24_be(samples, &mut out),
        Subtype::Float32 => encode_float32_be(samples, &mut out),
    }
    if layout.padding != 0 {
        out.push(0);
    }
    debug_assert_eq!(out.len(), capacity);
    Ok(out)
}

// ---------- FLAC (RFC 9639) ----------

const FLAC_BLOCK: usize = 4096;
const FLAC_MAX_SAMPLES: u64 = (1u64 << 36) - 1;

fn flac_crc8(bytes: &[u8]) -> u8 {
    let mut crc = 0u8;
    for &byte in bytes {
        crc ^= byte;
        for _ in 0..8 {
            crc = if crc & 0x80 != 0 {
                (crc << 1) ^ 0x07
            } else {
                crc << 1
            };
        }
    }
    crc
}

fn flac_crc16(bytes: &[u8]) -> u16 {
    let mut crc = 0u16;
    for &byte in bytes {
        crc ^= u16::from(byte) << 8;
        for _ in 0..8 {
            crc = if crc & 0x8000 != 0 {
                (crc << 1) ^ 0x8005
            } else {
                crc << 1
            };
        }
    }
    crc
}

/// FLAC's extended UTF-8 integer coding (up to 36 bits for sample numbers).
fn flac_write_utf8_number(value: u64, out: &mut Vec<u8>) {
    if value < 0x80 {
        out.push(value as u8);
        return;
    }
    let (len, prefix) = if value < 0x800 {
        (2usize, 0xC0u8)
    } else if value < 0x1_0000 {
        (3, 0xE0)
    } else if value < 0x20_0000 {
        (4, 0xF0)
    } else if value < 0x400_0000 {
        (5, 0xF8)
    } else if value < 0x8000_0000 {
        (6, 0xFC)
    } else {
        (7, 0xFE)
    };
    let mut bytes = [0u8; 7];
    let mut remaining = value;
    let mut index = len - 1;
    while index > 0 {
        bytes[index] = 0x80 | (remaining as u8 & 0x3F);
        remaining >>= 6;
        index -= 1;
    }
    bytes[0] = prefix | remaining as u8;
    out.extend_from_slice(&bytes[..len]);
}

/// Returns the frame-header sample-rate code, extra big-endian bytes, and their count.
fn flac_rate_code(rate: u32) -> (u8, [u8; 2], usize) {
    let preset = match rate {
        88_200 => 0x1,
        176_400 => 0x2,
        192_000 => 0x3,
        8_000 => 0x4,
        16_000 => 0x5,
        22_050 => 0x6,
        24_000 => 0x7,
        32_000 => 0x8,
        44_100 => 0x9,
        48_000 => 0xA,
        96_000 => 0xB,
        _ => 0xFF,
    };
    if preset != 0xFF {
        return (preset, [0, 0], 0);
    }
    if rate.is_multiple_of(1000) && rate / 1000 <= 255 {
        return (0xC, [(rate / 1000) as u8, 0], 1);
    }
    if rate <= 65_535 {
        return (0xD, (rate as u16).to_be_bytes(), 2);
    }
    if rate.is_multiple_of(10) {
        return (0xE, ((rate / 10) as u16).to_be_bytes(), 2);
    }
    // Let the decoder take the rate from STREAMINFO when no codec field fits.
    (0x0, [0, 0], 0)
}

/// MSB-first bit packer matching FLAC subframe ordering.
struct BitWriter {
    bytes: Vec<u8>,
    acc: u64,
    nbits: u32,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            bytes: Vec::new(),
            acc: 0,
            nbits: 0,
        }
    }

    fn write_bits(&mut self, value: u64, count: u32) {
        if count == 0 {
            return;
        }
        debug_assert!(count <= 56);
        let mask = (1u64 << count) - 1;
        self.acc = (self.acc << count) | (value & mask);
        self.nbits += count;
        while self.nbits >= 8 {
            self.nbits -= 8;
            self.bytes.push((self.acc >> self.nbits) as u8);
        }
        self.acc = if self.nbits == 0 {
            0
        } else {
            self.acc & ((1u64 << self.nbits) - 1)
        };
    }

    fn write_signed(&mut self, value: i64, bits: u32) {
        let mask = (1u64 << bits) - 1;
        self.write_bits((value as u64) & mask, bits);
    }

    fn write_unary(&mut self, zeros: u64) {
        let mut remaining = zeros;
        while remaining >= 32 {
            self.write_bits(0, 32);
            remaining -= 32;
        }
        if remaining > 0 {
            self.write_bits(0, remaining as u32);
        }
        self.write_bits(1, 1);
    }

    fn bit_len(&self) -> usize {
        self.bytes.len() * 8 + self.nbits as usize
    }

    fn append(&mut self, other: &BitWriter) {
        for &byte in &other.bytes {
            self.write_bits(u64::from(byte), 8);
        }
        if other.nbits > 0 {
            self.write_bits(other.acc, other.nbits);
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.nbits > 0 {
            let shift = 8 - self.nbits;
            self.bytes.push((self.acc << shift) as u8);
        }
        self.bytes
    }
}

struct FlacPlan {
    total_bits: u64,
    order: u32,
    method: u32,
    partition_order: u32,
}

fn flac_fixed_residual(samples: &[i64], index: usize, order: u32) -> i64 {
    match order {
        0 => samples[index],
        1 => samples[index] - samples[index - 1],
        2 => samples[index] - 2 * samples[index - 1] + samples[index - 2],
        3 => samples[index] - 3 * samples[index - 1] + 3 * samples[index - 2] - samples[index - 3],
        _ => {
            samples[index] - 4 * samples[index - 1] + 6 * samples[index - 2]
                - 4 * samples[index - 3]
                + samples[index - 4]
        }
    }
}

fn flac_zigzag(residual: i64) -> u64 {
    ((residual << 1) ^ (residual >> 63)) as u64
}

fn flac_build_zigzag(samples: &[i64], order: u32, out: &mut Vec<u64>) {
    out.clear();
    for index in order as usize..samples.len() {
        out.push(flac_zigzag(flac_fixed_residual(samples, index, order)));
    }
}

/// Smallest Rice parameter (cost is discrete convex in `k`).
fn flac_best_rice_param(values: &[u64], max_k: u32) -> u32 {
    let count = values.len() as u64;
    let mut low = 0u32;
    let mut high = max_k;
    while low < high {
        let mid = (low + high) / 2;
        let drop: u64 = values
            .iter()
            .map(|&value| (value >> mid) - (value >> (mid + 1)))
            .sum();
        if drop <= count {
            high = mid;
        } else {
            low = mid + 1;
        }
    }
    low
}

fn flac_rice_bits(values: &[u64], k: u32) -> u64 {
    values
        .iter()
        .map(|&value| (value >> k) + 1 + u64::from(k))
        .sum()
}

/// Encodes one channel block, choosing CONSTANT, FIXED+Rice or VERBATIM.
fn flac_encode_subframe(samples: &[i64], bps: u32) -> BitWriter {
    let block_size = samples.len();
    let mut writer = BitWriter::new();
    let first = samples[0];
    if samples.iter().all(|&sample| sample == first) {
        writer.write_bits(0, 1);
        writer.write_bits(0x00, 6);
        writer.write_bits(0, 1);
        writer.write_signed(first, bps);
        return writer;
    }

    let verbatim_bits = (8 + block_size * bps as usize) as u64;
    let max_order = block_size.saturating_sub(1).min(4) as u32;
    let mut scratch: Vec<u64> = Vec::with_capacity(block_size);
    let mut best: Option<FlacPlan> = None;

    for order in 0..=max_order {
        flac_build_zigzag(samples, order, &mut scratch);
        for method in 0..=1u32 {
            let (param_bits, max_k) = if method == 0 { (4u64, 14u32) } else { (5, 30) };
            for partition_order in 0..=4u32 {
                let partitions = 1usize << partition_order;
                if !block_size.is_multiple_of(partitions) {
                    continue;
                }
                let partition_samples = block_size / partitions;
                if partition_samples <= order as usize {
                    continue;
                }
                let mut cost = 6u64; // 2 method bits + 4 partition-order bits
                let mut start = 0usize;
                for partition in 0..partitions {
                    let count = if partition == 0 {
                        partition_samples - order as usize
                    } else {
                        partition_samples
                    };
                    let values = &scratch[start..start + count];
                    let k = flac_best_rice_param(values, max_k);
                    cost += param_bits + flac_rice_bits(values, k);
                    start += count;
                }
                debug_assert_eq!(start, scratch.len());
                let total_bits = 8 + u64::from(order) * u64::from(bps) + cost;
                if best
                    .as_ref()
                    .is_none_or(|plan| total_bits < plan.total_bits)
                {
                    best = Some(FlacPlan {
                        total_bits,
                        order,
                        method,
                        partition_order,
                    });
                }
            }
        }
    }

    if let Some(plan) = best {
        if plan.total_bits < verbatim_bits {
            writer.write_bits(0, 1);
            writer.write_bits(u64::from(0x08 | plan.order), 6);
            writer.write_bits(0, 1);
            for &sample in &samples[..plan.order as usize] {
                writer.write_signed(sample, bps);
            }
            writer.write_bits(u64::from(plan.method), 2);
            writer.write_bits(u64::from(plan.partition_order), 4);
            let param_bits = if plan.method == 0 { 4u32 } else { 5 };
            let max_k = if plan.method == 0 { 14u32 } else { 30 };
            flac_build_zigzag(samples, plan.order, &mut scratch);
            let partitions = 1usize << plan.partition_order;
            let partition_samples = block_size / partitions;
            let mut start = 0usize;
            for partition in 0..partitions {
                let count = if partition == 0 {
                    partition_samples - plan.order as usize
                } else {
                    partition_samples
                };
                let values = &scratch[start..start + count];
                let k = flac_best_rice_param(values, max_k);
                writer.write_bits(u64::from(k), param_bits);
                for &value in values {
                    writer.write_unary(value >> k);
                    if k > 0 {
                        writer.write_bits(value & ((1u64 << k) - 1), k);
                    }
                }
                start += count;
            }
            return writer;
        }
    }

    writer.write_bits(0, 1);
    writer.write_bits(0x01, 6);
    writer.write_bits(0, 1);
    for &sample in samples {
        writer.write_signed(sample, bps);
    }
    writer
}

fn flac_quantize(sample: f32, subtype: Subtype) -> i64 {
    let clamped = sample.clamp(-1.0, 1.0);
    match subtype {
        Subtype::Pcm16 => i64::from((clamped * i16::MAX as f32).round() as i16),
        Subtype::Pcm24 => i64::from((clamped * 8_388_607.0).round() as i32),
        Subtype::Float32 => unreachable!("FLAC rejects float32 before encoding"),
    }
}

fn flac_streaminfo(
    rate: u32,
    channels: u16,
    bps: u16,
    total_samples: u64,
    block_size: u16,
    min_frame_size: u32,
    max_frame_size: u32,
) -> [u8; 42] {
    let mut header = [0u8; 42];
    header[..4].copy_from_slice(b"fLaC");
    header[4] = 0x80; // last metadata block, type STREAMINFO
    header[5..8].copy_from_slice(&[0x00, 0x00, 0x22]);
    header[8..10].copy_from_slice(&block_size.to_be_bytes());
    header[10..12].copy_from_slice(&block_size.to_be_bytes());
    let min_bytes = min_frame_size.to_be_bytes();
    let max_bytes = max_frame_size.to_be_bytes();
    header[12..15].copy_from_slice(&min_bytes[1..]);
    header[15..18].copy_from_slice(&max_bytes[1..]);
    let packed = (u64::from(rate) << 44)
        | (u64::from(channels - 1) << 41)
        | (u64::from(bps - 1) << 36)
        | (total_samples & FLAC_MAX_SAMPLES);
    header[18..26].copy_from_slice(&packed.to_be_bytes());
    // Bytes 26..42 stay zero: MD5 unset, explicitly valid per RFC 9639.
    header
}

/// Builds a complete native FLAC file in memory.
pub(crate) fn flac_bytes(
    samples: &[f32],
    channels: u16,
    rate: u32,
    subtype: Subtype,
) -> Result<Vec<u8>, String> {
    let bps: u16 = match subtype {
        Subtype::Pcm16 => 16,
        Subtype::Pcm24 => 24,
        Subtype::Float32 => {
            return Err(
                "FLAC is an integer lossless format; use subtype='pcm16' or 'pcm24'".to_string(),
            )
        }
    };
    if !(1..=8).contains(&channels) {
        return Err(format!("FLAC supports 1 to 8 channels (got {channels})"));
    }
    if rate == 0 || rate > 655_350 {
        return Err(format!(
            "FLAC sample_rate must be between 1 and 655350 Hz (got {rate})"
        ));
    }
    if !samples.len().is_multiple_of(channels as usize) {
        return Err("Audio must contain a whole number of interleaved frames".to_string());
    }
    let channels_usize = channels as usize;
    let total_frames = samples.len() / channels_usize;
    if total_frames as u64 > FLAC_MAX_SAMPLES {
        return Err("Audio exceeds FLAC's 36-bit sample count limit".to_string());
    }
    if !all_finite(samples) {
        return Err("Audio samples must be finite (no NaN or infinity)".to_string());
    }

    let sample_bytes = usize::from(bps / 8);
    let raw_bytes = samples
        .len()
        .checked_mul(sample_bytes)
        .ok_or_else(|| "FLAC buffer size exceeds this platform's limits".to_string())?;
    let frame_count = total_frames.div_ceil(FLAC_BLOCK);
    let capacity = frame_count
        .checked_mul(32)
        .and_then(|overhead| raw_bytes.checked_add(overhead))
        .and_then(|size| size.checked_add(42))
        .ok_or_else(|| "FLAC buffer size exceeds this platform's limits".to_string())?;
    let mut out: Vec<u8> = Vec::new();
    out.try_reserve_exact(capacity)
        .map_err(|e| format!("Cannot allocate FLAC buffer: {e}"))?;
    out.resize(42, 0);

    let stream_block = if total_frames == 0 {
        16u16
    } else {
        total_frames.clamp(16, FLAC_BLOCK) as u16
    };
    let mut planes: Vec<Vec<i64>> = (0..channels_usize)
        .map(|_| Vec::with_capacity(FLAC_BLOCK))
        .collect();
    let mut min_frame_size = u32::MAX;
    let mut max_frame_size = 0u32;

    for frame_index in 0..frame_count {
        let start_frame = frame_index * FLAC_BLOCK;
        let block_size = (total_frames - start_frame).min(FLAC_BLOCK);
        for plane in &mut planes {
            plane.clear();
        }
        let start_sample = start_frame * channels_usize;
        for frame in samples[start_sample..start_sample + block_size * channels_usize]
            .chunks_exact(channels_usize)
        {
            for (channel, plane) in planes.iter_mut().enumerate() {
                plane.push(flac_quantize(frame[channel], subtype));
            }
        }

        let (channel_code, subframes) = if channels_usize == 2 {
            let left = flac_encode_subframe(&planes[0], u32::from(bps));
            let right = flac_encode_subframe(&planes[1], u32::from(bps));
            let mid_samples: Vec<i64> = planes[0]
                .iter()
                .zip(&planes[1])
                .map(|(&l, &r)| (l + r) >> 1)
                .collect();
            let side_samples: Vec<i64> = planes[0]
                .iter()
                .zip(&planes[1])
                .map(|(&l, &r)| l - r)
                .collect();
            let mid = flac_encode_subframe(&mid_samples, u32::from(bps));
            let side = flac_encode_subframe(&side_samples, u32::from(bps) + 1);
            let mut chosen = BitWriter::new();
            if mid.bit_len() + side.bit_len() < left.bit_len() + right.bit_len() {
                chosen.append(&mid);
                chosen.append(&side);
                (0x0Au8, chosen)
            } else {
                chosen.append(&left);
                chosen.append(&right);
                (0x01u8, chosen)
            }
        } else {
            let mut chosen = BitWriter::new();
            for plane in &planes {
                let subframe = flac_encode_subframe(plane, u32::from(bps));
                chosen.append(&subframe);
            }
            (channels as u8 - 1, chosen)
        };

        let block_size_u16 = block_size as u16;
        let block_code: u8 = if block_size == FLAC_BLOCK { 0xC } else { 0x7 };
        let (rate_code, rate_extra, rate_extra_len) = flac_rate_code(rate);
        let bps_code: u8 = if bps == 16 { 0b100 } else { 0b110 };
        let desc: u16 = (u16::from(block_code) << 12)
            | (u16::from(rate_code) << 8)
            | (u16::from(channel_code) << 4)
            | (u16::from(bps_code) << 1);
        let mut frame = Vec::with_capacity(32);
        frame.extend_from_slice(&[0xFF, 0xF8]);
        frame.extend_from_slice(&desc.to_be_bytes());
        flac_write_utf8_number(frame_index as u64, &mut frame);
        if block_code == 0x7 {
            frame.extend_from_slice(&(block_size_u16 - 1).to_be_bytes());
        }
        if rate_extra_len > 0 {
            frame.extend_from_slice(&rate_extra[..rate_extra_len]);
        }
        let crc8 = flac_crc8(&frame);
        frame.push(crc8);
        let subframe_bytes = subframes.finish();
        frame.extend_from_slice(&subframe_bytes);
        let crc16 = flac_crc16(&frame);
        frame.extend_from_slice(&crc16.to_be_bytes());
        let frame_len = frame.len();
        if frame_len > 0xFF_FFFF {
            return Err("FLAC frame exceeds the 24-bit frame size limit".to_string());
        }
        min_frame_size = min_frame_size.min(frame_len as u32);
        max_frame_size = max_frame_size.max(frame_len as u32);
        out.extend_from_slice(&frame);
    }

    if frame_count == 0 {
        min_frame_size = 0;
        max_frame_size = 0;
    }
    let streaminfo = flac_streaminfo(
        rate,
        channels,
        bps,
        total_frames as u64,
        stream_block,
        min_frame_size,
        max_frame_size,
    );
    out[..42].copy_from_slice(&streaminfo);
    Ok(out)
}

/// Encodes in memory into the format implied by `format`.
pub(crate) fn encode_bytes(
    samples: &[f32],
    channels: u16,
    rate: u32,
    subtype: Subtype,
    format: OutputFormat,
) -> Result<Vec<u8>, String> {
    match format {
        OutputFormat::Wav => wav_bytes(samples, channels, rate, subtype),
        OutputFormat::Flac => flac_bytes(samples, channels, rate, subtype),
        OutputFormat::Aiff => aiff_bytes(samples, channels, rate, subtype),
    }
}

pub(crate) fn write(
    path: &str,
    samples: &[f32],
    channels: u16,
    rate: u32,
    subtype: Subtype,
) -> Result<(), WriteError> {
    let format = OutputFormat::from_path(path).map_err(WriteError::Usage)?;
    match format {
        OutputFormat::Wav => {
            wav_layout(samples.len(), channels, rate, subtype).map_err(WriteError::Usage)?;
            if !all_finite(samples) {
                return Err(WriteError::Usage(
                    "Audio samples must be finite (no NaN or infinity)".to_string(),
                ));
            }
            let file = std::fs::File::create(path)
                .map_err(|e| WriteError::Io(format!("Cannot write '{path}': {e}")))?;
            let mut stream = WavStream::new(
                std::io::BufWriter::with_capacity(ENCODE_CHUNK, file),
                channels,
                rate,
                subtype,
            )?;
            stream.append(samples)?;
            stream.finalize()
        }
        OutputFormat::Flac | OutputFormat::Aiff => {
            // Validate and encode before touching the destination file.
            let bytes = encode_bytes(samples, channels, rate, subtype, format)
                .map_err(WriteError::Usage)?;
            std::fs::write(path, &bytes)
                .map_err(|e| WriteError::Io(format!("Cannot write '{path}': {e}")))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decoded(bytes: &[u8]) -> crate::audio::Audio {
        crate::audio::decode_bytes(bytes).expect("written wav must decode")
    }

    #[test]
    fn pcm16_roundtrip_is_sample_exact() {
        let samples: Vec<f32> = (0..4410).map(|i| ((i as f32) * 0.01).sin() * 0.5).collect();
        let bytes = wav_bytes(&samples, 1, 44_100, Subtype::Pcm16).unwrap();
        let audio = decoded(&bytes);
        assert_eq!(audio.channels, 1);
        assert_eq!(audio.sample_rate, 44_100);
        assert_eq!(audio.samples.len(), samples.len());
        for (written, read) in samples.iter().zip(&audio.samples) {
            assert!(
                (written - read).abs() < 1.0 / 32768.0,
                "{written} vs {read}"
            );
        }
    }

    #[test]
    fn stereo_and_24_bit_keep_the_layout() {
        let samples: Vec<f32> = (0..2000)
            .map(|i| if i % 2 == 0 { 0.25 } else { -0.25 })
            .collect();
        let audio = decoded(&wav_bytes(&samples, 2, 48_000, Subtype::Pcm24).unwrap());
        assert_eq!((audio.channels, audio.sample_rate), (2, 48_000));
        assert_eq!(audio.samples.len(), samples.len());
        assert!((audio.samples[0] - 0.25).abs() < 1e-5);
        assert!((audio.samples[1] + 0.25).abs() < 1e-5);
    }

    #[test]
    fn float32_roundtrip_is_exact() {
        let samples = vec![0.1f32, -0.1, 0.0, 1.0, -1.0, 0.333_333];
        let audio = decoded(&wav_bytes(&samples, 1, 8_000, Subtype::Float32).unwrap());
        assert_eq!(audio.samples, samples);
    }

    #[test]
    fn clamps_out_of_range_samples() {
        let audio = decoded(&wav_bytes(&[2.0, -2.0], 1, 8_000, Subtype::Pcm16).unwrap());
        assert!(audio.samples.iter().all(|s| s.abs() <= 1.0));
    }

    #[test]
    fn odd_pcm24_chunk_size_includes_the_padding_byte() {
        let bytes = wav_bytes(&[0.5], 1, 44_100, Subtype::Pcm24).unwrap();
        let riff_size = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        let data_size = u32::from_le_bytes(bytes[40..44].try_into().unwrap());
        assert_eq!(data_size, 3, "chunk length excludes its alignment padding");
        assert_eq!(riff_size as usize + 8, bytes.len());
        assert_eq!(bytes.last(), Some(&0));
    }

    #[test]
    fn wide_channel_layout_does_not_overflow_before_dividing_by_eight() {
        let bytes = wav_bytes(&vec![0.0; 3_000], 3_000, 8_000, Subtype::Float32).unwrap();
        assert_eq!(
            u16::from_le_bytes(bytes[32..34].try_into().unwrap()),
            12_000
        );
        assert_eq!(
            u32::from_le_bytes(bytes[28..32].try_into().unwrap()),
            96_000_000
        );
    }

    #[test]
    fn header_limits_are_checked_without_allocating_the_audio() {
        for subtype in [Subtype::Pcm16, Subtype::Pcm24, Subtype::Float32] {
            assert!(wav_layout(0, 0, 44_100, subtype).is_err());
            assert!(wav_layout(0, 1, 0, subtype).is_err());
            assert!(wav_layout(1, 2, 44_100, subtype).is_err());
            assert!(wav_layout(0, u16::MAX, 44_100, subtype).is_err());
            assert!(wav_layout(0, 2, u32::MAX, subtype).is_err());
            assert!(wav_layout(usize::MAX, 1, 44_100, subtype).is_err());
        }
        let largest_pcm16 = (u32::MAX as usize - 36) / 2;
        let valid = wav_layout(largest_pcm16, 1, 8_000, Subtype::Pcm16).unwrap();
        assert_eq!(valid.riff_len, u32::MAX - 1);
        assert!(wav_layout(largest_pcm16 + 1, 1, 8_000, Subtype::Pcm16).is_err());
        // The data itself fits, but the alignment byte would overflow RIFF.
        let odd_pcm24 = (u32::MAX as usize - 36) / 3;
        assert!(wav_layout(odd_pcm24, 1, 8_000, Subtype::Pcm24).is_err());
        assert!(wav_layout(odd_pcm24 - 1, 1, 8_000, Subtype::Pcm24).is_ok());
    }

    #[test]
    fn non_finite_samples_are_rejected_before_touching_the_destination() {
        let path = std::env::temp_dir().join(format!(
            "sound_rs_invalid_samples_{}.wav",
            std::process::id()
        ));
        std::fs::write(&path, b"keep this file").unwrap();
        for subtype in [Subtype::Pcm16, Subtype::Pcm24, Subtype::Float32] {
            for sample in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let err = write(path.to_str().unwrap(), &[sample], 1, 44_100, subtype).unwrap_err();
                assert_eq!(err.code(), "usage");
                assert_eq!(std::fs::read(&path).unwrap(), b"keep this file");
            }
        }
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn destination_errors_keep_the_io_code() {
        let path =
            std::env::temp_dir().join(format!("sound_rs_directory_{}.wav", std::process::id()));
        std::fs::create_dir(&path).unwrap();
        let err = write(path.to_str().unwrap(), &[0.0], 1, 8_000, Subtype::Pcm16).unwrap_err();
        std::fs::remove_dir(&path).unwrap();
        assert_eq!(err.code(), "io");
        assert!(err.to_string().contains(path.to_str().unwrap()));
    }

    #[test]
    fn rejects_unknown_subtype_and_extension() {
        assert!(Subtype::parse(Some("mp3")).is_err());
        let err = write("/tmp/x.mp3", &[0.0], 1, 44_100, Subtype::Pcm16).unwrap_err();
        assert_eq!(err.code(), "usage");
        assert!(err.to_string().contains("Unsupported output format"));
    }

    #[test]
    fn writes_a_readable_file() {
        let dir = std::env::temp_dir().join(format!("sound_rs_write_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("out.wav");
        let samples = vec![0.5f32; 200];
        write(path.to_str().unwrap(), &samples, 1, 22_050, Subtype::Pcm16).unwrap();
        let audio = decoded(&std::fs::read(&path).unwrap());
        std::fs::remove_dir_all(&dir).ok();
        assert_eq!(audio.sample_rate, 22_050);
        assert_eq!(audio.samples.len(), samples.len());
    }

    #[test]
    fn stream_matches_one_shot_wav_for_all_subtypes_and_odd_lengths() {
        for subtype in [Subtype::Pcm16, Subtype::Pcm24, Subtype::Float32] {
            for (channels, frames) in [(1usize, 7usize), (2, 5), (3, 1)] {
                let samples: Vec<f32> = (0..channels * frames)
                    .map(|i| ((i as f32) * 0.17 - 0.5).sin() * 0.8)
                    .collect();
                let expected = wav_bytes(&samples, channels as u16, 48_000, subtype).unwrap();
                let mut cursor = std::io::Cursor::new(Vec::new());
                {
                    let mut stream =
                        WavStream::new(&mut cursor, channels as u16, 48_000, subtype).unwrap();
                    assert!(!stream.is_finalized());
                    let split = channels * (frames / 2);
                    stream.append(&samples[..split]).unwrap();
                    stream.append(&[]).unwrap();
                    stream.append(&samples[split..]).unwrap();
                    assert_eq!(stream.frames(), frames as u64);
                    stream.finalize().unwrap();
                    assert!(stream.is_finalized());
                    stream.finalize().unwrap();
                    assert!(matches!(stream.append(&[0.0]), Err(WriteError::Usage(_))));
                }
                assert_eq!(
                    cursor.into_inner(),
                    expected,
                    "{subtype:?} {channels}x{frames}"
                );
            }
        }
    }

    #[test]
    fn stream_rejects_invalid_append_before_writing() {
        let mut cursor = std::io::Cursor::new(Vec::new());
        let mut stream = WavStream::new(&mut cursor, 2, 44_100, Subtype::Pcm16).unwrap();
        assert!(matches!(stream.append(&[0.0]), Err(WriteError::Usage(_))));
        assert!(matches!(
            stream.append(&[0.0, f32::NAN]),
            Err(WriteError::Usage(_))
        ));
        assert_eq!(stream.frames(), 0);
        assert_eq!(stream.inner.get_ref().len(), 44);
        stream.finalize().unwrap();
    }

    struct FailingWriter {
        inner: std::io::Cursor<Vec<u8>>,
        bytes_left: usize,
        fail_seek: bool,
    }

    impl Write for FailingWriter {
        fn write(&mut self, buffer: &[u8]) -> std::io::Result<usize> {
            if self.bytes_left == 0 {
                return Err(std::io::Error::other("disk full"));
            }
            let take = buffer.len().min(self.bytes_left);
            let written = self.inner.write(&buffer[..take])?;
            self.bytes_left -= written;
            Ok(written)
        }

        fn flush(&mut self) -> std::io::Result<()> {
            self.inner.flush()
        }
    }

    impl Seek for FailingWriter {
        fn seek(&mut self, position: SeekFrom) -> std::io::Result<u64> {
            if self.fail_seek {
                return Err(std::io::Error::other("seek failed"));
            }
            self.inner.seek(position)
        }
    }

    #[test]
    fn stream_io_failures_are_reported_as_io() {
        let failing = FailingWriter {
            inner: std::io::Cursor::new(Vec::new()),
            bytes_left: 0,
            fail_seek: false,
        };
        let err = WavStream::new(failing, 1, 8_000, Subtype::Pcm16)
            .err()
            .unwrap();
        assert_eq!(err.code(), "io");

        let failing = FailingWriter {
            inner: std::io::Cursor::new(Vec::new()),
            bytes_left: 44,
            fail_seek: false,
        };
        let mut stream = WavStream::new(failing, 1, 8_000, Subtype::Pcm16).unwrap();
        let err = stream.append(&[0.25]).unwrap_err();
        assert_eq!(err.code(), "io");
        assert_eq!(stream.frames(), 0);

        let failing = FailingWriter {
            inner: std::io::Cursor::new(Vec::new()),
            bytes_left: 1024,
            fail_seek: true,
        };
        let mut stream = WavStream::new(failing, 1, 8_000, Subtype::Pcm16).unwrap();
        stream.append(&[0.25]).unwrap();
        let err = stream.finalize().unwrap_err();
        assert_eq!(err.code(), "io");
        assert!(!stream.is_finalized());
    }

    #[test]
    fn stream_validates_header_parameters_before_writing() {
        let mut cursor = std::io::Cursor::new(Vec::new());
        let err = WavStream::new(&mut cursor, 0, 44_100, Subtype::Pcm16)
            .err()
            .unwrap();
        assert_eq!(err.code(), "usage");
        assert!(cursor.get_ref().is_empty());
        assert!(validate_stream(1, 0, Subtype::Pcm16).is_err());
        assert!(validate_stream(1, 44_100, Subtype::Pcm16).is_ok());
    }

    fn reference_encode(samples: &[f32], subtype: Subtype) -> Vec<u8> {
        let mut out = Vec::new();
        for &sample in samples {
            let clamped = sample.clamp(-1.0, 1.0);
            match subtype {
                Subtype::Pcm16 => {
                    let value = (clamped * i16::MAX as f32).round() as i16;
                    out.extend_from_slice(&value.to_le_bytes());
                }
                Subtype::Pcm24 => {
                    let value = (clamped * 8_388_607.0).round() as i32;
                    out.extend_from_slice(&value.to_le_bytes()[..3]);
                }
                Subtype::Float32 => out.extend_from_slice(&clamped.to_le_bytes()),
            }
        }
        out
    }

    #[test]
    fn batch_encoders_match_scalar_reference_for_every_subtype() {
        let samples = [
            -2.0_f32, -1.0, -0.999_999, -0.5, -0.1, -1e-9, 0.0, 1e-9, 0.1, 0.5, 0.999_999, 1.0, 2.0,
        ];
        for subtype in [Subtype::Pcm16, Subtype::Pcm24, Subtype::Float32] {
            let expected = reference_encode(&samples, subtype);
            let mut actual = Vec::new();
            encode(&samples, subtype, &mut actual);
            assert_eq!(actual, expected, "{subtype:?}");
            let mut appended = vec![0xAA];
            encode(&samples[..3], subtype, &mut appended);
            encode(&samples[3..], subtype, &mut appended);
            assert_eq!(&appended[1..], expected.as_slice(), "{subtype:?}");
        }
    }

    #[test]
    fn stream_reuses_encode_buffer_across_chunks_and_subtypes() {
        let samples: Vec<f32> = (0..100_000)
            .map(|i| ((i as f32) * 0.01).sin() * 0.5)
            .collect();
        for subtype in [Subtype::Pcm16, Subtype::Pcm24, Subtype::Float32] {
            let mut cursor = std::io::Cursor::new(Vec::new());
            let mut stream = WavStream::new(&mut cursor, 2, 48_000, subtype).unwrap();
            assert!(stream.encode_buf.capacity() >= ENCODE_CHUNK);
            let capacity = stream.encode_buf.capacity();
            let pointer = stream.encode_buf.as_ptr();
            stream.append(&samples[..2]).unwrap();
            stream.append(&samples[2..70_000]).unwrap();
            stream.append(&samples[70_000..]).unwrap();
            assert_eq!(stream.encode_buf.capacity(), capacity, "{subtype:?}");
            assert_eq!(stream.encode_buf.as_ptr(), pointer, "{subtype:?}");
            assert!(stream.encode_buf.is_empty());
            stream.finalize().unwrap();
            assert_eq!(
                cursor.into_inner(),
                wav_bytes(&samples, 2, 48_000, subtype).unwrap(),
                "{subtype:?}"
            );
        }
    }

    #[test]
    fn write_streams_identical_bytes_to_wav_bytes() {
        let dir =
            std::env::temp_dir().join(format!("sound_rs_stream_write_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("out.wav");
        for subtype in [Subtype::Pcm16, Subtype::Pcm24, Subtype::Float32] {
            for (channels, frames) in [(1usize, 0usize), (1, 7), (2, 5), (3, 4)] {
                let samples: Vec<f32> = (0..channels * frames)
                    .map(|i| ((i as f32) * 0.13 - 0.4).sin() * 0.9)
                    .collect();
                write(
                    path.to_str().unwrap(),
                    &samples,
                    channels as u16,
                    48_000,
                    subtype,
                )
                .unwrap();
                let expected = wav_bytes(&samples, channels as u16, 48_000, subtype).unwrap();
                assert_eq!(
                    std::fs::read(&path).unwrap(),
                    expected,
                    "{subtype:?} {channels}x{frames}"
                );
            }
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn all_finite_checks_across_64_sample_chunk_boundaries() {
        assert!(all_finite(&[]));
        for len in [0usize, 1, 63, 64, 65, 127, 128, 129, 192, 193] {
            let samples = vec![0.25_f32; len];
            assert!(all_finite(&samples), "len {len}");
            for index in [0, len / 2, len.saturating_sub(1)] {
                if len == 0 {
                    continue;
                }
                for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                    let mut poisoned = samples.clone();
                    poisoned[index] = bad;
                    assert!(!all_finite(&poisoned), "len {len} index {index} {bad}");
                }
            }
        }
        let mut boundary = vec![0.0_f32; 129];
        for index in [0, 63, 64, 65, 127, 128] {
            for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                boundary[index] = bad;
                assert!(!all_finite(&boundary), "index {index} {bad}");
                boundary[index] = 0.0;
            }
        }
    }

    #[test]
    fn wav_rejects_non_finite_samples_after_first_chunk() {
        let mut samples = vec![0.25_f32; 130];
        samples[64] = f32::NAN;
        let err = wav_bytes(&samples, 1, 8000, Subtype::Pcm16).unwrap_err();
        assert_eq!(err, "Audio samples must be finite (no NaN or infinity)");
        let mut cursor = std::io::Cursor::new(Vec::new());
        let mut stream = WavStream::new(&mut cursor, 1, 8000, Subtype::Pcm16).unwrap();
        let err = stream.append(&samples).unwrap_err();
        assert_eq!(err.code(), "usage");
        assert_eq!(stream.frames(), 0);
    }

    #[test]
    fn invalid_layout_preserves_destination_and_reports_usage() {
        let dir = std::env::temp_dir().join(format!("sound_rs_layout_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("keep.wav");
        std::fs::write(&path, b"keep this file").unwrap();
        let cases = [
            (vec![0.0_f32; 3], 2_u16, 44_100_u32, Subtype::Pcm16),
            (vec![0.0_f32; 2], 1, 0, Subtype::Pcm16),
            (vec![0.0_f32; 2], 0, 44_100, Subtype::Pcm16),
            (vec![0.0_f32; 3], u16::MAX, 44_100, Subtype::Float32),
            (vec![0.0_f32; 1], 1, u32::MAX, Subtype::Float32),
        ];
        for (samples, channels, rate, subtype) in cases {
            let err = write(path.to_str().unwrap(), &samples, channels, rate, subtype).unwrap_err();
            assert_eq!(err.code(), "usage");
            assert_eq!(std::fs::read(&path).unwrap(), b"keep this file");
        }
        let other = dir.join("keep.ogg");
        std::fs::write(&other, b"keep this file").unwrap();
        let err = write(other.to_str().unwrap(), &[0.0], 1, 44_100, Subtype::Pcm16).unwrap_err();
        assert_eq!(err.code(), "usage");
        assert_eq!(std::fs::read(&other).unwrap(), b"keep this file");
        std::fs::remove_dir_all(&dir).ok();
    }

    fn test_signal(frames: usize, channels: usize, seed: u64) -> Vec<f32> {
        let mut state = seed;
        let mut samples = Vec::with_capacity(frames * channels);
        for frame in 0..frames {
            for channel in 0..channels {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let noise = ((state >> 40) as f32 / 16_777_216.0 - 0.5) * 0.2;
                let tone = ((frame as f32 + channel as f32 * 13.0) * 0.041).sin() * 0.5;
                samples.push(tone + noise);
            }
        }
        samples
    }

    fn pseudo_noise(len: usize, seed: u64) -> Vec<f32> {
        let mut state = seed;
        (0..len)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                (state >> 40) as f32 / 8_388_608.0 - 1.0
            })
            .collect()
    }

    fn decoded_bytes(bytes: &[u8]) -> crate::audio::Audio {
        crate::audio::decode_bytes(bytes).expect("written audio must decode")
    }

    fn assert_matches_wav(
        samples: &[f32],
        channels: u16,
        rate: u32,
        subtype: Subtype,
        bytes: &[u8],
        label: &str,
    ) -> crate::audio::Audio {
        let encoded = decoded_bytes(bytes);
        let wav = decoded_bytes(&wav_bytes(samples, channels, rate, subtype).unwrap());
        assert_eq!(encoded.channels, channels, "{label}");
        assert_eq!(encoded.sample_rate, rate, "{label}");
        assert_eq!(encoded.samples.len(), samples.len(), "{label}");
        assert_eq!(encoded.samples, wav.samples, "{label}");
        encoded
    }

    #[test]
    fn flac_roundtrip_matches_wav_across_channels_and_subtypes() {
        for subtype in [Subtype::Pcm16, Subtype::Pcm24] {
            for channels in [1u16, 2, 3, 6, 8] {
                let frames = if channels >= 6 { 1200 } else { 5000 };
                let samples = test_signal(frames, channels as usize, 0x1234 + u64::from(channels));
                let bytes = flac_bytes(&samples, channels, 48_000, subtype).unwrap();
                let label = format!("{subtype:?} {channels}ch");
                let audio = assert_matches_wav(&samples, channels, 48_000, subtype, &bytes, &label);
                assert_eq!(audio.channels, channels);
            }
        }
    }

    #[test]
    fn flac_roundtrip_handles_all_rate_codes_and_block_boundaries() {
        for rate in [
            1u32, 8_000, 11_025, 12_345, 16_000, 22_050, 32_000, 44_100, 48_000, 65_535, 65_536,
            65_537, 88_200, 96_000, 176_400, 192_000, 655_350,
        ] {
            let samples = test_signal(40, 1, u64::from(rate));
            let bytes = flac_bytes(&samples, 1, rate, Subtype::Pcm16).unwrap();
            assert_matches_wav(
                &samples,
                1,
                rate,
                Subtype::Pcm16,
                &bytes,
                &format!("rate {rate}"),
            );
        }
        for frames in [1usize, 17, 4095, 4096, 4097, 10_000] {
            for subtype in [Subtype::Pcm16, Subtype::Pcm24] {
                let samples = test_signal(frames, 2, 0x99 + frames as u64);
                let bytes = flac_bytes(&samples, 2, 44_100, subtype).unwrap();
                assert_matches_wav(
                    &samples,
                    2,
                    44_100,
                    subtype,
                    &bytes,
                    &format!("{subtype:?} {frames} frames"),
                );
            }
        }
    }

    #[test]
    fn flac_empty_stream_writes_streaminfo_without_frames() {
        for subtype in [Subtype::Pcm16, Subtype::Pcm24] {
            let bytes = flac_bytes(&[], 2, 44_100, subtype).unwrap();
            assert_eq!(bytes.len(), 42, "{subtype:?}");
            assert_eq!(&bytes[..4], b"fLaC");
            assert_eq!(&bytes[4..8], &[0x80, 0x00, 0x00, 0x22]);
            let min_block = u16::from_be_bytes(bytes[8..10].try_into().unwrap());
            let max_block = u16::from_be_bytes(bytes[10..12].try_into().unwrap());
            assert_eq!((min_block, max_block), (16, 16));
            let min_frame = u32::from_be_bytes([0, bytes[12], bytes[13], bytes[14]]);
            let max_frame = u32::from_be_bytes([0, bytes[15], bytes[16], bytes[17]]);
            assert_eq!((min_frame, max_frame), (0, 0));
            let packed = u64::from_be_bytes(bytes[18..26].try_into().unwrap());
            assert_eq!((packed >> 44) & 0xF_FFFF, 44_100);
            assert_eq!(((packed >> 41) & 0x7) + 1, 2);
            let expected_bps = if subtype == Subtype::Pcm16 { 16 } else { 24 };
            assert_eq!(((packed >> 36) & 0x1F) + 1, expected_bps);
            assert_eq!(packed & 0xF_FFFF_FFFF, 0, "zero total samples");
            assert_eq!(&bytes[26..42], &[0u8; 16], "unset MD5 must stay zero");
        }
    }

    #[test]
    fn flac_utf8_frame_number_coding_handles_multi_byte_values() {
        fn decode(bytes: &[u8]) -> (u64, usize) {
            let first = bytes[0];
            let (len, mask) = if first < 0x80 {
                return (u64::from(first), 1);
            } else if first < 0xE0 {
                (2, 0x1F)
            } else if first < 0xF0 {
                (3, 0x0F)
            } else if first < 0xF8 {
                (4, 0x07)
            } else if first < 0xFC {
                (5, 0x03)
            } else if first < 0xFE {
                (6, 0x01)
            } else {
                (7, 0x00)
            };
            let mut value = u64::from(first & mask);
            for &byte in &bytes[1..len] {
                assert_eq!(byte & 0xC0, 0x80, "continuation byte");
                value = (value << 6) | u64::from(byte & 0x3F);
            }
            (value, len)
        }
        for value in [
            0u64,
            1,
            0x7F,
            0x80,
            0x7FF,
            0x800,
            0xFFFF,
            0x10_000,
            0x1F_FFFF,
            0x20_0000,
            0x3FF_FFFF,
            0x400_0000,
            0x7FFF_FFFF,
            0x8000_0000,
            0xF_FFFF_FFFF,
        ] {
            let mut bytes = Vec::new();
            flac_write_utf8_number(value, &mut bytes);
            assert_eq!(decode(&bytes), (value, bytes.len()), "{value:#x}");
        }
        let mut bytes = Vec::new();
        flac_write_utf8_number(0x1234, &mut bytes);
        assert_eq!(bytes, vec![0xE1, 0x88, 0xB4]);
    }

    #[test]
    fn flac_stereo_mid_side_choice_matches_data() {
        let identical: Vec<f32> = (0..1000)
            .flat_map(|index| {
                let sample = (index as f32 * 0.05).sin() * 0.5;
                [sample, sample]
            })
            .collect();
        let bytes = flac_bytes(&identical, 2, 44_100, Subtype::Pcm16).unwrap();
        assert_eq!(&bytes[42..44], &[0xFF, 0xF8]);
        assert_eq!(
            bytes[45] >> 4,
            0xA,
            "identical stereo should choose mid-side"
        );
        let left = pseudo_noise(1000, 1);
        let right = pseudo_noise(1000, 2);
        let independent: Vec<f32> = left
            .iter()
            .zip(&right)
            .flat_map(|(&l, &r)| [l, r])
            .collect();
        let bytes = flac_bytes(&independent, 2, 44_100, Subtype::Pcm16).unwrap();
        assert_eq!(
            bytes[45] >> 4,
            0x1,
            "uncorrelated stereo should stay independent"
        );
    }

    #[test]
    fn flac_compresses_silence_and_sine_and_falls_back_to_verbatim_for_noise() {
        let silence = vec![0.0f32; 44_100];
        let silence_flac = flac_bytes(&silence, 1, 44_100, Subtype::Pcm16).unwrap();
        let silence_wav = wav_bytes(&silence, 1, 44_100, Subtype::Pcm16).unwrap();
        println!(
            "FLAC silence pcm16: {} / {} bytes ({:.1}%)",
            silence_flac.len(),
            silence_wav.len(),
            silence_flac.len() as f64 * 100.0 / silence_wav.len() as f64
        );
        assert!(silence_flac.len() * 100 < silence_wav.len());
        let decoded_silence = decoded_bytes(&silence_flac);
        assert_eq!(decoded_silence.samples.len(), silence.len());
        assert!(decoded_silence.samples.iter().all(|&sample| sample == 0.0));
        // Mono 44.1 kHz/4096 first frame has a 6-byte header; CONSTANT type is 0x00.
        assert_eq!(silence_flac[42 + 6], 0x00);

        let sine: Vec<f32> = (0..44_100)
            .map(|index| (index as f32 * std::f32::consts::TAU * 440.0 / 44_100.0).sin() * 0.8)
            .collect();
        for subtype in [Subtype::Pcm16, Subtype::Pcm24] {
            let raw_bytes = sine.len() * (subtype.bits() as usize / 8);
            let bytes = flac_bytes(&sine, 1, 44_100, subtype).unwrap();
            println!(
                "FLAC sine {subtype:?}: {} / {} bytes ({:.1}%)",
                bytes.len(),
                raw_bytes,
                bytes.len() as f64 * 100.0 / raw_bytes as f64
            );
            assert!(
                bytes.len() * 100 < raw_bytes * 60,
                "{subtype:?} sine did not compress: {} vs {raw_bytes}",
                bytes.len()
            );
            assert_matches_wav(
                &sine,
                1,
                44_100,
                subtype,
                &bytes,
                &format!("sine {subtype:?}"),
            );
        }

        let noise = pseudo_noise(20_000, 42);
        let noise_flac = flac_bytes(&noise, 1, 48_000, Subtype::Pcm16).unwrap();
        let noise_raw = noise.len() * 2;
        let frames = noise.len().div_ceil(4096);
        println!(
            "FLAC noise pcm16: {} / {} bytes ({:.1}%)",
            noise_flac.len(),
            noise_raw,
            noise_flac.len() as f64 * 100.0 / noise_raw as f64
        );
        assert!(noise_flac.len() <= noise_raw + 42 + frames * 32);
        assert_matches_wav(&noise, 1, 48_000, Subtype::Pcm16, &noise_flac, "noise");

        // Direct subframe selection checks: constant, verbatim and fixed+Rice.
        let constant = flac_encode_subframe(&[7i64; 100], 16).finish();
        assert_eq!(constant[0], 0x00);
        let noise_q: Vec<i64> = noise
            .iter()
            .map(|&s| flac_quantize(s, Subtype::Pcm16))
            .collect();
        let noise_sub = flac_encode_subframe(&noise_q, 16).finish();
        assert_eq!(noise_sub[0], 0x02, "white noise should choose VERBATIM");
        let sine_q: Vec<i64> = sine
            .iter()
            .map(|&s| flac_quantize(s, Subtype::Pcm16))
            .collect();
        let sine_sub = flac_encode_subframe(&sine_q, 16).finish();
        let kind = (sine_sub[0] >> 1) & 0x3F;
        assert!(
            (0x08..=0x0C).contains(&kind),
            "sine subframe type {kind:#x}"
        );
    }

    #[test]
    fn flac_24bit_full_scale_mid_side_does_not_overflow() {
        let frames = 9000usize;
        let mut samples = Vec::with_capacity(frames * 2);
        for index in 0..frames {
            let left = match index % 4 {
                0 => 1.0,
                1 => -1.0,
                2 => 0.999_999,
                _ => -0.999_999,
            };
            let right = match index % 3 {
                0 => -1.0,
                1 => 1.0,
                _ => {
                    if index % 2 == 0 {
                        0.5
                    } else {
                        -0.5
                    }
                }
            };
            samples.push(left);
            samples.push(right);
        }
        let bytes = flac_bytes(&samples, 2, 48_000, Subtype::Pcm24).unwrap();
        let audio = assert_matches_wav(
            &samples,
            2,
            48_000,
            Subtype::Pcm24,
            &bytes,
            "24-bit full scale",
        );
        assert_eq!(audio.samples.len(), frames * 2);
        assert!(audio.samples.iter().any(|sample| sample.abs() > 0.999));
    }

    #[test]
    fn flac_rejects_invalid_inputs() {
        let err = flac_bytes(&[0.0, 0.0], 1, 44_100, Subtype::Float32).unwrap_err();
        assert_eq!(
            err,
            "FLAC is an integer lossless format; use subtype='pcm16' or 'pcm24'"
        );
        for channels in [0u16, 9] {
            let err = flac_bytes(&[0.0], channels, 44_100, Subtype::Pcm16).unwrap_err();
            assert!(err.contains("1 to 8 channels"), "{err}");
        }
        for rate in [0u32, 655_351] {
            let err = flac_bytes(&[0.0], 1, rate, Subtype::Pcm16).unwrap_err();
            assert!(err.contains("655350"), "{err}");
        }
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let err = flac_bytes(&[0.0, bad], 1, 44_100, Subtype::Pcm16).unwrap_err();
            assert!(err.contains("finite"), "{err}");
        }
        let err = flac_bytes(&[0.0; 3], 2, 44_100, Subtype::Pcm16).unwrap_err();
        assert!(err.contains("whole number"), "{err}");
    }

    #[test]
    fn aiff_roundtrip_matches_wav_across_subtypes_layouts_and_rates() {
        let rates = [8_000u32, 16_000, 44_100, 48_000, 96_000];
        let lengths = [1usize, 7, 101];
        for subtype in [Subtype::Pcm16, Subtype::Pcm24, Subtype::Float32] {
            for channels in [1u16, 2, 3] {
                for (index, &rate) in rates.iter().enumerate() {
                    let frames = lengths[(index + channels as usize) % lengths.len()];
                    let samples = test_signal(
                        frames,
                        channels as usize,
                        0xABCD + u64::from(rate) + u64::from(channels),
                    );
                    let bytes = aiff_bytes(&samples, channels, rate, subtype).unwrap();
                    let label = format!("{subtype:?} {channels}ch {rate}Hz {frames}f");
                    assert_matches_wav(&samples, channels, rate, subtype, &bytes, &label);
                    assert_eq!(&bytes[..4], b"FORM", "{label}");
                    if subtype == Subtype::Float32 {
                        assert_eq!(&bytes[8..12], b"AIFC", "{label}");
                        assert_eq!(&bytes[12..16], b"FVER", "{label}");
                        let position = bytes.windows(4).position(|w| w == b"fl32").unwrap();
                        assert_eq!(bytes[position + 4], 0x0C, "{label}");
                        assert_eq!(&bytes[position + 5..position + 17], b"IEEE 32-bit ");
                        assert_eq!(bytes[position + 17], 0, "{label}");
                    } else {
                        assert_eq!(&bytes[8..12], b"AIFF", "{label}");
                    }
                }
            }
        }
    }

    #[test]
    fn aiff_sample_rate_extended_encoding_is_exact_for_standard_rates() {
        for rate in [8_000u32, 16_000, 22_050, 44_100, 48_000, 96_000, 192_000] {
            let bytes = aiff_bytes(&[0.0], 1, rate, Subtype::Pcm24).unwrap();
            assert_eq!(&bytes[12..16], b"COMM");
            let extended = &bytes[28..38];
            let exponent = u16::from_be_bytes(extended[..2].try_into().unwrap());
            let mantissa = u64::from_be_bytes(extended[2..].try_into().unwrap());
            let value = mantissa as f64 * 2f64.powi(i32::from(exponent) - 16_383 - 63);
            assert_eq!(value as u32, rate, "{rate}");
            assert_eq!(decoded_bytes(&bytes).sample_rate, rate);
        }
    }

    #[test]
    fn aiff_clamps_out_of_range_and_pads_odd_ssnd_payloads() {
        for subtype in [Subtype::Pcm16, Subtype::Pcm24, Subtype::Float32] {
            let bytes = aiff_bytes(&[2.0, -2.0], 1, 8_000, subtype).unwrap();
            let decoded = decoded_bytes(&bytes);
            let wav = decoded_bytes(&wav_bytes(&[2.0, -2.0], 1, 8_000, subtype).unwrap());
            assert_eq!(decoded.samples, wav.samples, "{subtype:?}");
            assert!(decoded.samples.iter().all(|sample| sample.abs() <= 1.0));
        }
        let bytes = aiff_bytes(&[0.5], 1, 44_100, Subtype::Pcm24).unwrap();
        let form_size = u32::from_be_bytes(bytes[4..8].try_into().unwrap()) as usize;
        assert_eq!(form_size + 8, bytes.len());
        let ssnd = bytes.windows(4).position(|w| w == b"SSND").unwrap();
        let ssnd_len = u32::from_be_bytes(bytes[ssnd + 4..ssnd + 8].try_into().unwrap()) as usize;
        assert_eq!(ssnd_len, 8 + 3);
        assert_eq!(bytes[ssnd + 8 + ssnd_len], 0, "pad byte follows odd chunk");
        assert_eq!(bytes.last(), Some(&0));
    }

    #[test]
    fn aiff_layout_checks_limits_without_allocating() {
        for subtype in [Subtype::Pcm16, Subtype::Pcm24, Subtype::Float32] {
            assert!(aiff_layout(0, 0, 44_100, subtype).is_err());
            assert!(aiff_layout(0, 1, 0, subtype).is_err());
            assert!(aiff_layout(1, 2, 44_100, subtype).is_err());
            assert!(aiff_layout(usize::MAX, 1, 44_100, subtype).is_err());
        }
        let max_pcm16 = (u32::MAX as usize - 46) / 2;
        assert!(aiff_layout(max_pcm16, 1, 8_000, Subtype::Pcm16).is_ok());
        assert!(aiff_layout(max_pcm16 + 1, 1, 8_000, Subtype::Pcm16).is_err());
        let max_pcm24 = (u32::MAX as usize - 46) / 3;
        assert!(aiff_layout(max_pcm24, 1, 8_000, Subtype::Pcm24).is_ok());
        assert!(aiff_layout(max_pcm24 + 1, 1, 8_000, Subtype::Pcm24).is_err());
        let max_float = (u32::MAX as usize - 76) / 4;
        assert!(aiff_layout(max_float, 1, 8_000, Subtype::Float32).is_ok());
        assert!(aiff_layout(max_float + 1, 1, 8_000, Subtype::Float32).is_err());
    }

    #[test]
    fn aiff_rejects_invalid_inputs() {
        let err = aiff_bytes(&[0.0], 0, 44_100, Subtype::Pcm16).unwrap_err();
        assert!(err.contains("channels"), "{err}");
        let err = aiff_bytes(&[0.0], 1, 0, Subtype::Pcm16).unwrap_err();
        assert!(err.contains("sample_rate"), "{err}");
        let err = aiff_bytes(&[0.0; 3], 2, 44_100, Subtype::Pcm16).unwrap_err();
        assert!(err.contains("whole number"), "{err}");
        for subtype in [Subtype::Pcm16, Subtype::Pcm24, Subtype::Float32] {
            for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let err = aiff_bytes(&[0.0, bad], 1, 44_100, subtype).unwrap_err();
                assert!(err.contains("finite"), "{subtype:?}");
            }
        }
    }

    #[test]
    fn output_format_parses_paths_names_and_extension_errors() {
        assert_eq!(OutputFormat::from_path("a.wav"), Ok(OutputFormat::Wav));
        assert_eq!(OutputFormat::from_path("A.WAV"), Ok(OutputFormat::Wav));
        assert_eq!(OutputFormat::from_path("a.flac"), Ok(OutputFormat::Flac));
        assert_eq!(OutputFormat::from_path("a.FLAC"), Ok(OutputFormat::Flac));
        assert_eq!(OutputFormat::from_path("a.aif"), Ok(OutputFormat::Aiff));
        assert_eq!(OutputFormat::from_path("a.aiff"), Ok(OutputFormat::Aiff));
        assert_eq!(OutputFormat::from_path("a.aifc"), Ok(OutputFormat::Aiff));
        assert_eq!(
            OutputFormat::from_path("a.mp3").unwrap_err(),
            "Unsupported output format '.mp3'. Use .wav, .flac or .aiff"
        );
        assert_eq!(
            OutputFormat::from_path("noext").unwrap_err(),
            "Unsupported output format '.'. Use .wav, .flac or .aiff"
        );
        assert_eq!(OutputFormat::parse(None), Ok(OutputFormat::Wav));
        assert_eq!(OutputFormat::parse(Some("wav")), Ok(OutputFormat::Wav));
        assert_eq!(OutputFormat::parse(Some("flac")), Ok(OutputFormat::Flac));
        assert_eq!(OutputFormat::parse(Some("aiff")), Ok(OutputFormat::Aiff));
        assert_eq!(OutputFormat::parse(Some("aif")), Ok(OutputFormat::Aiff));
        assert!(OutputFormat::parse(Some("mp3")).is_err());
        assert_eq!(OutputFormat::Wav.name(), "wav");
        assert_eq!(OutputFormat::Flac.name(), "flac");
        assert_eq!(OutputFormat::Aiff.name(), "aiff");
    }

    #[test]
    fn encode_bytes_dispatches_to_each_encoder() {
        let samples = test_signal(300, 2, 7);
        assert_eq!(
            encode_bytes(&samples, 2, 44_100, Subtype::Pcm16, OutputFormat::Wav).unwrap(),
            wav_bytes(&samples, 2, 44_100, Subtype::Pcm16).unwrap()
        );
        assert_eq!(
            encode_bytes(&samples, 2, 44_100, Subtype::Pcm24, OutputFormat::Flac).unwrap(),
            flac_bytes(&samples, 2, 44_100, Subtype::Pcm24).unwrap()
        );
        assert_eq!(
            encode_bytes(&samples, 2, 44_100, Subtype::Float32, OutputFormat::Aiff).unwrap(),
            aiff_bytes(&samples, 2, 44_100, Subtype::Float32).unwrap()
        );
    }

    #[test]
    fn write_auto_detects_wav_flac_and_aiff_extensions() {
        let dir = std::env::temp_dir().join(format!("sound_rs_formats_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let cases = [
            ("out.wav", Subtype::Pcm16, OutputFormat::Wav),
            ("out.flac", Subtype::Pcm16, OutputFormat::Flac),
            ("out.FLAC", Subtype::Pcm24, OutputFormat::Flac),
            ("out.aiff", Subtype::Pcm24, OutputFormat::Aiff),
            ("out.aif", Subtype::Float32, OutputFormat::Aiff),
            ("out.aifc", Subtype::Pcm16, OutputFormat::Aiff),
        ];
        let samples = test_signal(1000, 2, 123);
        for (name, subtype, format) in cases {
            let path = dir.join(name);
            write(path.to_str().unwrap(), &samples, 2, 44_100, subtype).unwrap();
            let bytes = std::fs::read(&path).unwrap();
            let expected = encode_bytes(&samples, 2, 44_100, subtype, format).unwrap();
            assert_eq!(bytes, expected, "{name}");
            assert_matches_wav(
                &samples,
                2,
                44_100,
                subtype,
                &bytes,
                &format!("{name} write"),
            );
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn write_rejects_invalid_audio_without_touching_destinations() {
        let dir = std::env::temp_dir().join(format!("sound_rs_bad_formats_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let keep = b"keep this file";
        let cases: [(&str, Vec<f32>, u16, u32, Subtype); 8] = [
            ("bad.flac", vec![0.0, f32::NAN], 1, 44_100, Subtype::Pcm16),
            (
                "bad-float.flac",
                vec![0.0, 0.0],
                1,
                44_100,
                Subtype::Float32,
            ),
            ("bad-rate.flac", vec![0.0], 1, 0, Subtype::Pcm16),
            ("bad-channels.flac", vec![0.0], 9, 44_100, Subtype::Pcm16),
            (
                "bad.aiff",
                vec![0.0, f32::INFINITY],
                1,
                44_100,
                Subtype::Pcm24,
            ),
            ("bad-frames.aiff", vec![0.0, 0.0], 3, 44_100, Subtype::Pcm16),
            ("bad-rate.aiff", vec![0.0], 1, 0, Subtype::Float32),
            ("bad.wav", vec![0.0, f32::NAN], 1, 44_100, Subtype::Pcm16),
        ];
        for (name, samples, channels, rate, subtype) in cases {
            let path = dir.join(name);
            std::fs::write(&path, keep).unwrap();
            let err = write(path.to_str().unwrap(), &samples, channels, rate, subtype).unwrap_err();
            assert_eq!(err.code(), "usage", "{name}");
            assert_eq!(std::fs::read(&path).unwrap(), keep, "{name}");
        }
        let path = dir.join("keep.mp3");
        std::fs::write(&path, keep).unwrap();
        let err = write(path.to_str().unwrap(), &[0.0], 1, 44_100, Subtype::Pcm16).unwrap_err();
        assert_eq!(err.code(), "usage");
        assert!(err.to_string().contains("Unsupported output format"));
        assert_eq!(std::fs::read(&path).unwrap(), keep);
        for name in ["dir.flac", "dir.aiff"] {
            let sub = dir.join(name);
            std::fs::create_dir(&sub).unwrap();
            let err = write(sub.to_str().unwrap(), &[0.0], 1, 44_100, Subtype::Pcm16).unwrap_err();
            assert_eq!(err.code(), "io", "{name}");
            assert!(err.to_string().contains(sub.to_str().unwrap()), "{name}");
        }
        std::fs::remove_dir_all(&dir).ok();
    }
}
