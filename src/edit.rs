//! Frame-first array editing and level analysis.
//!
//! Every operation works on interleaved float32 samples with an explicit frame
//! count (`samples.len() / channels`) and returns a new buffer. Lengths are in
//! frames; inputs are never mutated. Non-finite input samples are rejected so
//! levels and normalization cannot silently propagate NaN/Inf.

use std::f64::consts::{FRAC_PI_2, FRAC_PI_4};

pub(crate) fn non_finite_error(index: usize, sample: f32) -> String {
    format!("Audio contains a non-finite sample at flat index {index}: {sample}")
}

pub(crate) fn check_finite(samples: &[f32]) -> Result<(), String> {
    let (chunks, remainder) = samples.as_chunks::<64>();
    for (chunk_index, chunk) in chunks.iter().enumerate() {
        if !chunk.iter().all(|sample| sample.is_finite()) {
            for (offset, &sample) in chunk.iter().enumerate() {
                if !sample.is_finite() {
                    return Err(non_finite_error(chunk_index * 64 + offset, sample));
                }
            }
        }
    }
    if !remainder.iter().all(|sample| sample.is_finite()) {
        let base = chunks.len() * 64;
        for (offset, &sample) in remainder.iter().enumerate() {
            if !sample.is_finite() {
                return Err(non_finite_error(base + offset, sample));
            }
        }
    }
    Ok(())
}

fn max_abs(samples: &[f32]) -> f32 {
    let (chunks, remainder) = samples.as_chunks::<4>();
    let (mut m0, mut m1, mut m2, mut m3) = (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
    for chunk in chunks {
        m0 = m0.max(chunk[0].abs());
        m1 = m1.max(chunk[1].abs());
        m2 = m2.max(chunk[2].abs());
        m3 = m3.max(chunk[3].abs());
    }
    let mut peak = m0.max(m1).max(m2).max(m3);
    for &sample in remainder {
        peak = peak.max(sample.abs());
    }
    peak
}

fn frames_of(samples: &[f32], channels: usize) -> Result<usize, String> {
    if channels == 0 || !samples.len().is_multiple_of(channels) {
        return Err("Audio buffer length must be a multiple of its channel count".to_string());
    }
    Ok(samples.len() / channels)
}

fn validate_trim_range(
    frames: usize,
    start: i64,
    end: Option<i64>,
) -> Result<(usize, usize), String> {
    if start < 0 {
        return Err("start must be non-negative".to_string());
    }
    let start = usize::try_from(start).map_err(|_| "start is too large".to_string())?;
    let end = match end {
        None => frames,
        Some(end) if end < 0 => return Err("end must be non-negative".to_string()),
        Some(end) => usize::try_from(end).map_err(|_| "end is too large".to_string())?,
    };
    if start > frames {
        return Err(format!(
            "start ({start}) is past the {frames}-frame end of the audio"
        ));
    }
    if end < start {
        return Err(format!(
            "end ({end}) must be greater than or equal to start ({start})"
        ));
    }
    if end > frames {
        return Err(format!(
            "end ({end}) is past the {frames}-frame end of the audio"
        ));
    }
    Ok((start, end))
}

/// Keeps the half-open frame range `[start, end)`, with `end` defaulting to the
/// current frame count. Trims the owned buffer in place after validation.
pub(crate) fn trim_in_place(
    samples: &mut Vec<f32>,
    channels: usize,
    start: i64,
    end: Option<i64>,
) -> Result<(), String> {
    let frames = frames_of(samples, channels)?;
    check_finite(samples)?;
    let (start, end) = validate_trim_range(frames, start, end)?;
    samples.truncate(end * channels);
    if start > 0 {
        samples.drain(..start * channels);
    }
    // Trimming in place reuses the copied buffer, but a short slice of a long
    // recording should not pin the whole allocation until the array is freed.
    if samples.capacity() > samples.len().saturating_mul(2).saturating_add(4096) {
        samples.shrink_to_fit();
    }
    Ok(())
}

/// Copies only the selected frame range out of a borrowed buffer.
#[cfg(any(feature = "numpy", test))]
pub(crate) fn trim_slice(
    samples: &[f32],
    channels: usize,
    start: i64,
    end: Option<i64>,
) -> Result<Vec<f32>, String> {
    let frames = frames_of(samples, channels)?;
    check_finite(samples)?;
    let (start, end) = validate_trim_range(frames, start, end)?;
    let range = &samples[start * channels..end * channels];
    let mut out = Vec::new();
    out.try_reserve_exact(range.len())
        .map_err(|_| "Cannot allocate trimmed audio buffer".to_string())?;
    out.extend_from_slice(range);
    Ok(out)
}

/// Slice-copy wrapper used by pure Rust tests.
#[cfg(test)]
pub(crate) fn trim(
    samples: &[f32],
    channels: usize,
    start: i64,
    end: Option<i64>,
) -> Result<Vec<f32>, String> {
    let mut out = samples.to_vec();
    trim_in_place(&mut out, channels, start, end)?;
    Ok(out)
}

/// Concatenates clips in order. Every clip must have the same channel count.
#[cfg(test)]
pub(crate) fn join(parts: &[(&[f32], usize)]) -> Result<Vec<f32>, String> {
    let Some(((first, first_channels), rest)) = parts.split_first() else {
        return Err("join requires at least one array".to_string());
    };
    if *first_channels == 0 {
        return Err("Channel count must be positive".to_string());
    }
    let channels = *first_channels;
    frames_of(first, channels)?;
    check_finite(first)?;
    let mut total = first.len();
    for (samples, part_channels) in rest {
        frames_of(samples, *part_channels)?;
        if *part_channels != channels {
            return Err(format!(
                "All arrays must have the same channel count (expected {channels}, got {part_channels})"
            ));
        }
        check_finite(samples)?;
        total = total
            .checked_add(samples.len())
            .ok_or_else(|| "Cannot allocate joined audio buffer".to_string())?;
    }
    let mut out = Vec::new();
    out.try_reserve_exact(total)
        .map_err(|_| "Cannot allocate joined audio buffer".to_string())?;
    out.extend_from_slice(first);
    for (samples, _) in rest {
        out.extend_from_slice(samples);
    }
    Ok(out)
}

/// Applies a gain in decibels in place: `factor = 10^(db/20)`.
pub(crate) fn gain_in_place(samples: &mut [f32], db: f64) -> Result<(), String> {
    if !db.is_finite() {
        return Err("Gain in dB must be finite".to_string());
    }
    let factor = 10f64.powf(db / 20.0);
    if !factor.is_finite() {
        return Err(format!("Gain of {db} dB is too large"));
    }
    // Scaling finite float32 samples by a factor <= 1.0 can never overflow.
    let may_overflow = factor > 1.0;
    let (chunks, remainder) = samples.as_chunks_mut::<64>();
    for (chunk_index, chunk) in chunks.iter_mut().enumerate() {
        if !chunk.iter().all(|sample| sample.is_finite()) {
            let base = chunk_index * 64;
            for (offset, &sample) in chunk.iter().enumerate() {
                if !sample.is_finite() {
                    return Err(non_finite_error(base + offset, sample));
                }
            }
        }
        for sample in chunk.iter_mut() {
            *sample = (*sample as f64 * factor) as f32;
        }
        if may_overflow && !chunk.iter().all(|sample| sample.is_finite()) {
            return Err(format!("Gain of {db} dB overflows float32 samples"));
        }
    }
    if !remainder.iter().all(|sample| sample.is_finite()) {
        let base = chunks.len() * 64;
        for (offset, &sample) in remainder.iter().enumerate() {
            if !sample.is_finite() {
                return Err(non_finite_error(base + offset, sample));
            }
        }
    }
    for sample in remainder.iter_mut() {
        *sample = (*sample as f64 * factor) as f32;
    }
    if may_overflow && !remainder.iter().all(|sample| sample.is_finite()) {
        return Err(format!("Gain of {db} dB overflows float32 samples"));
    }
    Ok(())
}

/// Slice-copy wrapper around `gain_in_place`, for pure Rust tests.
#[cfg(test)]
pub(crate) fn gain(samples: &[f32], db: f64) -> Result<Vec<f32>, String> {
    let mut out = samples.to_vec();
    gain_in_place(&mut out, db)?;
    Ok(out)
}

/// Linear fade in over the first `fade_in` frames and fade out over the last
/// `fade_out` frames, applied in place. Both curves reach exactly 0 and 1; a
/// single-frame fade mutes that frame.
pub(crate) fn fade_in_place(
    samples: &mut [f32],
    channels: usize,
    fade_in: i64,
    fade_out: i64,
) -> Result<(), String> {
    let frames = frames_of(samples, channels)?;
    if fade_in < 0 || fade_out < 0 {
        return Err("fade_in and fade_out must be non-negative".to_string());
    }
    let fade_in = usize::try_from(fade_in).map_err(|_| "fade_in is too large".to_string())?;
    let fade_out = usize::try_from(fade_out).map_err(|_| "fade_out is too large".to_string())?;
    let span = fade_in
        .checked_add(fade_out)
        .ok_or_else(|| "fade lengths are too large".to_string())?;
    if span > frames {
        return Err(format!(
            "fade_in + fade_out ({span}) exceeds the {frames}-frame audio length"
        ));
    }
    check_finite(samples)?;
    let fade_out_start = frames - fade_out;
    if fade_in > 0 {
        for frame in 0..fade_in {
            let factor = if fade_in == 1 {
                0.0
            } else {
                frame as f64 / (fade_in - 1) as f64
            };
            let start = frame * channels;
            for sample in &mut samples[start..start + channels] {
                *sample = (*sample as f64 * factor) as f32;
            }
        }
    }
    if fade_out > 0 {
        for frame in fade_out_start..frames {
            let factor = if fade_out == 1 {
                0.0
            } else {
                (frames - 1 - frame) as f64 / (fade_out - 1) as f64
            };
            let start = frame * channels;
            for sample in &mut samples[start..start + channels] {
                *sample = (*sample as f64 * factor) as f32;
            }
        }
    }
    Ok(())
}

/// Slice-copy wrapper around `fade_in_place`, for pure Rust tests.
#[cfg(test)]
pub(crate) fn fade(
    samples: &[f32],
    channels: usize,
    fade_in: i64,
    fade_out: i64,
) -> Result<Vec<f32>, String> {
    let mut out = samples.to_vec();
    fade_in_place(&mut out, channels, fade_in, fade_out)?;
    Ok(out)
}

/// Scales the audio in place so its absolute peak equals `target_peak` (linear
/// full-scale amplitude). Silence is left unchanged.
pub(crate) fn normalize_in_place(samples: &mut [f32], target_peak: f64) -> Result<(), String> {
    let target = target_peak as f32;
    if !target_peak.is_finite() || target_peak <= 0.0 || !target.is_finite() || target <= 0.0 {
        return Err("target_peak must be finite and positive in the float32 range".to_string());
    }
    // Pass 1: validate finiteness and find the peak while each chunk is hot in L1.
    let mut peak = 0.0_f32;
    let (chunks, remainder) = samples.as_chunks::<64>();
    for (chunk_index, chunk) in chunks.iter().enumerate() {
        if !chunk.iter().all(|sample| sample.is_finite()) {
            let base = chunk_index * 64;
            for (offset, &sample) in chunk.iter().enumerate() {
                if !sample.is_finite() {
                    return Err(non_finite_error(base + offset, sample));
                }
            }
        }
        peak = peak.max(max_abs(chunk));
    }
    if !remainder.iter().all(|sample| sample.is_finite()) {
        let base = chunks.len() * 64;
        for (offset, &sample) in remainder.iter().enumerate() {
            if !sample.is_finite() {
                return Err(non_finite_error(base + offset, sample));
            }
        }
    }
    peak = peak.max(max_abs(remainder));
    if peak == 0.0 {
        return Ok(());
    }
    let factor = target as f64 / peak as f64;
    // Since every |sample| <= peak, checking the scaled peak once guarantees no
    // sample can overflow float32 during Pass 2.
    if !((peak as f64 * factor) as f32).is_finite() {
        return Err(format!(
            "target_peak {target_peak} is too large for float32 output"
        ));
    }
    for sample in samples.iter_mut() {
        *sample = (*sample as f64 * factor) as f32;
    }
    Ok(())
}

/// Slice-copy wrapper around `normalize_in_place`, for pure Rust tests.
#[cfg(test)]
pub(crate) fn normalize(samples: &[f32], target_peak: f64) -> Result<Vec<f32>, String> {
    let mut out = samples.to_vec();
    normalize_in_place(&mut out, target_peak)?;
    Ok(out)
}

/// File-level edit request shared by `soundrs edit` and the MCP `edit_audio` tool.
/// Times are seconds; the operation order is trim, gain, fade, normalize.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct FileEditOptions {
    pub start_seconds: f64,
    pub end_seconds: Option<f64>,
    pub gain_db: Option<f64>,
    pub fade_in_seconds: f64,
    pub fade_out_seconds: f64,
    pub normalize_peak: Option<f64>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct FileEditSummary {
    pub frames: usize,
    pub duration_seconds: f64,
    pub peak: f64,
    pub rms: f64,
}

fn seconds_to_frames(seconds: f64, rate: u32, name: &str) -> Result<i64, String> {
    if !seconds.is_finite() || seconds < 0.0 {
        return Err(format!("{name} must be finite and non-negative"));
    }
    let frames = (seconds * rate as f64).round();
    if frames > i64::MAX as f64 {
        Err(format!("{name} is too large"))
    } else {
        Ok(frames as i64)
    }
}

/// Applies trim → gain → fade → normalize to decoded samples in place and
/// returns the resulting frame count and levels.
pub(crate) fn apply_options(
    samples: &mut Vec<f32>,
    channels: u16,
    rate: u32,
    options: &FileEditOptions,
) -> Result<FileEditSummary, String> {
    if channels == 0 || rate == 0 {
        return Err("channels and sample_rate must be positive".to_string());
    }
    let start = seconds_to_frames(options.start_seconds, rate, "start_seconds")?;
    let end = match options.end_seconds {
        Some(seconds) => Some(seconds_to_frames(seconds, rate, "end_seconds")?),
        None => None,
    };
    let fade_in = seconds_to_frames(options.fade_in_seconds, rate, "fade_in_seconds")?;
    let fade_out = seconds_to_frames(options.fade_out_seconds, rate, "fade_out_seconds")?;
    let channels = channels as usize;
    trim_in_place(samples, channels, start, end)?;
    if let Some(db) = options.gain_db {
        gain_in_place(samples, db)?;
    }
    if fade_in != 0 || fade_out != 0 {
        fade_in_place(samples, channels, fade_in, fade_out)?;
    }
    if let Some(target_peak) = options.normalize_peak {
        normalize_in_place(samples, target_peak)?;
    }
    let frames = samples.len() / channels;
    Ok(FileEditSummary {
        frames,
        duration_seconds: frames as f64 / rate as f64,
        peak: peak(samples)?,
        rms: rms(samples)?,
    })
}

/// Maximum absolute sample across every frame and channel; 0.0 for empty audio.
/// Returned as f64 so the exact float32 magnitude is preserved by Python float.
pub(crate) fn peak(samples: &[f32]) -> Result<f64, String> {
    check_finite(samples)?;
    Ok(max_abs(samples) as f64)
}

/// Root mean square over every frame and channel, accumulated in f64; 0.0 for
/// empty audio. The unrounded f64 result is returned to Python.
pub(crate) fn rms(samples: &[f32]) -> Result<f64, String> {
    if samples.is_empty() {
        return Ok(0.0);
    }
    check_finite(samples)?;
    let (chunks, remainder) = samples.as_chunks::<4>();
    let (mut s0, mut s1, mut s2, mut s3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    for chunk in chunks {
        let v0 = chunk[0] as f64;
        let v1 = chunk[1] as f64;
        let v2 = chunk[2] as f64;
        let v3 = chunk[3] as f64;
        s0 += v0 * v0;
        s1 += v1 * v1;
        s2 += v2 * v2;
        s3 += v3 * v3;
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    for &sample in remainder {
        let value = sample as f64;
        sum += value * value;
    }
    let value = (sum / samples.len() as f64).sqrt();
    if !value.is_finite() {
        return Err("RMS is not representable in float64".to_string());
    }
    Ok(value)
}

/// Peak over a non-contiguous NumPy view without copying it into a Vec.
#[cfg(any(feature = "numpy", test))]
pub(crate) fn peak_iter<I: IntoIterator<Item = f32>>(samples: I) -> Result<f64, String> {
    let mut peak = 0.0_f32;
    for (index, sample) in samples.into_iter().enumerate() {
        if !sample.is_finite() {
            return Err(non_finite_error(index, sample));
        }
        peak = peak.max(sample.abs());
    }
    Ok(peak as f64)
}

/// RMS over a non-contiguous NumPy view without copying it into a Vec.
#[cfg(any(feature = "numpy", test))]
pub(crate) fn rms_iter<I: IntoIterator<Item = f32>>(samples: I) -> Result<f64, String> {
    let mut sum = 0.0_f64;
    let mut count = 0usize;
    for (index, sample) in samples.into_iter().enumerate() {
        if !sample.is_finite() {
            return Err(non_finite_error(index, sample));
        }
        let value = sample as f64;
        sum += value * value;
        count += 1;
    }
    if count == 0 {
        return Ok(0.0);
    }
    let value = (sum / count as f64).sqrt();
    if !value.is_finite() {
        return Err("RMS is not representable in float64".to_string());
    }
    Ok(value)
}

fn gain_factor(db: f64) -> Result<f64, String> {
    if !db.is_finite() {
        return Err("Gain in dB must be finite".to_string());
    }
    let factor = 10f64.powf(db / 20.0);
    if !factor.is_finite() {
        return Err(format!("Gain of {db} dB is too large"));
    }
    Ok(factor)
}

fn alloc_f32(len: usize, what: &str) -> Result<Vec<f32>, String> {
    let mut out = Vec::new();
    out.try_reserve_exact(len)
        .map_err(|_| format!("Cannot allocate {what}"))?;
    Ok(out)
}

fn alloc_f64(len: usize, what: &str) -> Result<Vec<f64>, String> {
    let mut out = Vec::new();
    out.try_reserve_exact(len)
        .map_err(|_| format!("Cannot allocate {what}"))?;
    out.resize(len, 0.0);
    Ok(out)
}

fn checked_sample_len(frames: usize, channels: usize, what: &str) -> Result<usize, String> {
    frames
        .checked_mul(channels)
        .ok_or_else(|| format!("Cannot allocate {what}"))
}

/// Mixes one or more clips into a single buffer.
///
/// Each track is `(samples, channels, gain_db)`. The output has the largest
/// channel count among the tracks and the largest frame count; shorter tracks
/// are zero-padded. Mono tracks are upmixed to every output channel; any other
/// channel count must match the output channel count.
///
/// Accumulation happens in f64 and every output sample must be representable in
/// float32. When `normalize_output` is true, a non-silent mix is normalized to a
/// peak of `1.0` (matching `normalize(mixed, 1.0)`); silence stays silent.
#[allow(dead_code)]
pub(crate) fn mix(
    tracks: &[(&[f32], usize, f64)],
    normalize_output: bool,
) -> Result<(Vec<f32>, usize), String> {
    if tracks.is_empty() {
        return Err("mix requires at least one array".to_string());
    }
    let mut out_channels = 0usize;
    let mut out_frames = 0usize;
    let mut factors = Vec::with_capacity(tracks.len());
    for &(samples, channels, gain_db) in tracks {
        let frames = frames_of(samples, channels)?;
        check_finite(samples)?;
        factors.push(gain_factor(gain_db)?);
        out_channels = out_channels.max(channels);
        out_frames = out_frames.max(frames);
    }
    for &(_, channels, _) in tracks {
        if channels != out_channels && channels != 1 {
            return Err(format!(
                "Cannot mix arrays with incompatible channel counts: expected {out_channels} or 1 channel, got {channels}"
            ));
        }
    }
    let len = checked_sample_len(out_frames, out_channels, "mix buffer")?;
    let mut acc = alloc_f64(len, "mix buffer")?;
    for (&(samples, channels, _), &factor) in tracks.iter().zip(&factors) {
        let frames = samples.len() / channels;
        for frame in 0..frames {
            let src = frame * channels;
            let dst = frame * out_channels;
            if channels == 1 {
                let value = samples[src] as f64 * factor;
                for dst_sample in &mut acc[dst..dst + out_channels] {
                    *dst_sample += value;
                }
            } else {
                for (dst_sample, &src_sample) in acc[dst..dst + out_channels]
                    .iter_mut()
                    .zip(&samples[src..src + channels])
                {
                    *dst_sample += src_sample as f64 * factor;
                }
            }
        }
    }
    let mut out = alloc_f32(len, "mix buffer")?;
    for (index, &value) in acc.iter().enumerate() {
        let sample = value as f32;
        if !sample.is_finite() {
            return Err(format!(
                "Mixed audio overflows float32 samples at flat index {index}"
            ));
        }
        out.push(sample);
    }
    if normalize_output {
        normalize_in_place(&mut out, 1.0)?;
    }
    Ok((out, out_channels))
}

/// Places `over` on top of `base` starting at `offset_frames`.
///
/// The output has `max(base_ch, over_ch)` channels (matching channel counts or
/// one mono side, which is upmixed to every output channel) and extends to the
/// later of `base`'s end and `offset_frames + over_frames`. `over` is scaled by
/// `gain_db`, accumulated in f64, and every output sample must stay finite in
/// float32.
#[allow(dead_code)]
pub(crate) fn overlay(
    base: &[f32],
    base_ch: usize,
    over: &[f32],
    over_ch: usize,
    offset_frames: usize,
    gain_db: f64,
) -> Result<(Vec<f32>, usize), String> {
    let base_frames = frames_of(base, base_ch)?;
    let over_frames = frames_of(over, over_ch)?;
    check_finite(base)?;
    check_finite(over)?;
    if base_ch != over_ch && base_ch != 1 && over_ch != 1 {
        return Err(format!(
            "Cannot overlay arrays with incompatible channel counts: {base_ch} and {over_ch} (must match or one must be mono)"
        ));
    }
    let factor = gain_factor(gain_db)?;
    let out_channels = base_ch.max(over_ch);
    let over_end = offset_frames
        .checked_add(over_frames)
        .ok_or_else(|| "Cannot allocate overlay buffer: offset_frames is too large".to_string())?;
    let out_frames = base_frames.max(over_end);
    let len = checked_sample_len(out_frames, out_channels, "overlay buffer")?;
    let mut acc = alloc_f64(len, "overlay buffer")?;
    for frame in 0..base_frames {
        let src = frame * base_ch;
        let dst = frame * out_channels;
        if base_ch == 1 {
            let value = base[src] as f64;
            for dst_sample in &mut acc[dst..dst + out_channels] {
                *dst_sample += value;
            }
        } else {
            for (dst_sample, &src_sample) in acc[dst..dst + out_channels]
                .iter_mut()
                .zip(&base[src..src + base_ch])
            {
                *dst_sample += src_sample as f64;
            }
        }
    }
    for frame in 0..over_frames {
        let src = frame * over_ch;
        let dst = (offset_frames + frame) * out_channels;
        if over_ch == 1 {
            let value = over[src] as f64 * factor;
            for dst_sample in &mut acc[dst..dst + out_channels] {
                *dst_sample += value;
            }
        } else {
            for (dst_sample, &src_sample) in acc[dst..dst + out_channels]
                .iter_mut()
                .zip(&over[src..src + over_ch])
            {
                *dst_sample += src_sample as f64 * factor;
            }
        }
    }
    let mut out = alloc_f32(len, "overlay buffer")?;
    for (index, &value) in acc.iter().enumerate() {
        let sample = value as f32;
        if !sample.is_finite() {
            return Err(format!(
                "Overlay overflows float32 samples at flat index {index}"
            ));
        }
        out.push(sample);
    }
    Ok((out, out_channels))
}

/// Fade shape used by [`crossfade`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub(crate) enum CrossfadeCurve {
    /// `cos`/`sin` gains that keep the summed power constant.
    EqualPower,
    /// Linear gains that sum to one.
    Linear,
}

/// Joins `a` and `b` with a `fade_frames`-frame crossfade overlap.
///
/// The last `fade_frames` frames of `a` are mixed with the first `fade_frames`
/// frames of `b`; `fade_frames` must not exceed either clip's length. With
/// `fade_frames == 0` this is a plain concatenation. Overlap progress runs from
/// `t = 0.0` (full `a`) to `t = 1.0` (full `b`), or `t = 0.5` for a one-frame
/// overlap.
#[allow(dead_code)]
pub(crate) fn crossfade(
    a: &[f32],
    b: &[f32],
    channels: usize,
    fade_frames: usize,
    curve: CrossfadeCurve,
) -> Result<Vec<f32>, String> {
    let a_frames = frames_of(a, channels)?;
    let b_frames = frames_of(b, channels)?;
    check_finite(a)?;
    check_finite(b)?;
    if fade_frames > a_frames {
        return Err(format!(
            "fade_frames ({fade_frames}) exceeds the {a_frames}-frame length of the first clip"
        ));
    }
    if fade_frames > b_frames {
        return Err(format!(
            "fade_frames ({fade_frames}) exceeds the {b_frames}-frame length of the second clip"
        ));
    }
    let out_frames = a_frames
        .checked_add(b_frames)
        .and_then(|total| total.checked_sub(fade_frames))
        .ok_or_else(|| "Cannot allocate crossfade buffer".to_string())?;
    let len = checked_sample_len(out_frames, channels, "crossfade buffer")?;
    let mut out = alloc_f32(len, "crossfade buffer")?;
    let a_keep = a_frames - fade_frames;
    out.extend_from_slice(&a[..a_keep * channels]);
    for frame in 0..fade_frames {
        let t = if fade_frames == 1 {
            0.5
        } else {
            frame as f64 / (fade_frames - 1) as f64
        };
        let (out_gain, in_gain) = match curve {
            CrossfadeCurve::Linear => (1.0 - t, t),
            CrossfadeCurve::EqualPower => ((t * FRAC_PI_2).cos(), (t * FRAC_PI_2).sin()),
        };
        let a_start = (a_keep + frame) * channels;
        let b_start = frame * channels;
        for (&a_sample, &b_sample) in a[a_start..a_start + channels]
            .iter()
            .zip(&b[b_start..b_start + channels])
        {
            let value = (a_sample as f64 * out_gain + b_sample as f64 * in_gain) as f32;
            if !value.is_finite() {
                return Err(format!(
                    "Crossfade overflows float32 samples at flat index {}",
                    out.len()
                ));
            }
            out.push(value);
        }
    }
    out.extend_from_slice(&b[fade_frames * channels..]);
    Ok(out)
}

/// Reverses frame order while keeping each frame's channel order intact.
#[allow(dead_code)]
pub(crate) fn reverse(samples: &[f32], channels: usize) -> Result<Vec<f32>, String> {
    let frames = frames_of(samples, channels)?;
    check_finite(samples)?;
    let mut out = alloc_f32(samples.len(), "reversed audio buffer")?;
    for frame in (0..frames).rev() {
        let start = frame * channels;
        out.extend_from_slice(&samples[start..start + channels]);
    }
    Ok(out)
}

/// Folds any channel count down to mono by averaging each frame's channels.
#[allow(dead_code)]
pub(crate) fn to_mono(samples: &[f32], channels: usize) -> Result<Vec<f32>, String> {
    let frames = frames_of(samples, channels)?;
    check_finite(samples)?;
    let mut out = alloc_f32(frames, "mono audio buffer")?;
    if channels == 1 {
        out.extend_from_slice(samples);
        return Ok(out);
    }
    for frame in samples.chunks_exact(channels) {
        let sum: f64 = frame.iter().map(|&sample| sample as f64).sum();
        let value = (sum / channels as f64) as f32;
        if !value.is_finite() {
            return Err(format!(
                "Mono fold overflows float32 samples at flat index {}",
                out.len()
            ));
        }
        out.push(value);
    }
    Ok(out)
}

/// Converts mono audio to stereo by duplicating it, or copies stereo audio
/// unchanged. Multi-channel input is rejected rather than silently dropped.
#[allow(dead_code)]
pub(crate) fn to_stereo(samples: &[f32], channels: usize) -> Result<Vec<f32>, String> {
    let frames = frames_of(samples, channels)?;
    if channels != 1 && channels != 2 {
        return Err("to_stereo expects 1 or 2 channels".to_string());
    }
    check_finite(samples)?;
    let len = checked_sample_len(frames, 2, "stereo audio buffer")?;
    let mut out = alloc_f32(len, "stereo audio buffer")?;
    if channels == 2 {
        out.extend_from_slice(samples);
    } else {
        for &sample in samples {
            out.push(sample);
            out.push(sample);
        }
    }
    Ok(out)
}

/// Constant-power pan from mono or stereo to stereo.
///
/// `position` spans `-1.0` (hard left) through `0.0` (center) to `+1.0` (hard
/// right) and must be finite. Mono input uses the equal-power angle
/// `theta = (position + 1) * pi/4`: `L = s * cos(theta)`, `R = s * sin(theta)`,
/// so center yields `s / sqrt(2)` in each channel and hard left is fully left.
///
/// Stereo input uses a unity-at-center balance: `position == 0.0` is an exact
/// pass-through; `position < 0.0` keeps `L` at unity and attenuates `R` by
/// `sin((1 + position) * pi/2)`; `position > 0.0` keeps `R` at unity and
/// attenuates `L` by `sin((1 - position) * pi/2)`. Thus hard left mutes `R` and
/// hard right mutes `L`.
#[allow(dead_code)]
pub(crate) fn pan(samples: &[f32], channels: usize, position: f64) -> Result<Vec<f32>, String> {
    let frames = frames_of(samples, channels)?;
    if channels != 1 && channels != 2 {
        return Err("pan expects 1 or 2 channels".to_string());
    }
    if !position.is_finite() || !(-1.0..=1.0).contains(&position) {
        return Err("position must be finite and between -1.0 and 1.0".to_string());
    }
    check_finite(samples)?;
    let len = checked_sample_len(frames, 2, "panned audio buffer")?;
    let mut out = alloc_f32(len, "panned audio buffer")?;
    if channels == 1 {
        let theta = (position + 1.0) * FRAC_PI_4;
        let left_gain = theta.cos();
        let right_gain = theta.sin();
        for &sample in samples {
            let value = sample as f64;
            out.push((value * left_gain) as f32);
            out.push((value * right_gain) as f32);
        }
    } else {
        let (left_gain, right_gain) = if position < 0.0 {
            (1.0, ((1.0 + position) * FRAC_PI_2).sin())
        } else if position > 0.0 {
            (((1.0 - position) * FRAC_PI_2).sin(), 1.0)
        } else {
            (1.0, 1.0)
        };
        for frame in samples.as_chunks::<2>().0 {
            out.push((frame[0] as f64 * left_gain) as f32);
            out.push((frame[1] as f64 * right_gain) as f32);
        }
    }
    Ok(out)
}

/// Resamples interleaved audio from `src_rate` to `dst_rate`, validating the
/// buffer and rates before delegating to the shared resampler.
#[allow(dead_code)]
pub(crate) fn resample(
    samples: &[f32],
    channels: usize,
    src_rate: u32,
    dst_rate: u32,
) -> Result<Vec<f32>, String> {
    if src_rate == 0 || dst_rate == 0 {
        return Err("src_rate and dst_rate must be positive".to_string());
    }
    frames_of(samples, channels)?;
    check_finite(samples)?;
    crate::audio::resample_all(samples, src_rate, dst_rate, channels)
}

/// Changes playback speed without changing pitch, tape-style: `speed = 2.0`
/// halves the frame count and `speed = 0.5` doubles it.
///
/// `speed` must be finite and within `0.0625..=16.0` (1/16x to 16x). A speed of
/// `1.0` returns a validated copy.
#[allow(dead_code)]
pub(crate) fn change_speed(
    samples: &[f32],
    channels: usize,
    speed: f64,
) -> Result<Vec<f32>, String> {
    frames_of(samples, channels)?;
    if !speed.is_finite() || !(0.0625..=16.0).contains(&speed) {
        return Err("speed must be finite and between 0.0625 and 16.0".to_string());
    }
    check_finite(samples)?;
    if speed == 1.0 {
        let mut out = alloc_f32(samples.len(), "speed-changed audio buffer")?;
        out.extend_from_slice(samples);
        return Ok(out);
    }
    const BASE_RATE: u32 = 100_000;
    let dst_rate = (BASE_RATE as f64 / speed).round() as u32;
    crate::audio::resample_all(samples, BASE_RATE, dst_rate, channels)
}

fn threshold_factor(threshold_db: f64) -> Result<f64, String> {
    if !threshold_db.is_finite() {
        return Err("threshold_db must be finite".to_string());
    }
    Ok(10f64.powf(threshold_db / 20.0))
}

/// Finds silent frame spans as half-open `(start_frame, end_frame)` ranges.
///
/// The audio is analysed in non-overlapping 10 ms windows
/// (`(sample_rate / 100).max(1)` frames, with a shorter final window when the
/// buffer does not divide evenly). A window is silent when its RMS amplitude is
/// at most `10^(threshold_db / 20)`. Contiguous silent windows are merged, and
/// only spans at least `min_silence_seconds` long are kept (the minimum is
/// clamped to the total frame count).
#[allow(dead_code)]
pub(crate) fn detect_silence(
    samples: &[f32],
    channels: usize,
    sample_rate: u32,
    threshold_db: f64,
    min_silence_seconds: f64,
) -> Result<Vec<(usize, usize)>, String> {
    let frames = frames_of(samples, channels)?;
    if sample_rate == 0 {
        return Err("sample_rate must be positive".to_string());
    }
    let threshold = threshold_factor(threshold_db)?;
    if !min_silence_seconds.is_finite() || min_silence_seconds <= 0.0 {
        return Err("min_silence_seconds must be finite and positive".to_string());
    }
    check_finite(samples)?;
    if frames == 0 {
        return Ok(Vec::new());
    }
    let min_frames = ((min_silence_seconds * sample_rate as f64).round() as usize).min(frames);
    let window = ((sample_rate as usize) / 100).max(1);
    let mut spans = Vec::new();
    let mut current: Option<(usize, usize)> = None;
    let mut start = 0usize;
    while start < frames {
        let end = start.saturating_add(window).min(frames);
        let slice = &samples[start * channels..end * channels];
        let sum: f64 = slice
            .iter()
            .map(|&sample| {
                let value = sample as f64;
                value * value
            })
            .sum();
        let rms = (sum / slice.len() as f64).sqrt();
        if rms <= threshold {
            match &mut current {
                Some((_, span_end)) => *span_end = end,
                None => current = Some((start, end)),
            }
        } else if let Some((span_start, span_end)) = current.take() {
            if span_end - span_start >= min_frames {
                spans.push((span_start, span_end));
            }
        }
        start = end;
    }
    if let Some((span_start, span_end)) = current {
        if span_end - span_start >= min_frames {
            spans.push((span_start, span_end));
        }
    }
    Ok(spans)
}

/// Removes leading and trailing silence, keeping `pad_frames` of context around
/// the first and last frame whose peak amplitude exceeds
/// `10^(threshold_db / 20)`. All-silent input returns an empty buffer.
#[allow(dead_code)]
pub(crate) fn trim_silence(
    samples: &[f32],
    channels: usize,
    sample_rate: u32,
    threshold_db: f64,
    pad_frames: usize,
) -> Result<Vec<f32>, String> {
    let frames = frames_of(samples, channels)?;
    if sample_rate == 0 {
        return Err("sample_rate must be positive".to_string());
    }
    let threshold = threshold_factor(threshold_db)?;
    check_finite(samples)?;
    let mut first = None;
    let mut last = 0usize;
    for (frame, chunk) in samples.chunks_exact(channels).enumerate() {
        let peak = chunk
            .iter()
            .fold(0.0_f32, |peak, &sample| peak.max(sample.abs()));
        if peak as f64 > threshold {
            if first.is_none() {
                first = Some(frame);
            }
            last = frame + 1;
        }
    }
    let Some(first) = first else {
        return Ok(Vec::new());
    };
    let out_start = first.saturating_sub(pad_frames);
    let out_end = last.saturating_add(pad_frames).min(frames);
    let slice = &samples[out_start * channels..out_end * channels];
    let mut out = alloc_f32(slice.len(), "trimmed audio buffer")?;
    out.extend_from_slice(slice);
    Ok(out)
}

/// Splits audio on silent gaps found by [`detect_silence`], keeping up to
/// `keep_silence_seconds` of adjacent silence around each non-silent chunk.
/// Extended chunk boundaries never overlap; empty segments are dropped.
#[allow(dead_code)]
pub(crate) fn split_on_silence(
    samples: &[f32],
    channels: usize,
    sample_rate: u32,
    threshold_db: f64,
    min_silence_seconds: f64,
    keep_silence_seconds: f64,
) -> Result<Vec<Vec<f32>>, String> {
    if !keep_silence_seconds.is_finite() || keep_silence_seconds < 0.0 {
        return Err("keep_silence_seconds must be finite and non-negative".to_string());
    }
    let frames = frames_of(samples, channels)?;
    let silences = detect_silence(
        samples,
        channels,
        sample_rate,
        threshold_db,
        min_silence_seconds,
    )?;
    let keep_frames = ((keep_silence_seconds * sample_rate as f64).round() as usize).min(frames);
    let mut segments = Vec::new();
    let mut cursor = 0usize;
    for (start, end) in silences {
        if start > cursor {
            segments.push((cursor, start));
        }
        cursor = cursor.max(end);
    }
    if cursor < frames {
        segments.push((cursor, frames));
    }
    let mut chunks = Vec::new();
    let mut last_end = 0usize;
    for (index, &(start, end)) in segments.iter().enumerate() {
        let next_start = segments
            .get(index + 1)
            .map_or(frames, |&(next_start, _)| next_start);
        let chunk_start = start.saturating_sub(keep_frames).max(last_end);
        let chunk_end = end.saturating_add(keep_frames).min(next_start);
        if chunk_start < chunk_end {
            let slice = &samples[chunk_start * channels..chunk_end * channels];
            let mut chunk = alloc_f32(slice.len(), "split audio chunk")?;
            chunk.extend_from_slice(slice);
            chunks.push(chunk);
        }
        last_end = last_end.max(chunk_end);
    }
    Ok(chunks)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trim_cuts_frames_for_stereo_and_default_end() {
        let stereo: Vec<f32> = (0..12).map(|i| i as f32).collect();
        assert_eq!(
            trim(&stereo, 2, 1, Some(3)).unwrap(),
            vec![2.0, 3.0, 4.0, 5.0]
        );
        assert_eq!(
            trim(&stereo, 2, 2, Some(6)).unwrap(),
            vec![4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0]
        );
        assert_eq!(trim(&stereo, 2, 6, None).unwrap(), Vec::<f32>::new());
        assert_eq!(trim(&stereo, 2, 3, Some(3)).unwrap(), Vec::<f32>::new());
    }

    #[test]
    fn trim_rejects_invalid_ranges_and_non_finite_samples() {
        let audio = [0.0_f32; 4];
        assert!(trim(&audio, 1, -1, None)
            .unwrap_err()
            .contains("non-negative"));
        assert!(trim(&audio, 1, 0, Some(-1))
            .unwrap_err()
            .contains("non-negative"));
        assert!(trim(&audio, 1, 5, None).unwrap_err().contains("past"));
        assert!(trim(&audio, 1, 0, Some(5)).unwrap_err().contains("past"));
        assert!(trim(&audio, 1, 3, Some(2))
            .unwrap_err()
            .contains("greater than or equal"));
        assert!(trim(&[f32::NAN, 0.0], 1, 0, None)
            .unwrap_err()
            .contains("non-finite"));
        assert!(trim(&[0.0], 2, 0, None).is_err());
    }

    #[test]
    fn join_concatenates_and_validates_channels_and_finite_samples() {
        let joined = join(&[(&[1.0_f32, 2.0], 1), (&[3.0, 4.0, 5.0], 1)]).unwrap();
        assert_eq!(joined, vec![1.0, 2.0, 3.0, 4.0, 5.0]);
        let empty_first: &[f32] = &[];
        assert_eq!(
            join(&[(empty_first, 2), (&[1.0, 2.0], 2)]).unwrap(),
            vec![1.0, 2.0]
        );
        assert!(join(&[]).unwrap_err().contains("at least one"));
        assert!(join(&[(&[1.0_f32], 1), (&[1.0, 2.0], 2)])
            .unwrap_err()
            .contains("same channel"));
        assert!(join(&[(&[f32::INFINITY], 1)])
            .unwrap_err()
            .contains("non-finite"));
    }

    #[test]
    fn gain_uses_decibels_and_checks_overflow() {
        let audio = [0.25_f32, -0.5];
        let doubled = gain(&audio, 20.0 * 2.0_f64.log10()).unwrap();
        assert!((doubled[0] - 0.5).abs() < 1e-6);
        assert!((doubled[1] + 1.0).abs() < 1e-6);
        let halved = gain(&audio, -20.0 * 2.0_f64.log10()).unwrap();
        assert!((halved[0] - 0.125).abs() < 1e-6);
        assert_eq!(gain(&audio, 0.0).unwrap(), audio);
        assert!(gain(&audio, f64::NAN).unwrap_err().contains("finite"));
        assert!(gain(&[1.0], 4000.0).unwrap_err().contains("overflows"));
        assert!(gain(&[f32::NAN], 0.0).unwrap_err().contains("non-finite"));
        assert_eq!(gain(&[], 6.0).unwrap(), Vec::<f32>::new());
    }

    #[test]
    fn fade_reaches_exact_endpoints_and_scales_every_channel() {
        let mono = [1.0_f32; 5];
        let faded = fade(&mono, 1, 3, 2).unwrap();
        assert_eq!(faded, vec![0.0, 0.5, 1.0, 1.0, 0.0]);
        let stereo = [1.0_f32; 10];
        let shaded = fade(&stereo, 2, 3, 2).unwrap();
        assert_eq!(
            shaded,
            vec![0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0]
        );
        assert_eq!(fade(&[2.0_f32], 1, 1, 0).unwrap(), vec![0.0]);
        assert_eq!(fade(&[2.0_f32], 1, 0, 1).unwrap(), vec![0.0]);
        assert_eq!(fade(&[2.0_f32], 1, 0, 0).unwrap(), vec![2.0]);
        assert!(fade(&[1.0; 2], 1, 2, 1).unwrap_err().contains("exceeds"));
        assert!(fade(&[1.0], 1, -1, 0).unwrap_err().contains("non-negative"));
        assert!(fade(&[f32::NAN], 1, 0, 0)
            .unwrap_err()
            .contains("non-finite"));
    }

    #[test]
    fn normalize_scales_peak_and_leaves_silence_unchanged() {
        let audio = [0.25_f32, -0.5, 0.0];
        let out = normalize(&audio, 1.0).unwrap();
        assert!((out[0] - 0.5).abs() < 1e-6);
        assert_eq!(out[1], -1.0);
        assert_eq!(out[2], 0.0);
        assert_eq!(normalize(&audio, 0.5).unwrap(), vec![0.25, -0.5, 0.0]);
        assert_eq!(normalize(&[0.0_f32; 3], 0.8).unwrap(), vec![0.0; 3]);
        assert_eq!(normalize(&[], 1.0).unwrap(), Vec::<f32>::new());
        assert!(normalize(&audio, 0.0).unwrap_err().contains("positive"));
        assert!(normalize(&audio, f64::NAN)
            .unwrap_err()
            .contains("positive"));
        assert!(normalize(&audio, 1e40)
            .unwrap_err()
            .contains("float32 range"));
        assert_eq!(normalize(&audio, 1e30).unwrap()[0], 5e29);
        assert!(normalize(&[f32::INFINITY], 0.5)
            .unwrap_err()
            .contains("non-finite"));
        let original = [0.25_f32, -0.5];
        let _ = normalize(&original, 1.0).unwrap();
        assert_eq!(original, [0.25, -0.5]);
    }

    #[test]
    fn apply_options_trims_gains_fades_normalizes_in_order() {
        // 10 frames at 1 kHz: values 0.0, 0.1, ... 0.9.
        let mut samples: Vec<f32> = (0..10).map(|i| i as f32 * 0.1).collect();
        let options = FileEditOptions {
            start_seconds: 0.002,
            end_seconds: Some(0.008),
            gain_db: Some(20.0 * 2.0_f64.log10()),
            fade_in_seconds: 0.001,
            fade_out_seconds: 0.002,
            normalize_peak: Some(0.5),
        };
        let summary = apply_options(&mut samples, 1, 1000, &options).unwrap();
        assert_eq!(summary.frames, 6);
        assert_eq!(samples.len(), 6);
        assert!((summary.duration_seconds - 0.006).abs() < 1e-12);
        // trim [0.2..0.7] x2 -> 0.4, 0.6, 0.8, 1.0, 1.2, 1.4;
        // fade in/out -> [0, 0.6, 0.8, 1.0, 1.2, 0]; normalize scales by 0.5 / 1.2.
        assert!((summary.peak - 0.5).abs() < 1e-6);
        let expected_rms =
            (0.5 / 1.2) * ((0.6f64.powi(2) + 0.8f64.powi(2) + 1.0 + 1.2f64.powi(2)) / 6.0).sqrt();
        assert!((summary.rms - expected_rms).abs() < 1e-6);
        assert_eq!(samples[0], 0.0);
        assert_eq!(samples[5], 0.0);
        assert!((samples[4] - 0.5).abs() < 1e-6);
        assert!((samples[1] - 0.6 * 0.5 / 1.2).abs() < 1e-6);
    }

    #[test]
    fn apply_options_handles_empty_and_rejects_bad_times() {
        let mut empty: Vec<f32> = Vec::new();
        let summary = apply_options(&mut empty, 2, 44_100, &FileEditOptions::default()).unwrap();
        assert_eq!((summary.frames, summary.peak, summary.rms), (0, 0.0, 0.0));

        let bad_options = [
            FileEditOptions {
                start_seconds: -0.1,
                ..Default::default()
            },
            FileEditOptions {
                start_seconds: f64::NAN,
                ..Default::default()
            },
            FileEditOptions {
                end_seconds: Some(f64::INFINITY),
                ..Default::default()
            },
            FileEditOptions {
                fade_in_seconds: 10.0,
                ..Default::default()
            },
        ];
        for options in bad_options {
            let mut samples = vec![0.0_f32; 4];
            assert!(apply_options(&mut samples, 1, 1000, &options).is_err());
        }
        let mut samples = vec![0.0_f32; 4];
        let options = FileEditOptions {
            normalize_peak: Some(0.0),
            ..Default::default()
        };
        assert!(apply_options(&mut samples, 1, 1000, &options).is_err());
    }

    #[test]
    fn peak_and_rms_cover_empty_known_values_and_bad_samples() {
        assert_eq!(peak(&[]).unwrap(), 0.0);
        assert_eq!(peak(&[0.25, -0.75, 0.5]).unwrap(), 0.75);
        assert_eq!(rms(&[]).unwrap(), 0.0);
        let value = rms(&[3.0, -4.0]).unwrap();
        assert!((value - 12.5_f64.sqrt()).abs() < 1e-12);
        assert_eq!(rms(&[0.0, 0.0]).unwrap(), 0.0);
        assert!(peak(&[f32::NAN]).unwrap_err().contains("non-finite"));
        assert!(rms(&[f32::NEG_INFINITY])
            .unwrap_err()
            .contains("non-finite"));
    }

    #[test]
    fn check_finite_reports_exact_index_across_chunk_boundaries() {
        let mut samples = vec![0.0_f32; 200];
        for index in [0usize, 1, 63, 64, 65, 127, 128, 191, 199] {
            for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                samples[index] = bad;
                assert_eq!(
                    check_finite(&samples).unwrap_err(),
                    format!("Audio contains a non-finite sample at flat index {index}: {bad}")
                );
                samples[index] = 0.0;
            }
        }
        assert!(check_finite(&[]).is_ok());
        assert!(check_finite(&[1.0; 64]).is_ok());
        assert_eq!(
            check_finite(&[0.0, 0.0, f32::NAN, 0.0]).unwrap_err(),
            "Audio contains a non-finite sample at flat index 2: NaN"
        );
    }

    #[test]
    fn trim_slice_copies_only_selected_frames() {
        let mono: Vec<f32> = (0..1000).map(|i| i as f32).collect();
        let sliced = trim_slice(&mono, 1, 100, Some(900)).unwrap();
        assert_eq!(sliced.len(), 800);
        assert_eq!(sliced[0], 100.0);
        assert_eq!(sliced[799], 899.0);
        assert_eq!(
            sliced,
            trim(&mono, 1, 100, Some(900)).unwrap(),
            "slice and in-place trim must agree"
        );
        let stereo: Vec<f32> = (0..20).map(|i| i as f32).collect();
        assert_eq!(
            trim_slice(&stereo, 2, 2, Some(4)).unwrap(),
            vec![4.0, 5.0, 6.0, 7.0]
        );
        assert_eq!(
            trim_slice(&stereo, 2, 8, None).unwrap(),
            vec![16.0, 17.0, 18.0, 19.0]
        );
        assert!(trim_slice(&stereo, 2, 3, Some(3)).unwrap().is_empty());
        assert!(trim_slice(&stereo, 2, 0, Some(0)).unwrap().is_empty());
    }

    #[test]
    fn trim_slice_validates_the_full_input_and_bounds() {
        let mut audio = vec![0.5_f32; 1000];
        audio[999] = f32::NAN;
        assert_eq!(
            trim_slice(&audio, 1, 10, Some(20)).unwrap_err(),
            "Audio contains a non-finite sample at flat index 999: NaN"
        );
        let audio = [0.0_f32; 4];
        assert!(trim_slice(&audio, 1, -1, None)
            .unwrap_err()
            .contains("non-negative"));
        assert!(trim_slice(&audio, 1, 0, Some(-1))
            .unwrap_err()
            .contains("non-negative"));
        assert!(trim_slice(&audio, 1, 5, None).unwrap_err().contains("past"));
        assert!(trim_slice(&audio, 1, 0, Some(5))
            .unwrap_err()
            .contains("past"));
        assert!(trim_slice(&audio, 1, 3, Some(2))
            .unwrap_err()
            .contains("greater than or equal"));
        assert!(trim_slice(&[0.0_f32; 3], 2, 0, None).is_err());
        assert!(trim_slice(&audio, 0, 0, None).is_err());
    }

    #[test]
    fn peak_and_rms_handle_long_buffers_and_exact_non_finite_index() {
        let mut samples: Vec<f32> = (0..5000).map(|i| ((i as f32) * 0.01).sin() * 0.4).collect();
        samples[4321] = -0.75;
        assert_eq!(peak(&samples).unwrap(), 0.75_f32 as f64);
        let expected_rms = (samples
            .iter()
            .map(|&sample| {
                let value = sample as f64;
                value * value
            })
            .sum::<f64>()
            / samples.len() as f64)
            .sqrt();
        assert!((rms(&samples).unwrap() - expected_rms).abs() < 1e-12);
        assert_eq!(peak_iter(samples.iter().copied()).unwrap(), 0.75);
        assert!((rms_iter(samples.iter().copied()).unwrap() - expected_rms).abs() < 1e-12);
        samples[4321] = f32::NAN;
        let expected = "Audio contains a non-finite sample at flat index 4321: NaN";
        assert_eq!(peak(&samples).unwrap_err(), expected);
        assert_eq!(rms(&samples).unwrap_err(), expected);
        assert_eq!(peak_iter(samples.iter().copied()).unwrap_err(), expected);
        assert_eq!(rms_iter(samples.iter().copied()).unwrap_err(), expected);
        assert_eq!(peak_iter(std::iter::empty()).unwrap(), 0.0);
        assert_eq!(rms_iter(std::iter::empty()).unwrap(), 0.0);
    }

    #[test]
    fn edit_helpers_report_non_finite_index_in_long_buffers() {
        let mut samples = vec![0.25_f32; 300];
        samples[130] = f32::INFINITY;
        let expected = "Audio contains a non-finite sample at flat index 130: inf";
        assert_eq!(gain_in_place(&mut samples, 1.0).unwrap_err(), expected);
        assert_eq!(
            fade_in_place(&mut samples, 2, 10, 10).unwrap_err(),
            expected
        );
        assert_eq!(normalize_in_place(&mut samples, 0.5).unwrap_err(), expected);
        // Range validation still runs before the sample scan.
        assert!(fade_in_place(&mut samples, 2, 1000, 0)
            .unwrap_err()
            .contains("exceeds"));
    }

    #[test]
    fn max_abs_covers_four_lanes_and_remainders() {
        assert_eq!(max_abs(&[]), 0.0);
        for len in 0..=70 {
            let baseline = vec![0.25_f32; len];
            assert_eq!(
                max_abs(&baseline),
                if len == 0 { 0.0 } else { 0.25 },
                "len {len}"
            );
            for index in [0, len / 2, len.saturating_sub(1)] {
                if len == 0 {
                    continue;
                }
                let mut samples = baseline.clone();
                samples[index] = -0.75;
                assert_eq!(max_abs(&samples), 0.75, "len {len} peak at {index}");
            }
        }
        let mut samples = vec![0.1_f32; 131];
        for index in [0, 1, 2, 3, 4, 63, 64, 65, 127, 128, 130] {
            samples[index] = -0.9;
            assert_eq!(max_abs(&samples), 0.9, "peak at {index}");
            samples[index] = 0.1;
        }
    }

    #[test]
    fn gain_in_place_reports_exact_chunked_non_finite_index_and_overflow() {
        let mut samples = vec![0.25_f32; 200];
        for index in [0, 1, 63, 64, 65, 127, 128, 191, 199] {
            for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                samples[index] = bad;
                assert_eq!(
                    gain_in_place(&mut samples, 0.0).unwrap_err(),
                    format!("Audio contains a non-finite sample at flat index {index}: {bad}")
                );
                samples[index] = 0.25;
            }
        }
        let mut overflow = vec![0.5_f32; 200];
        overflow[150] = 1e38;
        assert_eq!(
            gain_in_place(&mut overflow, 100.0).unwrap_err(),
            "Gain of 100 dB overflows float32 samples"
        );
        let mut scaled: Vec<f32> = (0..130).map(|i| (i % 7) as f32 * 0.125).collect();
        let original = scaled.clone();
        gain_in_place(&mut scaled, 20.0 * 2.0_f64.log10()).unwrap();
        for (after, before) in scaled.iter().zip(&original) {
            assert!((*after - before * 2.0).abs() < 1e-6);
        }
    }

    #[test]
    fn normalize_in_place_reports_exact_chunked_non_finite_index_and_scales_chunks() {
        let mut samples = vec![0.5_f32; 200];
        for index in [0, 1, 63, 64, 65, 127, 128, 191, 199] {
            samples[index] = f32::NAN;
            assert_eq!(
                normalize_in_place(&mut samples, 0.25).unwrap_err(),
                format!("Audio contains a non-finite sample at flat index {index}: NaN")
            );
            samples[index] = 0.5;
        }
        let mut scaled: Vec<f32> = (0..130).map(|i| ((i as f32) * 0.01).sin()).collect();
        normalize_in_place(&mut scaled, 0.75).unwrap();
        assert!((max_abs(&scaled) - 0.75).abs() < 1e-6);

        let mut wide = vec![0.0_f32; 130];
        wide[64] = f32::MAX;
        wide[129] = -f32::MAX;
        normalize_in_place(&mut wide, f32::MAX as f64).unwrap();
        assert_eq!(wide[64], f32::MAX);
        assert_eq!(wide[129], -f32::MAX);
    }

    #[test]
    fn mix_upmixes_mono_pads_shorter_tracks_and_applies_gain() {
        let stereo = [0.25_f32, -0.5, 0.75, 1.0];
        let mono = [0.5_f32];
        let tracks = [(&stereo[..], 2usize, 0.0), (&mono[..], 1usize, 0.0)];
        let (mixed, channels) = mix(&tracks, false).unwrap();
        assert_eq!(channels, 2);
        assert_eq!(mixed.len(), 4);
        assert!((mixed[0] - 0.75).abs() < 1e-6);
        assert!((mixed[1] - 0.0).abs() < 1e-6);
        assert_eq!(&mixed[2..], &[0.75, 1.0]);

        let doubled = 20.0 * 2.0_f64.log10();
        let tracks = [(&stereo[..], 2usize, doubled)];
        let (gained, channels) = mix(&tracks, false).unwrap();
        assert_eq!(channels, 2);
        assert!((gained[0] - 0.5).abs() < 1e-6);
        assert!((gained[1] + 1.0).abs() < 1e-6);
        assert!((gained[2] - 1.5).abs() < 1e-6);
        assert!((gained[3] - 2.0).abs() < 1e-6);

        let tracks = [(&stereo[..], 2usize, 0.0), (&mono[..], 1usize, 0.0)];
        let (normalized, _) = mix(&tracks, true).unwrap();
        assert!((normalized[0] - 0.75).abs() < 1e-6);
        assert!((normalized[3] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn mix_normalizes_peak_to_one_and_handles_silence() {
        let quiet = [0.25_f32, -0.5];
        let (mixed, channels) = mix(&[(&quiet[..], 1usize, 0.0)], true).unwrap();
        assert_eq!(channels, 1);
        assert!((mixed[0] - 0.5).abs() < 1e-6);
        assert_eq!(mixed[1], -1.0);
        let (silent, _) = mix(&[(&[0.0_f32, 0.0][..], 1usize, 0.0)], true).unwrap();
        assert_eq!(silent, vec![0.0, 0.0]);
    }

    #[test]
    fn mix_validates_inputs_and_rejects_incompatible_channels_and_overflow() {
        assert!(mix(&[], false).unwrap_err().contains("at least one array"));
        let stereo = [1.0_f32, 2.0];
        let three = [1.0_f32, 2.0, 3.0];
        let err = mix(
            &[(&stereo[..], 2usize, 0.0), (&three[..], 3usize, 0.0)],
            false,
        )
        .unwrap_err();
        assert!(err.contains("channel"));
        assert!(mix(&[(&[f32::NAN][..], 1usize, 0.0)], false)
            .unwrap_err()
            .contains("non-finite"));
        assert!(mix(&[(&[0.5_f32][..], 1usize, f64::NAN)], false)
            .unwrap_err()
            .contains("finite"));
        assert!(mix(&[(&[0.5_f32][..], 1usize, 8000.0)], false)
            .unwrap_err()
            .contains("too large"));
        assert!(mix(&[(&[0.5_f32][..], 1usize, 4000.0)], false)
            .unwrap_err()
            .contains("overflows"));
        let huge = [f32::MAX];
        let err = mix(&[(&huge[..], 1usize, 0.0), (&huge[..], 1usize, 0.0)], false).unwrap_err();
        assert!(err.contains("overflows"));
    }

    #[test]
    fn overlay_upmixes_and_zero_pads_around_the_offset() {
        let base = [0.25_f32, 0.5];
        let over = [0.5_f32, -0.5];
        let (out, channels) = overlay(&base, 1, &over, 2, 1, 0.0).unwrap();
        assert_eq!(channels, 2);
        assert_eq!(out.len(), 4);
        assert_eq!(&out[..2], &[0.25, 0.25]);
        assert!((out[2] - 1.0).abs() < 1e-6);
        assert!((out[3] - 0.0).abs() < 1e-6);

        let base = [1.0_f32, 2.0];
        let over = [0.5_f32];
        let (out, channels) = overlay(&base, 2, &over, 1, 3, 0.0).unwrap();
        assert_eq!(channels, 2);
        assert_eq!(out.len(), 8);
        assert_eq!(&out[..2], &[1.0, 2.0]);
        assert_eq!(&out[2..6], &[0.0, 0.0, 0.0, 0.0]);
        assert_eq!(&out[6..], &[0.5, 0.5]);

        let (out, channels) = overlay(&[0.25_f32], 1, &[1.0_f32, 2.0, 3.0], 3, 0, 0.0).unwrap();
        assert_eq!(channels, 3);
        assert!((out[0] - 1.25).abs() < 1e-6);
        assert!((out[1] - 2.25).abs() < 1e-6);
        assert!((out[2] - 3.25).abs() < 1e-6);

        let (out, _) = overlay(&[0.0_f32], 1, &[0.25_f32], 1, 0, 20.0 * 2.0_f64.log10()).unwrap();
        assert!((out[0] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn overlay_validates_inputs_and_rejects_overflow() {
        let base = [1.0_f32, 2.0];
        let over = [1.0_f32, 2.0, 3.0];
        assert!(overlay(&base, 2, &over, 3, 0, 0.0)
            .unwrap_err()
            .contains("incompatible"));
        assert!(overlay(&[f32::INFINITY], 1, &[0.0], 1, 0, 0.0)
            .unwrap_err()
            .contains("non-finite"));
        assert!(overlay(&[0.0], 1, &[f32::NAN], 1, 0, 0.0)
            .unwrap_err()
            .contains("non-finite"));
        assert!(overlay(&[0.0], 1, &[0.5], 1, 0, f64::INFINITY)
            .unwrap_err()
            .contains("finite"));
        assert!(overlay(&[0.0], 1, &[0.5], 1, 0, 8000.0)
            .unwrap_err()
            .contains("too large"));
        assert!(overlay(&[0.0], 1, &[0.5], 1, 0, 4000.0)
            .unwrap_err()
            .contains("overflows"));
        assert!(overlay(&[1.0], 1, &[1.0], 1, usize::MAX, 0.0)
            .unwrap_err()
            .contains("Cannot allocate"));
        let huge = [f32::MAX];
        assert!(overlay(&huge, 1, &huge, 1, 0, 0.0)
            .unwrap_err()
            .contains("overflows"));
        let (out, channels) = overlay(&[], 2, &[1.0_f32, 2.0], 2, 0, 0.0).unwrap();
        assert_eq!((out.as_slice(), channels), (&[1.0, 2.0][..], 2));
        let (out, channels) = overlay(&[1.0_f32, 2.0], 2, &[], 2, 0, 0.0).unwrap();
        assert_eq!((out.as_slice(), channels), (&[1.0, 2.0][..], 2));
    }

    #[test]
    fn crossfade_concatenates_when_fade_is_zero() {
        let a = [1.0_f32, 2.0];
        let b = [3.0_f32];
        let out = crossfade(&a, &b, 1, 0, CrossfadeCurve::Linear).unwrap();
        assert_eq!(out, vec![1.0, 2.0, 3.0]);
        let out = crossfade(&a, &b, 1, 0, CrossfadeCurve::EqualPower).unwrap();
        assert_eq!(out, vec![1.0, 2.0, 3.0]);
    }

    #[test]
    fn crossfade_linear_overlaps_the_tail_of_a_with_the_head_of_b() {
        let a = [1.0_f32, 1.0, 1.0];
        let b = [2.0_f32, 2.0, 2.0];
        let out = crossfade(&a, &b, 1, 2, CrossfadeCurve::Linear).unwrap();
        assert_eq!(out, vec![1.0, 1.0, 2.0, 2.0]);
        let stereo_a = [1.0_f32, -1.0];
        let stereo_b = [2.0_f32, -2.0];
        let out = crossfade(&stereo_a, &stereo_b, 2, 1, CrossfadeCurve::Linear).unwrap();
        assert!((out[0] - 1.5).abs() < 1e-6);
        assert!((out[1] + 1.5).abs() < 1e-6);
    }

    #[test]
    fn crossfade_equal_power_uses_cosine_and_sine_gains() {
        let a = [1.0_f32; 3];
        let b = [1.0_f32; 3];
        let out = crossfade(&a, &b, 1, 3, CrossfadeCurve::EqualPower).unwrap();
        assert_eq!(out.len(), 3);
        assert!((out[0] - 1.0).abs() < 1e-6);
        assert!((out[1] - 2.0_f64.sqrt() as f32).abs() < 1e-6);
        assert!((out[2] - 1.0).abs() < 1e-6);

        let out = crossfade(&[1.0_f32], &[2.0_f32], 1, 1, CrossfadeCurve::EqualPower).unwrap();
        assert!((out[0] - 3.0 * std::f64::consts::FRAC_1_SQRT_2 as f32).abs() < 1e-6);
    }

    #[test]
    fn crossfade_validates_fade_length_channels_and_samples() {
        let a = [1.0_f32, 2.0];
        let b = [3.0_f32];
        assert!(crossfade(&a, &b, 1, 2, CrossfadeCurve::Linear)
            .unwrap_err()
            .contains("fade_frames"));
        assert!(crossfade(&a, &b, 2, 0, CrossfadeCurve::Linear).is_err());
        assert!(crossfade(&[f32::NAN], &b, 1, 0, CrossfadeCurve::Linear)
            .unwrap_err()
            .contains("non-finite"));
        assert!(
            crossfade(&a, &[f32::INFINITY], 1, 0, CrossfadeCurve::Linear)
                .unwrap_err()
                .contains("non-finite")
        );
        let huge = [f32::MAX];
        assert!(crossfade(&huge, &huge, 1, 1, CrossfadeCurve::EqualPower)
            .unwrap_err()
            .contains("overflows"));
    }

    #[test]
    fn reverse_flips_frame_order_and_keeps_channels_together() {
        assert_eq!(
            reverse(&[1.0_f32, 2.0, 3.0], 1).unwrap(),
            vec![3.0, 2.0, 1.0]
        );
        let stereo = [1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        assert_eq!(
            reverse(&stereo, 2).unwrap(),
            vec![5.0, 6.0, 3.0, 4.0, 1.0, 2.0]
        );
        assert_eq!(reverse(&[], 2).unwrap(), Vec::<f32>::new());
        assert!(reverse(&[1.0, 2.0, 3.0], 2).is_err());
        assert!(reverse(&[f32::NAN], 1).unwrap_err().contains("non-finite"));
    }

    #[test]
    fn to_mono_and_to_stereo_convert_layouts_and_validate() {
        assert_eq!(
            to_mono(&[0.25_f32, -0.75, 1.0, 0.0], 2).unwrap(),
            vec![-0.25, 0.5]
        );
        assert_eq!(to_mono(&[3.0_f32, 4.0, 5.0], 3).unwrap(), vec![4.0]);
        assert_eq!(to_mono(&[0.5_f32, -0.5], 1).unwrap(), vec![0.5, -0.5]);
        assert_eq!(to_mono(&[], 2).unwrap(), Vec::<f32>::new());
        assert!(to_mono(&[f32::NAN], 1).unwrap_err().contains("non-finite"));

        assert_eq!(
            to_stereo(&[0.5_f32, -0.25], 1).unwrap(),
            vec![0.5, 0.5, -0.25, -0.25]
        );
        assert_eq!(to_stereo(&[0.5_f32, -0.25], 2).unwrap(), vec![0.5, -0.25]);
        assert_eq!(to_stereo(&[], 1).unwrap(), Vec::<f32>::new());
        assert_eq!(
            to_stereo(&[1.0_f32, 2.0, 3.0], 3).unwrap_err(),
            "to_stereo expects 1 or 2 channels"
        );
        assert!(to_stereo(&[f32::INFINITY], 1)
            .unwrap_err()
            .contains("non-finite"));
        assert!(to_mono(&[1.0, 2.0, 3.0], 2).is_err());
    }

    #[test]
    fn pan_uses_constant_power_for_mono_and_unity_balance_for_stereo() {
        let center = pan(&[1.0_f32, -0.5], 1, 0.0).unwrap();
        let g = std::f64::consts::FRAC_1_SQRT_2 as f32;
        assert!((center[0] - g).abs() < 1e-6);
        assert!((center[1] - g).abs() < 1e-6);
        assert!((center[2] + 0.5 * g).abs() < 1e-6);
        assert!((center[3] + 0.5 * g).abs() < 1e-6);

        let left = pan(&[1.0_f32], 1, -1.0).unwrap();
        assert!((left[0] - 1.0).abs() < 1e-6);
        assert!(left[1].abs() < 1e-6);
        let right = pan(&[1.0_f32], 1, 1.0).unwrap();
        assert!(right[0].abs() < 1e-6);
        assert!((right[1] - 1.0).abs() < 1e-6);

        let stereo = [0.25_f32, -0.75];
        assert_eq!(pan(&stereo, 2, 0.0).unwrap(), vec![0.25, -0.75]);

        let left = pan(&stereo, 2, -1.0).unwrap();
        assert!((left[0] - 0.25).abs() < 1e-6);
        assert!(left[1].abs() < 1e-6);
        let right = pan(&stereo, 2, 1.0).unwrap();
        assert!(right[0].abs() < 1e-6);
        assert!((right[1] + 0.75).abs() < 1e-6);

        let half_left = pan(&stereo, 2, -0.5).unwrap();
        let expected_right = (-0.75 * (0.5_f64 * FRAC_PI_2).sin()) as f32;
        assert!((half_left[0] - 0.25).abs() < 1e-6);
        assert!((half_left[1] - expected_right).abs() < 1e-6);
    }

    #[test]
    fn pan_rejects_bad_channels_positions_and_samples() {
        let audio = [0.5_f32, 0.5, 0.5];
        assert!(pan(&audio, 3, 0.0).unwrap_err().contains("1 or 2"));
        assert!(pan(&[0.5_f32], 1, -1.01).unwrap_err().contains("between"));
        assert!(pan(&[0.5_f32], 1, 1.01).unwrap_err().contains("between"));
        assert!(pan(&[0.5_f32], 1, f64::NAN).unwrap_err().contains("finite"));
        assert!(pan(&[f32::NAN], 1, 0.0).unwrap_err().contains("non-finite"));
        assert_eq!(pan(&[], 2, 0.0).unwrap(), Vec::<f32>::new());
    }

    #[test]
    fn resample_same_rate_copies_and_validates_rates_and_samples() {
        let audio = [0.25_f32, -0.5, 0.75];
        assert_eq!(resample(&audio, 1, 44_100, 44_100).unwrap(), audio);
        assert_eq!(resample(&[], 2, 8_000, 16_000).unwrap(), Vec::<f32>::new());
        assert!(resample(&audio, 1, 0, 44_100)
            .unwrap_err()
            .contains("positive"));
        assert!(resample(&audio, 1, 44_100, 0)
            .unwrap_err()
            .contains("positive"));
        assert!(resample(&[f32::NAN], 1, 8_000, 16_000)
            .unwrap_err()
            .contains("non-finite"));
        assert!(resample(&[1.0, 2.0, 3.0], 2, 8_000, 16_000).is_err());

        let frames: Vec<f32> = (0..100).map(|i| (i as f32 * 0.05).sin()).collect();
        let up = resample(&frames, 1, 8_000, 16_000).unwrap();
        assert!((up.len() as isize - 200).abs() <= 2, "len {}", up.len());
        let down = resample(&up, 1, 16_000, 8_000).unwrap();
        assert!((down.len() as isize - 100).abs() <= 2, "len {}", down.len());
    }

    #[test]
    fn change_speed_scales_frames_and_validates_range() {
        let frames: Vec<f32> = (0..1000).map(|i| (i as f32 * 0.02).sin()).collect();
        assert_eq!(change_speed(&frames, 1, 1.0).unwrap(), frames);
        let fast = change_speed(&frames, 1, 2.0).unwrap();
        assert!((fast.len() as isize - 500).abs() <= 1, "len {}", fast.len());
        let slow = change_speed(&frames, 1, 0.5).unwrap();
        assert!(
            (slow.len() as isize - 2000).abs() <= 2,
            "len {}",
            slow.len()
        );
        assert_eq!(change_speed(&[], 2, 2.0).unwrap(), Vec::<f32>::new());
        for speed in [0.0, 0.05, 16.01, f64::NAN, f64::INFINITY] {
            assert!(change_speed(&frames, 1, speed)
                .unwrap_err()
                .contains("speed"));
        }
        assert!(change_speed(&[f32::NAN], 1, 2.0)
            .unwrap_err()
            .contains("non-finite"));
        assert!(change_speed(&[1.0, 2.0, 3.0], 2, 2.0).is_err());
    }

    #[test]
    fn detect_silence_finds_and_merges_silent_windows() {
        // 1000 Hz -> 10-frame windows: 10 loud (0.5), 20 silent, 10 loud (0.25), 10 silent.
        let mut audio = Vec::new();
        audio.extend(std::iter::repeat_n(0.5_f32, 10));
        audio.extend(std::iter::repeat_n(0.0_f32, 20));
        audio.extend(std::iter::repeat_n(0.25_f32, 10));
        audio.extend(std::iter::repeat_n(0.0_f32, 10));
        assert_eq!(audio.len(), 50);
        assert_eq!(
            detect_silence(&audio, 1, 1000, -40.0, 0.01).unwrap(),
            vec![(10, 30), (40, 50)]
        );
        assert_eq!(
            detect_silence(&audio, 1, 1000, -40.0, 0.015).unwrap(),
            vec![(10, 30)]
        );
        assert!(detect_silence(&audio, 1, 1000, -40.0, 1.0)
            .unwrap()
            .is_empty());

        let all_silent = vec![0.0_f32; 30];
        assert_eq!(
            detect_silence(&all_silent, 1, 1000, -40.0, 1.0).unwrap(),
            vec![(0, 30)]
        );
        let tail = [vec![0.5_f32; 10], vec![0.0_f32; 15]].concat();
        assert_eq!(
            detect_silence(&tail, 1, 1000, -40.0, 0.01).unwrap(),
            vec![(10, 25)]
        );
        assert!(detect_silence(&[], 2, 1000, -40.0, 0.01)
            .unwrap()
            .is_empty());
    }

    #[test]
    fn detect_silence_validates_parameters_and_samples() {
        let audio = [0.0_f32; 20];
        assert!(detect_silence(&audio, 1, 0, -40.0, 0.01)
            .unwrap_err()
            .contains("sample_rate"));
        assert!(detect_silence(&audio, 1, 1000, f64::NAN, 0.01)
            .unwrap_err()
            .contains("threshold_db"));
        assert!(detect_silence(&audio, 1, 1000, -40.0, 0.0)
            .unwrap_err()
            .contains("min_silence_seconds"));
        assert!(detect_silence(&audio, 1, 1000, -40.0, f64::INFINITY)
            .unwrap_err()
            .contains("min_silence_seconds"));
        assert!(detect_silence(&[f32::NAN], 1, 1000, -40.0, 0.01)
            .unwrap_err()
            .contains("non-finite"));
        assert!(detect_silence(&[0.0; 3], 2, 1000, -40.0, 0.01).is_err());
    }

    #[test]
    fn trim_silence_pads_around_first_and_last_loud_frames() {
        let mut audio = vec![0.0_f32; 30];
        audio[5] = 0.5;
        audio[6] = -0.5;
        audio[7] = 0.25;
        audio[25] = -0.5;
        audio[26] = 0.5;

        let trimmed = trim_silence(&audio, 1, 1000, -40.0, 2).unwrap();
        assert_eq!(trimmed.len(), 26);
        assert_eq!(trimmed[0], 0.0);
        assert_eq!(trimmed[2], 0.5);
        assert_eq!(trimmed[22], -0.5);
        assert_eq!(trimmed[23], 0.5);
        assert_eq!(trimmed[25], 0.0);

        assert_eq!(trim_silence(&audio, 1, 1000, -40.0, 0).unwrap().len(), 22);
        assert_eq!(trim_silence(&audio, 1, 1000, -40.0, 100).unwrap(), audio);
        assert!(trim_silence(&[0.0_f32; 30], 1, 1000, -40.0, 2)
            .unwrap()
            .is_empty());
        assert!(trim_silence(&[], 2, 1000, -40.0, 2).unwrap().is_empty());

        let stereo = [0.0_f32, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, -0.5];
        let trimmed = trim_silence(&stereo, 2, 1000, -40.0, 1).unwrap();
        assert_eq!(trimmed, stereo);
    }

    #[test]
    fn trim_silence_validates_parameters_and_samples() {
        let audio = [0.0_f32; 20];
        assert!(trim_silence(&audio, 1, 0, -40.0, 0)
            .unwrap_err()
            .contains("sample_rate"));
        assert!(trim_silence(&audio, 1, 1000, f64::INFINITY, 0)
            .unwrap_err()
            .contains("threshold_db"));
        assert!(trim_silence(&[f32::INFINITY], 1, 1000, -40.0, 0)
            .unwrap_err()
            .contains("non-finite"));
        assert!(trim_silence(&[0.0; 3], 2, 1000, -40.0, 0).is_err());
    }

    #[test]
    fn split_on_silence_extracts_chunks_without_overlapping() {
        let mut audio = Vec::new();
        audio.extend(std::iter::repeat_n(0.5_f32, 10));
        audio.extend(std::iter::repeat_n(0.0_f32, 20));
        audio.extend(std::iter::repeat_n(0.25_f32, 10));
        audio.extend(std::iter::repeat_n(0.0_f32, 10));

        let chunks = split_on_silence(&audio, 1, 1000, -40.0, 0.01, 0.0).unwrap();
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0], vec![0.5_f32; 10]);
        assert_eq!(chunks[1], vec![0.25_f32; 10]);

        let chunks = split_on_silence(&audio, 1, 1000, -40.0, 0.01, 0.005).unwrap();
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].len(), 15);
        assert_eq!(&chunks[0][..10], &vec![0.5_f32; 10][..]);
        assert_eq!(&chunks[0][10..], &vec![0.0_f32; 5][..]);
        assert_eq!(chunks[1].len(), 20);
        assert_eq!(&chunks[1][..5], &vec![0.0_f32; 5][..]);
        assert_eq!(&chunks[1][5..15], &vec![0.25_f32; 10][..]);
        assert_eq!(&chunks[1][15..], &vec![0.0_f32; 5][..]);

        let chunks = split_on_silence(&audio, 1, 1000, -40.0, 0.01, 0.015).unwrap();
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].len(), 25);
        assert_eq!(chunks[1].len(), 25);
        let total: usize = chunks.iter().map(Vec::len).sum();
        assert_eq!(total, audio.len(), "chunks must not overlap");

        let chunks = split_on_silence(&audio, 1, 1000, -40.0, 0.01, 1.0).unwrap();
        assert_eq!(chunks.len(), 2);
        let joined: Vec<f32> = chunks.iter().flatten().copied().collect();
        assert_eq!(joined, audio);

        assert!(
            split_on_silence(&[0.0_f32; 30], 1, 1000, -40.0, 0.01, 0.005)
                .unwrap()
                .is_empty()
        );
        let loud = vec![0.5_f32; 20];
        assert_eq!(
            split_on_silence(&loud, 1, 1000, -40.0, 0.01, 0.005).unwrap(),
            vec![loud]
        );
    }

    #[test]
    fn split_on_silence_validates_keep_and_propagates_errors() {
        let audio = [0.5_f32; 20];
        assert!(split_on_silence(&audio, 1, 1000, -40.0, 0.01, -0.1)
            .unwrap_err()
            .contains("keep_silence_seconds"));
        assert!(split_on_silence(&audio, 1, 1000, -40.0, 0.01, f64::NAN)
            .unwrap_err()
            .contains("keep_silence_seconds"));
        assert!(split_on_silence(&audio, 1, 0, -40.0, 0.01, 0.0)
            .unwrap_err()
            .contains("sample_rate"));
        assert!(split_on_silence(&audio, 1, 1000, -40.0, 0.0, 0.0)
            .unwrap_err()
            .contains("min_silence_seconds"));
        assert!(split_on_silence(&[f32::NAN], 1, 1000, -40.0, 0.01, 0.0)
            .unwrap_err()
            .contains("non-finite"));
    }
}
