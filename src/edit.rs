//! Frame-first array editing and level analysis.
//!
//! Every operation works on interleaved float32 samples with an explicit frame
//! count (`samples.len() / channels`) and returns a new buffer. Lengths are in
//! frames; inputs are never mutated. Non-finite input samples are rejected so
//! levels and normalization cannot silently propagate NaN/Inf.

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
}
