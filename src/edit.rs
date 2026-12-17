//! Frame-first array editing and level analysis.
//!
//! Every operation works on interleaved float32 samples with an explicit frame
//! count (`samples.len() / channels`) and returns a new buffer. Lengths are in
//! frames; inputs are never mutated. Non-finite input samples are rejected so
//! levels and normalization cannot silently propagate NaN/Inf.

fn check_finite(samples: &[f32]) -> Result<(), String> {
    if let Some((index, sample)) = samples
        .iter()
        .enumerate()
        .find(|(_, sample)| !sample.is_finite())
    {
        return Err(format!(
            "Audio contains a non-finite sample at flat index {index}: {sample}"
        ));
    }
    Ok(())
}

fn frames_of(samples: &[f32], channels: usize) -> Result<usize, String> {
    if channels == 0 || !samples.len().is_multiple_of(channels) {
        return Err("Audio buffer length must be a multiple of its channel count".to_string());
    }
    Ok(samples.len() / channels)
}

/// Keeps the half-open frame range `[start, end)`, with `end` defaulting to the
/// current frame count.
pub(crate) fn trim(
    samples: &[f32],
    channels: usize,
    start: i64,
    end: Option<i64>,
) -> Result<Vec<f32>, String> {
    let frames = frames_of(samples, channels)?;
    check_finite(samples)?;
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
    Ok(samples[start * channels..end * channels].to_vec())
}

/// Concatenates clips in order. Every clip must have the same channel count.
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

/// Applies a gain in decibels: `factor = 10^(db/20)`.
pub(crate) fn gain(samples: &[f32], db: f64) -> Result<Vec<f32>, String> {
    check_finite(samples)?;
    if !db.is_finite() {
        return Err("Gain in dB must be finite".to_string());
    }
    let factor = 10f64.powf(db / 20.0);
    if !factor.is_finite() {
        return Err(format!("Gain of {db} dB is too large"));
    }
    let mut out = Vec::with_capacity(samples.len());
    for &sample in samples {
        let scaled = (sample as f64 * factor) as f32;
        if !scaled.is_finite() {
            return Err(format!("Gain of {db} dB overflows float32 samples"));
        }
        out.push(scaled);
    }
    Ok(out)
}

/// Linear fade in over the first `fade_in` frames and fade out over the last
/// `fade_out` frames. Both curves reach exactly 0 and 1; a single-frame fade
/// mutes that frame.
pub(crate) fn fade(
    samples: &[f32],
    channels: usize,
    fade_in: i64,
    fade_out: i64,
) -> Result<Vec<f32>, String> {
    let frames = frames_of(samples, channels)?;
    check_finite(samples)?;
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
    let mut out = samples.to_vec();
    for frame in 0..fade_in {
        let factor = if fade_in == 1 {
            0.0
        } else {
            frame as f32 / (fade_in - 1) as f32
        };
        for sample in &mut out[frame * channels..(frame + 1) * channels] {
            *sample *= factor;
        }
    }
    let start = frames - fade_out;
    for offset in 0..fade_out {
        let factor = if fade_out == 1 {
            0.0
        } else {
            (fade_out - 1 - offset) as f32 / (fade_out - 1) as f32
        };
        for sample in &mut out[(start + offset) * channels..(start + offset + 1) * channels] {
            *sample *= factor;
        }
    }
    Ok(out)
}

/// Scales the audio so its absolute peak equals `target_peak` (linear full-scale
/// amplitude). Silence is returned unchanged.
pub(crate) fn normalize(samples: &[f32], target_peak: f64) -> Result<Vec<f32>, String> {
    check_finite(samples)?;
    let target = target_peak as f32;
    if !target_peak.is_finite() || target_peak <= 0.0 || !target.is_finite() || target <= 0.0 {
        return Err("target_peak must be finite and positive in the float32 range".to_string());
    }
    let peak = samples
        .iter()
        .fold(0.0_f32, |max, sample| max.max(sample.abs()));
    if peak == 0.0 {
        return Ok(samples.to_vec());
    }
    let factor = target as f64 / peak as f64;
    let mut out = Vec::with_capacity(samples.len());
    for &sample in samples {
        let scaled = (sample as f64 * factor) as f32;
        if !scaled.is_finite() {
            return Err(format!(
                "target_peak {target_peak} is too large for float32 output"
            ));
        }
        out.push(scaled);
    }
    Ok(out)
}

/// Maximum absolute sample across every frame and channel; 0.0 for empty audio.
pub(crate) fn peak(samples: &[f32]) -> Result<f32, String> {
    check_finite(samples)?;
    Ok(samples
        .iter()
        .fold(0.0_f32, |max, sample| max.max(sample.abs())))
}

/// Root mean square over every frame and channel, accumulated in f64; 0.0 for
/// empty audio.
pub(crate) fn rms(samples: &[f32]) -> Result<f32, String> {
    check_finite(samples)?;
    if samples.is_empty() {
        return Ok(0.0);
    }
    let sum = samples
        .iter()
        .map(|&sample| {
            let value = sample as f64;
            value * value
        })
        .sum::<f64>();
    let value = (sum / samples.len() as f64).sqrt() as f32;
    if !value.is_finite() {
        return Err("RMS is not representable in float32".to_string());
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
    fn peak_and_rms_cover_empty_known_values_and_bad_samples() {
        assert_eq!(peak(&[]).unwrap(), 0.0);
        assert_eq!(peak(&[0.25, -0.75, 0.5]).unwrap(), 0.75);
        assert_eq!(rms(&[]).unwrap(), 0.0);
        let value = rms(&[3.0, -4.0]).unwrap();
        assert!((value - (12.5_f32).sqrt()).abs() < 1e-6);
        assert_eq!(rms(&[0.0, 0.0]).unwrap(), 0.0);
        assert!(peak(&[f32::NAN]).unwrap_err().contains("non-finite"));
        assert!(rms(&[f32::NEG_INFINITY])
            .unwrap_err()
            .contains("non-finite"));
    }
}
