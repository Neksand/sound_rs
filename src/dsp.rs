//! Broadcast loudness (ITU-R BS.1770-4), IIR filters, dynamics, effects and synthesis.
//!
//! Every routine takes interleaved frame-first float32 samples and an explicit
//! channel count, validates parameters and non-finite samples, never mutates
//! its inputs, keeps internal filter state in f64 and reserves outputs with
//! fallible allocation.

use std::f64::consts::TAU;

const MAX_SYNTH_SAMPLES: usize = 500_000_000;
const DEFAULT_NOISE_SEED: u64 = 0x50D_5725_0001;

fn frames_of(samples: &[f32], channels: usize) -> Result<usize, String> {
    if channels == 0 || !samples.len().is_multiple_of(channels) {
        return Err("Audio buffer length must be a multiple of its channel count".to_string());
    }
    Ok(samples.len() / channels)
}

fn validate_multi_channel(
    samples: &[f32],
    channels: usize,
    sample_rate: u32,
) -> Result<(), String> {
    if sample_rate == 0 {
        return Err("sample_rate must be positive".to_string());
    }
    frames_of(samples, channels)?;
    crate::edit::check_finite(samples)
}

fn alloc_output(len: usize) -> Result<Vec<f32>, String> {
    let mut out = Vec::new();
    out.try_reserve_exact(len)
        .map_err(|_| "Cannot allocate DSP output buffer".to_string())?;
    Ok(out)
}

fn alloc_f64(len: usize) -> Result<Vec<f64>, String> {
    let mut out = Vec::new();
    out.try_reserve_exact(len)
        .map_err(|_| "Cannot allocate DSP scratch buffer".to_string())?;
    Ok(out)
}

// ---------------------------------------------------------------------------
// ITU-R BS.1770-4 K-weighting and gated loudness
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
#[allow(dead_code)]
pub(crate) struct Biquad {
    pub(crate) b0: f64,
    pub(crate) b1: f64,
    pub(crate) b2: f64,
    pub(crate) a1: f64,
    pub(crate) a2: f64,
}

impl Biquad {
    fn normalized(b0: f64, b1: f64, b2: f64, a0: f64, a1: f64, a2: f64) -> Self {
        Self {
            b0: b0 / a0,
            b1: b1 / a0,
            b2: b2 / a0,
            a1: a1 / a0,
            a2: a2 / a0,
        }
    }
}

/// Stage 1 of K-weighting: high-shelf pre-filter from the BS.1770-4 analog
/// prototype, bilinear-transformed at the requested sample rate.
fn k_weighting_shelf(sample_rate: u32) -> Biquad {
    const F0: f64 = 1_681.974_450_955_533;
    const G: f64 = 3.999_843_853_973_347;
    const Q: f64 = 0.707_175_236_955_419_6;
    let k = (std::f64::consts::PI * F0 / sample_rate as f64).tan();
    let vh = 10f64.powf(G / 20.0);
    let vb = vh.powf(0.499_666_774_154_541_6);
    let a0 = 1.0 + k / Q + k * k;
    Biquad::normalized(
        vh + vb * k / Q + k * k,
        2.0 * (k * k - vh),
        vh - vb * k / Q + k * k,
        a0,
        2.0 * (k * k - 1.0),
        1.0 - k / Q + k * k,
    )
}

/// Stage 2 of K-weighting: RLB high-pass from the BS.1770-4 analog prototype.
/// The BS.1770 table keeps numerator `[1, -2, 1]` unnormalized while `a1` and
/// `a2` are divided by `a0`.
fn k_weighting_rlb(sample_rate: u32) -> Biquad {
    const F0: f64 = 38.135_470_876_024_44;
    const Q: f64 = 0.500_327_037_323_877_3;
    let k = (std::f64::consts::PI * F0 / sample_rate as f64).tan();
    let a0 = 1.0 + k / Q + k * k;
    Biquad {
        b0: 1.0,
        b1: -2.0,
        b2: 1.0,
        a1: 2.0 * (k * k - 1.0) / a0,
        a2: (1.0 - k / Q + k * k) / a0,
    }
}

fn channel_weight(channels: usize, channel: usize) -> f64 {
    match (channels, channel) {
        (6, 3) => 0.0,
        (6, 4 | 5) | (5, 3 | 4) => 1.41,
        _ => 1.0,
    }
}

/// Integrated loudness in LUFS per ITU-R BS.1770-4 with absolute and relative
/// gating. Empty audio and audio below the -70 LUFS absolute gate return
/// `-inf`. Clips shorter than 400 ms are measured as one ungated block.
#[allow(dead_code)]
pub(crate) fn lufs(samples: &[f32], channels: usize, sample_rate: u32) -> Result<f64, String> {
    let frames = frames_of(samples, channels)?;
    if sample_rate < 8_000 {
        return Err("sample_rate must be at least 8000 Hz for LUFS measurement".to_string());
    }
    crate::edit::check_finite(samples)?;
    if frames == 0 {
        return Ok(f64::NEG_INFINITY);
    }

    let shelf = k_weighting_shelf(sample_rate);
    let rlb = k_weighting_rlb(sample_rate);
    let mut energies = alloc_f64(frames)?;
    energies.resize(frames, 0.0);
    for channel in 0..channels {
        let weight = channel_weight(channels, channel);
        if weight == 0.0 {
            continue;
        }
        let (mut s1, mut s2, mut r1, mut r2) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
        for (frame, energy) in energies.iter_mut().enumerate() {
            let x = samples[frame * channels + channel] as f64;
            let y1 = shelf.b0 * x + s1;
            s1 = shelf.b1 * x - shelf.a1 * y1 + s2;
            s2 = shelf.b2 * x - shelf.a2 * y1;
            let y2 = rlb.b0 * y1 + r1;
            r1 = rlb.b1 * y1 - rlb.a1 * y2 + r2;
            r2 = rlb.b2 * y1 - rlb.a2 * y2;
            *energy += weight * y2 * y2;
        }
    }

    let fs = sample_rate as f64;
    let block = (0.4 * fs).round() as usize;
    let hop = (0.1 * fs).round() as usize;

    if frames < block {
        let power = energies.iter().sum::<f64>() / frames as f64;
        let loudness = -0.691 + 10.0 * power.log10();
        return Ok(if loudness.is_finite() && loudness > -70.0 {
            loudness
        } else {
            f64::NEG_INFINITY
        });
    }

    let block_count = (frames - block) / hop + 1;
    let mut block_powers = Vec::new();
    block_powers
        .try_reserve_exact(block_count)
        .map_err(|_| "Cannot allocate LUFS block buffer".to_string())?;
    let mut start = 0usize;
    while start + block <= frames {
        let power = energies[start..start + block].iter().sum::<f64>() / block as f64;
        block_powers.push(power);
        start += hop;
    }

    // Gate 1: absolute -70 LUFS threshold.
    let mut ungated_sum = 0.0_f64;
    let mut ungated_count = 0usize;
    for &power in &block_powers {
        if power > 0.0 && -0.691 + 10.0 * power.log10() > -70.0 {
            ungated_sum += power;
            ungated_count += 1;
        }
    }
    if ungated_count == 0 {
        return Ok(f64::NEG_INFINITY);
    }
    let relative_gate = -0.691 + 10.0 * (ungated_sum / ungated_count as f64).log10() - 10.0;

    // Gate 2: relative threshold 10 LU below the ungated mean.
    let mut gated_sum = 0.0_f64;
    let mut gated_count = 0usize;
    for &power in &block_powers {
        if power > 0.0 {
            let loudness = -0.691 + 10.0 * power.log10();
            if loudness > -70.0 && loudness > relative_gate {
                gated_sum += power;
                gated_count += 1;
            }
        }
    }
    if gated_count == 0 {
        return Ok(f64::NEG_INFINITY);
    }
    Ok(-0.691 + 10.0 * (gated_sum / gated_count as f64).log10())
}

/// Scales audio so its BS.1770-4 integrated loudness equals `target_lufs`.
/// Silence or audio below the absolute gate is returned as an unchanged copy.
#[allow(dead_code)]
pub(crate) fn normalize_lufs(
    samples: &[f32],
    channels: usize,
    sample_rate: u32,
    target_lufs: f64,
) -> Result<Vec<f32>, String> {
    if !target_lufs.is_finite() || !(-100.0..=0.0).contains(&target_lufs) {
        return Err("target_lufs must be finite and between -100 and 0 LUFS".to_string());
    }
    let current = lufs(samples, channels, sample_rate)?;
    let mut out = alloc_output(samples.len())?;
    out.extend_from_slice(samples);
    if !current.is_finite() {
        return Ok(out);
    }
    crate::edit::gain_in_place(&mut out, target_lufs - current)?;
    Ok(out)
}

// ---------------------------------------------------------------------------
// Biquad filters (RBJ Audio EQ Cookbook)
// ---------------------------------------------------------------------------

/// Applies a normalized biquad (`a0 == 1`) to every channel using Direct Form
/// II Transposed with independent f64 state per channel.
#[allow(dead_code)]
pub(crate) fn apply_biquad(
    samples: &[f32],
    channels: usize,
    biquad: &Biquad,
) -> Result<Vec<f32>, String> {
    frames_of(samples, channels)?;
    crate::edit::check_finite(samples)?;
    if ![biquad.b0, biquad.b1, biquad.b2, biquad.a1, biquad.a2]
        .iter()
        .all(|value| value.is_finite())
    {
        return Err("Biquad coefficients must be finite".to_string());
    }
    let mut z1 = vec![0.0_f64; channels];
    let mut z2 = vec![0.0_f64; channels];
    let mut out = alloc_output(samples.len())?;
    for frame in samples.chunks_exact(channels) {
        for (channel, &sample) in frame.iter().enumerate() {
            let x = sample as f64;
            let y = biquad.b0 * x + z1[channel];
            z1[channel] = biquad.b1 * x - biquad.a1 * y + z2[channel];
            z2[channel] = biquad.b2 * x - biquad.a2 * y;
            out.push(y as f32);
        }
    }
    Ok(out)
}

struct RbjParams {
    cos_w0: f64,
    alpha: f64,
}

fn validate_filter_frequency(freq_hz: f64, sample_rate: u32) -> Result<(), String> {
    if sample_rate == 0 {
        return Err("sample_rate must be positive".to_string());
    }
    let nyquist = sample_rate as f64 * 0.5;
    if !freq_hz.is_finite() || freq_hz <= 0.0 || freq_hz >= nyquist {
        return Err(format!(
            "Frequency must be finite and strictly between 0 and Nyquist ({nyquist} Hz)"
        ));
    }
    Ok(())
}

fn validate_q(q: f64) -> Result<(), String> {
    if !q.is_finite() || q <= 0.0 {
        return Err("q must be finite and positive".to_string());
    }
    Ok(())
}

fn rbj_params(freq_hz: f64, q: f64, sample_rate: u32) -> Result<RbjParams, String> {
    validate_filter_frequency(freq_hz, sample_rate)?;
    validate_q(q)?;
    let w0 = TAU * freq_hz / sample_rate as f64;
    let (sin_w0, cos_w0) = w0.sin_cos();
    Ok(RbjParams {
        cos_w0,
        alpha: sin_w0 / (2.0 * q),
    })
}

fn gain_amplitude(gain_db: f64) -> Result<f64, String> {
    if !gain_db.is_finite() {
        return Err("gain_db must be finite".to_string());
    }
    let a = 10f64.powf(gain_db / 40.0);
    if !a.is_finite() || a <= 0.0 || !(1.0 / a).is_finite() {
        return Err("gain_db is out of range".to_string());
    }
    Ok(a)
}

fn lowpass_biquad(freq_hz: f64, q: f64, sample_rate: u32) -> Result<Biquad, String> {
    let p = rbj_params(freq_hz, q, sample_rate)?;
    let one_minus_cos = 1.0 - p.cos_w0;
    Ok(Biquad::normalized(
        0.5 * one_minus_cos,
        one_minus_cos,
        0.5 * one_minus_cos,
        1.0 + p.alpha,
        -2.0 * p.cos_w0,
        1.0 - p.alpha,
    ))
}

fn highpass_biquad(freq_hz: f64, q: f64, sample_rate: u32) -> Result<Biquad, String> {
    let p = rbj_params(freq_hz, q, sample_rate)?;
    let one_plus_cos = 1.0 + p.cos_w0;
    Ok(Biquad::normalized(
        0.5 * one_plus_cos,
        -one_plus_cos,
        0.5 * one_plus_cos,
        1.0 + p.alpha,
        -2.0 * p.cos_w0,
        1.0 - p.alpha,
    ))
}

fn bandpass_biquad(freq_hz: f64, q: f64, sample_rate: u32) -> Result<Biquad, String> {
    let p = rbj_params(freq_hz, q, sample_rate)?;
    Ok(Biquad::normalized(
        p.alpha,
        0.0,
        -p.alpha,
        1.0 + p.alpha,
        -2.0 * p.cos_w0,
        1.0 - p.alpha,
    ))
}

fn notch_biquad(freq_hz: f64, q: f64, sample_rate: u32) -> Result<Biquad, String> {
    let p = rbj_params(freq_hz, q, sample_rate)?;
    Ok(Biquad::normalized(
        1.0,
        -2.0 * p.cos_w0,
        1.0,
        1.0 + p.alpha,
        -2.0 * p.cos_w0,
        1.0 - p.alpha,
    ))
}

fn eq_band_biquad(freq_hz: f64, gain_db: f64, q: f64, sample_rate: u32) -> Result<Biquad, String> {
    let p = rbj_params(freq_hz, q, sample_rate)?;
    let a = gain_amplitude(gain_db)?;
    Ok(Biquad::normalized(
        1.0 + p.alpha * a,
        -2.0 * p.cos_w0,
        1.0 - p.alpha * a,
        1.0 + p.alpha / a,
        -2.0 * p.cos_w0,
        1.0 - p.alpha / a,
    ))
}

fn low_shelf_biquad(
    freq_hz: f64,
    gain_db: f64,
    q: f64,
    sample_rate: u32,
) -> Result<Biquad, String> {
    let p = rbj_params(freq_hz, q, sample_rate)?;
    let a = gain_amplitude(gain_db)?;
    let c = p.cos_w0;
    let edge = 2.0 * a.sqrt() * p.alpha;
    Ok(Biquad::normalized(
        a * ((a + 1.0) - (a - 1.0) * c + edge),
        2.0 * a * ((a - 1.0) - (a + 1.0) * c),
        a * ((a + 1.0) - (a - 1.0) * c - edge),
        (a + 1.0) + (a - 1.0) * c + edge,
        -2.0 * ((a - 1.0) + (a + 1.0) * c),
        (a + 1.0) + (a - 1.0) * c - edge,
    ))
}

fn high_shelf_biquad(
    freq_hz: f64,
    gain_db: f64,
    q: f64,
    sample_rate: u32,
) -> Result<Biquad, String> {
    let p = rbj_params(freq_hz, q, sample_rate)?;
    let a = gain_amplitude(gain_db)?;
    let c = p.cos_w0;
    let edge = 2.0 * a.sqrt() * p.alpha;
    Ok(Biquad::normalized(
        a * ((a + 1.0) + (a - 1.0) * c + edge),
        -2.0 * a * ((a - 1.0) + (a + 1.0) * c),
        a * ((a + 1.0) + (a - 1.0) * c - edge),
        (a + 1.0) - (a - 1.0) * c + edge,
        2.0 * ((a - 1.0) - (a + 1.0) * c),
        (a + 1.0) - (a - 1.0) * c - edge,
    ))
}

#[allow(dead_code)]
pub(crate) fn lowpass(
    samples: &[f32],
    channels: usize,
    sample_rate: u32,
    cutoff_hz: f64,
    q: f64,
) -> Result<Vec<f32>, String> {
    let biquad = lowpass_biquad(cutoff_hz, q, sample_rate)?;
    apply_biquad(samples, channels, &biquad)
}

#[allow(dead_code)]
pub(crate) fn highpass(
    samples: &[f32],
    channels: usize,
    sample_rate: u32,
    cutoff_hz: f64,
    q: f64,
) -> Result<Vec<f32>, String> {
    let biquad = highpass_biquad(cutoff_hz, q, sample_rate)?;
    apply_biquad(samples, channels, &biquad)
}

#[allow(dead_code)]
pub(crate) fn bandpass(
    samples: &[f32],
    channels: usize,
    sample_rate: u32,
    center_hz: f64,
    q: f64,
) -> Result<Vec<f32>, String> {
    let biquad = bandpass_biquad(center_hz, q, sample_rate)?;
    apply_biquad(samples, channels, &biquad)
}

#[allow(dead_code)]
pub(crate) fn notch(
    samples: &[f32],
    channels: usize,
    sample_rate: u32,
    center_hz: f64,
    q: f64,
) -> Result<Vec<f32>, String> {
    let biquad = notch_biquad(center_hz, q, sample_rate)?;
    apply_biquad(samples, channels, &biquad)
}

#[allow(dead_code)]
pub(crate) fn eq_band(
    samples: &[f32],
    channels: usize,
    sample_rate: u32,
    freq_hz: f64,
    gain_db: f64,
    q: f64,
) -> Result<Vec<f32>, String> {
    let biquad = eq_band_biquad(freq_hz, gain_db, q, sample_rate)?;
    apply_biquad(samples, channels, &biquad)
}

#[allow(dead_code)]
pub(crate) fn low_shelf(
    samples: &[f32],
    channels: usize,
    sample_rate: u32,
    freq_hz: f64,
    gain_db: f64,
    q: f64,
) -> Result<Vec<f32>, String> {
    let biquad = low_shelf_biquad(freq_hz, gain_db, q, sample_rate)?;
    apply_biquad(samples, channels, &biquad)
}

#[allow(dead_code)]
pub(crate) fn high_shelf(
    samples: &[f32],
    channels: usize,
    sample_rate: u32,
    freq_hz: f64,
    gain_db: f64,
    q: f64,
) -> Result<Vec<f32>, String> {
    let biquad = high_shelf_biquad(freq_hz, gain_db, q, sample_rate)?;
    apply_biquad(samples, channels, &biquad)
}

/// First-order 20 Hz DC blocker: `y[n] = x[n] - x[n-1] + R * y[n-1]`.
#[allow(dead_code)]
pub(crate) fn dc_remove(
    samples: &[f32],
    channels: usize,
    sample_rate: u32,
) -> Result<Vec<f32>, String> {
    validate_multi_channel(samples, channels, sample_rate)?;
    let r = (-TAU * 20.0 / sample_rate as f64).exp();
    let mut prev_x = vec![0.0_f64; channels];
    let mut prev_y = vec![0.0_f64; channels];
    let mut out = alloc_output(samples.len())?;
    for frame in samples.chunks_exact(channels) {
        for (channel, &sample) in frame.iter().enumerate() {
            let x = sample as f64;
            let y = x - prev_x[channel] + r * prev_y[channel];
            prev_x[channel] = x;
            prev_y[channel] = y;
            out.push(y as f32);
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Dynamics and time-domain effects
// ---------------------------------------------------------------------------

fn envelope_coeff(ms: f64, sample_rate: f64) -> f64 {
    if ms <= 0.0 {
        0.0
    } else {
        (-1.0 / (ms * 0.001 * sample_rate)).exp()
    }
}

/// Linked-channel feed-forward compressor with exponential attack/release peak
/// envelope detection, soft-knee-free dB gain computation and makeup gain.
#[allow(dead_code, clippy::too_many_arguments)]
pub(crate) fn compress(
    samples: &[f32],
    channels: usize,
    sample_rate: u32,
    threshold_db: f64,
    ratio: f64,
    attack_ms: f64,
    release_ms: f64,
    makeup_db: f64,
) -> Result<Vec<f32>, String> {
    validate_multi_channel(samples, channels, sample_rate)?;
    if !threshold_db.is_finite() {
        return Err("threshold_db must be finite".to_string());
    }
    if !ratio.is_finite() || ratio < 1.0 {
        return Err("ratio must be finite and at least 1.0".to_string());
    }
    if !attack_ms.is_finite() || attack_ms < 0.0 {
        return Err("attack_ms must be finite and non-negative".to_string());
    }
    if !release_ms.is_finite() || release_ms < 0.0 {
        return Err("release_ms must be finite and non-negative".to_string());
    }
    if !makeup_db.is_finite() {
        return Err("makeup_db must be finite".to_string());
    }
    let makeup_factor = 10f64.powf(makeup_db / 20.0);
    if !makeup_factor.is_finite() {
        return Err("makeup_db is out of range".to_string());
    }
    let sample_rate_f = sample_rate as f64;
    let attack = envelope_coeff(attack_ms, sample_rate_f);
    let release = envelope_coeff(release_ms, sample_rate_f);
    let slope = 1.0 - 1.0 / ratio;
    let mut envelope = 0.0_f64;
    let mut out = alloc_output(samples.len())?;
    for frame in samples.chunks_exact(channels) {
        let mut peak = 0.0_f64;
        for &sample in frame {
            peak = peak.max((sample as f64).abs());
        }
        let coeff = if peak > envelope { attack } else { release };
        envelope = coeff * envelope + (1.0 - coeff) * peak;
        let reduction_db = if envelope > 0.0 {
            let envelope_db = 20.0 * envelope.log10();
            if envelope_db > threshold_db {
                (threshold_db - envelope_db) * slope
            } else {
                0.0
            }
        } else {
            0.0
        };
        let gain = 10f64.powf((reduction_db + makeup_db) / 20.0);
        for &sample in frame {
            out.push((sample as f64 * gain) as f32);
        }
    }
    Ok(out)
}

/// Lookahead peak limiter. A ~5 ms backward-looking exponential envelope
/// anticipates upcoming peaks and ramps gain smoothly down to the exact
/// required reduction; after a peak, recovery follows a one-pole release.
/// Output magnitude is guaranteed never to exceed the linear ceiling.
#[allow(dead_code)]
pub(crate) fn limit(
    samples: &[f32],
    channels: usize,
    sample_rate: u32,
    ceiling_db: f64,
    release_ms: f64,
) -> Result<Vec<f32>, String> {
    validate_multi_channel(samples, channels, sample_rate)?;
    if !ceiling_db.is_finite() || ceiling_db > 0.0 {
        return Err("ceiling_db must be finite and at most 0.0".to_string());
    }
    if !release_ms.is_finite() || release_ms <= 0.0 {
        return Err("release_ms must be finite and positive".to_string());
    }
    let ceiling = 10f64.powf(ceiling_db / 20.0);
    if !ceiling.is_finite() || ceiling <= 0.0 {
        return Err("ceiling_db is out of range".to_string());
    }
    let frames = frames_of(samples, channels)?;
    if frames == 0 {
        return alloc_output(0);
    }
    let mut ceiling_f32 = ceiling as f32;
    if ceiling_f32 as f64 > ceiling {
        ceiling_f32 = f32::from_bits(ceiling_f32.to_bits() - 1);
    }

    // Required reduction per frame (0.0 = unchanged, 1.0 = silence).
    let mut reduction = alloc_f64(frames)?;
    reduction.resize(frames, 0.0);
    for (frame_index, frame) in samples.chunks_exact(channels).enumerate() {
        let mut peak = 0.0_f64;
        for &sample in frame {
            peak = peak.max((sample as f64).abs());
        }
        if peak > ceiling {
            reduction[frame_index] = 1.0 - ceiling / peak;
        }
    }

    // Backward exponential envelope: lookahead ramps reduction in smoothly
    // before each peak and reaches the exact required reduction at the peak.
    let lookahead = ((0.005 * sample_rate as f64).round() as usize).max(1);
    let lookahead_decay = (-1.0 / lookahead as f64).exp();
    for index in (0..frames.saturating_sub(1)).rev() {
        let decayed = reduction[index + 1] * lookahead_decay;
        if decayed > reduction[index] {
            reduction[index] = decayed;
        }
    }

    let release = envelope_coeff(release_ms, sample_rate as f64);
    let mut gain_prev = 1.0_f64;
    let mut out = alloc_output(samples.len())?;
    for (frame_index, frame) in samples.chunks_exact(channels).enumerate() {
        let required = 1.0 - reduction[frame_index];
        let gain = if required < gain_prev {
            required
        } else {
            let released = release * gain_prev + (1.0 - release);
            released.min(required)
        };
        gain_prev = gain;
        for &sample in frame {
            let limited = (sample as f64 * gain) as f32;
            out.push(limited.clamp(-ceiling_f32, ceiling_f32));
        }
    }
    Ok(out)
}

/// Feedback delay line with dry/wet mix. Echoes appear at the rounded delay
/// offset with the delay line storing `dry + wet * feedback`.
#[allow(dead_code)]
pub(crate) fn delay(
    samples: &[f32],
    channels: usize,
    sample_rate: u32,
    delay_ms: f64,
    feedback: f64,
    mix: f64,
) -> Result<Vec<f32>, String> {
    validate_multi_channel(samples, channels, sample_rate)?;
    if !delay_ms.is_finite() || delay_ms <= 0.0 {
        return Err("delay_ms must be finite and positive".to_string());
    }
    if !feedback.is_finite() || !(0.0..1.0).contains(&feedback) {
        return Err("feedback must be finite and in [0.0, 1.0)".to_string());
    }
    if !mix.is_finite() || !(0.0..=1.0).contains(&mix) {
        return Err("mix must be finite and in [0.0, 1.0]".to_string());
    }
    let delay_frames_f = delay_ms * 0.001 * sample_rate as f64;
    if !delay_frames_f.is_finite() || delay_frames_f >= usize::MAX as f64 {
        return Err("delay_ms is too large".to_string());
    }
    let delay_frames = (delay_frames_f.round() as usize).max(1);
    let ring_len = delay_frames
        .checked_mul(channels)
        .ok_or_else(|| "Delay buffer is too large".to_string())?;
    let mut ring = alloc_f64(ring_len)?;
    ring.resize(ring_len, 0.0);

    let mut out = alloc_output(samples.len())?;
    let mut pos = 0usize;
    for frame in samples.chunks_exact(channels) {
        for (channel, &sample) in frame.iter().enumerate() {
            let index = channel * delay_frames + pos;
            let dry = sample as f64;
            let wet = ring[index];
            let mixed = dry * (1.0 - mix) + wet * mix;
            ring[index] = dry + wet * feedback;
            out.push(mixed as f32);
        }
        pos += 1;
        if pos == delay_frames {
            pos = 0;
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Signal synthesis
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub(crate) enum NoiseColor {
    White,
    Pink,
}

impl NoiseColor {
    #[allow(dead_code)]
    pub(crate) fn parse(name: &str) -> Result<Self, String> {
        match name.trim().to_ascii_lowercase().as_str() {
            "white" => Ok(Self::White),
            "pink" => Ok(Self::Pink),
            other => Err(format!(
                "Unsupported noise color '{other}' (expected 'white' or 'pink')"
            )),
        }
    }
}

struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform sample in [0, 1).
    fn next_unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn synth_frames(duration: f64, sample_rate: u32) -> Result<usize, String> {
    if !duration.is_finite() || duration < 0.0 {
        return Err("duration must be finite and non-negative".to_string());
    }
    if sample_rate == 0 {
        return Err("sample_rate must be positive".to_string());
    }
    let frames = duration * sample_rate as f64;
    if !frames.is_finite() || frames > MAX_SYNTH_SAMPLES as f64 {
        return Err(format!(
            "Requested audio exceeds the {MAX_SYNTH_SAMPLES} sample synthesis limit"
        ));
    }
    Ok(frames.round() as usize)
}

fn validate_amplitude(amplitude: f64) -> Result<(), String> {
    if !amplitude.is_finite() || amplitude < 0.0 {
        return Err("amplitude must be finite and non-negative".to_string());
    }
    if amplitude > f32::MAX as f64 {
        return Err("amplitude is too large for float32 output".to_string());
    }
    Ok(())
}

/// Mono sine wave starting at phase 0.
#[allow(dead_code)]
pub(crate) fn sine(
    frequency: f64,
    duration: f64,
    sample_rate: u32,
    amplitude: f64,
) -> Result<Vec<f32>, String> {
    if !frequency.is_finite() || frequency < 0.0 {
        return Err("frequency must be finite and non-negative".to_string());
    }
    validate_amplitude(amplitude)?;
    let frames = synth_frames(duration, sample_rate)?;
    let mut out = alloc_output(frames)?;
    let step = (frequency / sample_rate as f64).rem_euclid(1.0) * TAU;
    let mut phase = 0.0_f64;
    for _ in 0..frames {
        out.push((phase.sin() * amplitude) as f32);
        phase += step;
        if phase >= TAU {
            phase -= TAU;
        }
    }
    Ok(out)
}

/// Mono white or pink noise. A supplied seed makes the SplitMix64 stream fully
/// deterministic; `None` seeds from the system clock.
#[allow(dead_code)]
pub(crate) fn noise(
    duration: f64,
    sample_rate: u32,
    color: NoiseColor,
    amplitude: f64,
    seed: Option<u64>,
) -> Result<Vec<f32>, String> {
    validate_amplitude(amplitude)?;
    let frames = synth_frames(duration, sample_rate)?;
    let initial_seed = seed.unwrap_or_else(|| {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(DEFAULT_NOISE_SEED, |elapsed| elapsed.as_nanos() as u64)
    });
    let mut rng = SplitMix64::new(initial_seed);
    let mut out = alloc_output(frames)?;
    match color {
        NoiseColor::White => {
            for _ in 0..frames {
                let white = rng.next_unit() * 2.0 - 1.0;
                out.push((white * amplitude) as f32);
            }
        }
        NoiseColor::Pink => {
            let (mut b0, mut b1, mut b2) = (0.0_f64, 0.0_f64, 0.0_f64);
            let (mut b3, mut b4, mut b5, mut b6) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
            for _ in 0..frames {
                let white = rng.next_unit() * 2.0 - 1.0;
                b0 = 0.99886 * b0 + white * 0.0555179;
                b1 = 0.99332 * b1 + white * 0.0750759;
                b2 = 0.96900 * b2 + white * 0.1538520;
                b3 = 0.86650 * b3 + white * 0.3104856;
                b4 = 0.55000 * b4 + white * 0.5329522;
                b5 = -0.7616 * b5 - white * 0.0168980;
                let pink = (b0 + b1 + b2 + b3 + b4 + b5 + b6 + white * 0.5362) * 0.11;
                b6 = white * 0.115926;
                out.push((pink * amplitude) as f32);
            }
        }
    }
    Ok(out)
}

/// Interleaved silent audio buffer.
#[allow(dead_code)]
pub(crate) fn silence(duration: f64, sample_rate: u32, channels: u16) -> Result<Vec<f32>, String> {
    if channels == 0 {
        return Err("channels must be positive".to_string());
    }
    let frames = synth_frames(duration, sample_rate)?;
    let total = frames
        .checked_mul(channels as usize)
        .filter(|&total| total <= MAX_SYNTH_SAMPLES)
        .ok_or_else(|| {
            format!("Requested silence exceeds the {MAX_SYNTH_SAMPLES} sample synthesis limit")
        })?;
    let mut out = alloc_output(total)?;
    out.resize(total, 0.0);
    Ok(out)
}

/// Mono frequency sweep, either linear in time or logarithmic (exponential).
#[allow(dead_code)]
pub(crate) fn chirp(
    start_freq: f64,
    end_freq: f64,
    duration: f64,
    sample_rate: u32,
    amplitude: f64,
    logarithmic: bool,
) -> Result<Vec<f32>, String> {
    if !start_freq.is_finite() || start_freq < 0.0 {
        return Err("start_freq must be finite and non-negative".to_string());
    }
    if !end_freq.is_finite() || end_freq < 0.0 {
        return Err("end_freq must be finite and non-negative".to_string());
    }
    if logarithmic && (start_freq <= 0.0 || end_freq <= 0.0) {
        return Err("logarithmic chirp requires positive start_freq and end_freq".to_string());
    }
    validate_amplitude(amplitude)?;
    let frames = synth_frames(duration, sample_rate)?;
    let mut out = alloc_output(frames)?;
    if frames == 0 {
        return Ok(out);
    }
    let fs = sample_rate as f64;
    if logarithmic {
        if (end_freq - start_freq).abs() <= f64::EPSILON * start_freq.max(end_freq) {
            for frame in 0..frames {
                let t = frame as f64 / fs;
                out.push(((TAU * start_freq * t).sin() * amplitude) as f32);
            }
        } else {
            let ratio = end_freq / start_freq;
            let log_ratio = ratio.ln();
            let scale = TAU * start_freq * duration / log_ratio;
            for frame in 0..frames {
                let t = frame as f64 / fs;
                let phase = scale * (ratio.powf(t / duration) - 1.0);
                out.push((phase.sin() * amplitude) as f32);
            }
        }
    } else {
        let slope = 0.5 * (end_freq - start_freq) / duration;
        for frame in 0..frames {
            let t = frame as f64 / fs;
            let phase = TAU * (start_freq * t + slope * t * t);
            out.push((phase.sin() * amplitude) as f32);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const FS: u32 = 48_000;

    fn sine_mono(freq: f64, amplitude: f64, frames: usize, sample_rate: u32) -> Vec<f32> {
        (0..frames)
            .map(|n| ((TAU * freq * n as f64 / sample_rate as f64).sin() * amplitude) as f32)
            .collect()
    }

    fn stereo_from_mono(mono: &[f32]) -> Vec<f32> {
        let mut out = Vec::with_capacity(mono.len() * 2);
        for &sample in mono {
            out.push(sample);
            out.push(sample);
        }
        out
    }

    fn rms_tail(samples: &[f32], channels: usize) -> f64 {
        let frames = samples.len() / channels;
        let tail = &samples[(frames / 2) * channels..];
        (tail.iter().map(|&s| (s as f64) * (s as f64)).sum::<f64>() / tail.len() as f64).sqrt()
    }

    fn relative_gain_db(out: &[f32], input: &[f32], channels: usize) -> f64 {
        20.0 * (rms_tail(out, channels) / rms_tail(input, channels)).log10()
    }

    fn tone_for_filter(freq: f64, sample_rate: u32) -> Vec<f32> {
        // 0.6 s: the measured 0.3 s tail holds an integer number of cycles for
        // every test frequency at 44.1/48 kHz.
        let frames = (0.6 * sample_rate as f64).round() as usize;
        sine_mono(freq, 1.0, frames, sample_rate)
    }

    #[test]
    fn k_weighting_coefficients_match_bs1770_at_48k() {
        let shelf = k_weighting_shelf(48_000);
        for (actual, expected) in [
            (shelf.b0, 1.53512485958697),
            (shelf.b1, -2.69169618940638),
            (shelf.b2, 1.19839281085285),
            (shelf.a1, -1.69065929318241),
            (shelf.a2, 0.73248077421585),
        ] {
            assert!(
                (actual - expected).abs() < 1e-4,
                "shelf coefficient {actual} != {expected}"
            );
        }
        let rlb = k_weighting_rlb(48_000);
        for (actual, expected) in [
            (rlb.b0, 1.0),
            (rlb.b1, -2.0),
            (rlb.b2, 1.0),
            (rlb.a1, -1.99004745483398),
            (rlb.a2, 0.99007225036621),
        ] {
            assert!(
                (actual - expected).abs() < 1e-4,
                "rlb coefficient {actual} != {expected}"
            );
        }
    }

    #[test]
    fn lufs_calibration_matches_bs1770_across_rates() {
        // BS.1770-4 reference: a 1 kHz sine at 0 dBFS reads about -3.01 LUFS
        // in one channel and ~0.0 LUFS when the identical signal is in both
        // stereo channels (+3.01 LU for the second equal channel).
        for &rate in &[16_000, 44_100, 48_000, 96_000] {
            let frames = rate as usize;
            let mono = sine_mono(1000.0, 1.0, frames, rate);
            let mono_lufs = lufs(&mono, 1, rate).unwrap();
            assert!(
                (mono_lufs + 3.01).abs() < 0.15,
                "mono 1 kHz at 0 dBFS at {rate} Hz: {mono_lufs} LUFS"
            );
            let stereo = stereo_from_mono(&mono);
            let stereo_lufs = lufs(&stereo, 2, rate).unwrap();
            assert!(
                stereo_lufs.abs() < 0.15,
                "stereo 1 kHz at 0 dBFS at {rate} Hz: {stereo_lufs} LUFS"
            );
            assert!(
                ((stereo_lufs - mono_lufs) - 3.0103).abs() < 0.02,
                "stereo adds 3.01 LU only"
            );
        }
    }

    #[test]
    fn lufs_handles_short_audio_silence_and_gates() {
        assert_eq!(lufs(&[], 2, FS).unwrap(), f64::NEG_INFINITY);

        // Shorter than a 400 ms block: single ungated measurement.
        let short = stereo_from_mono(&sine_mono(1000.0, 1.0, 4800, FS));
        let short_lufs = lufs(&short, 2, FS).unwrap();
        assert!((short_lufs).abs() < 0.15, "short stereo: {short_lufs}");
        let short_quiet = stereo_from_mono(&sine_mono(1000.0, 1e-6, 4800, FS));
        assert_eq!(
            lufs(&short_quiet, 2, FS).unwrap(),
            f64::NEG_INFINITY,
            "short clip below -70 LUFS is gated out"
        );

        let silence = vec![0.0_f32; 48_000 * 2];
        assert_eq!(lufs(&silence, 2, FS).unwrap(), f64::NEG_INFINITY);

        // 2 s loud stereo tone followed by 2 s silence: the relative gate must
        // discard the silent blocks, keeping loudness near the tone-only value
        // instead of dropping by 3 LU.
        let tone = stereo_from_mono(&sine_mono(1000.0, 1.0, 96_000, FS));
        let tone_lufs = lufs(&tone, 2, FS).unwrap();
        let mut gated = tone.clone();
        gated.extend(std::iter::repeat_n(0.0_f32, 96_000 * 2));
        let gated_lufs = lufs(&gated, 2, FS).unwrap();
        assert!(
            (gated_lufs - tone_lufs).abs() < 0.4,
            "gated loudness {gated_lufs} vs tone {tone_lufs}"
        );
        assert!(gated_lufs > -0.6, "silence must not drag down loudness");

        // Very quiet blocks are removed by the absolute gate.
        let quiet = stereo_from_mono(&sine_mono(1000.0, 1e-4, 48_000, FS));
        assert_eq!(lufs(&quiet, 2, FS).unwrap(), f64::NEG_INFINITY);

        // 5.1 layout: channel 3 is LFE with zero weight.
        let mut lfe_only = vec![0.0_f32; 16_000 * 6];
        let lfe = sine_mono(1000.0, 1.0, 16_000, FS);
        for (frame, &value) in lfe.iter().enumerate() {
            lfe_only[frame * 6 + 3] = value;
        }
        assert_eq!(lufs(&lfe_only, 6, FS).unwrap(), f64::NEG_INFINITY);

        // 5.1 surround channels carry the 1.41 boost.
        let mut surround_only = vec![0.0_f32; 16_000 * 6];
        for (frame, &value) in lfe.iter().enumerate() {
            surround_only[frame * 6 + 4] = value;
        }
        let surround_lufs = lufs(&surround_only, 6, FS).unwrap();
        let expected = 10.0 * (0.5_f64 * 1.41).log10();
        assert!((surround_lufs - expected).abs() < 0.05);

        assert!(lufs(&[0.0; 8], 1, 7_999).unwrap_err().contains("8000"));
        assert!(lufs(&[0.0; 8], 0, FS).unwrap_err().contains("channel"));
        assert!(lufs(&[0.0; 5], 2, FS).unwrap_err().contains("channel"));
        assert!(lufs(&[f32::NAN], 1, FS).unwrap_err().contains("non-finite"));
    }

    #[test]
    fn normalize_lufs_converges_and_leaves_silence_unchanged() {
        let frames = 48_000;
        let stereo = stereo_from_mono(&sine_mono(1000.0, 0.2, frames, FS));
        let original = stereo.clone();
        let normalized = normalize_lufs(&stereo, 2, FS, -23.0).unwrap();
        let measured = lufs(&normalized, 2, FS).unwrap();
        assert!(
            (measured + 23.0).abs() < 0.05,
            "normalized loudness {measured}"
        );
        assert_eq!(stereo, original, "input must not be mutated");

        let boosted = normalize_lufs(&stereo, 2, FS, -6.0).unwrap();
        assert!(lufs(&boosted, 2, FS).unwrap() > -6.1);

        let silence = vec![0.0_f32; 48_000 * 2];
        assert_eq!(normalize_lufs(&silence, 2, FS, -23.0).unwrap(), silence);
        assert_eq!(
            normalize_lufs(&[], 2, FS, -23.0).unwrap(),
            Vec::<f32>::new()
        );

        let quiet = stereo_from_mono(&sine_mono(1000.0, 1e-5, frames, FS));
        assert_eq!(normalize_lufs(&quiet, 2, FS, -23.0).unwrap(), quiet);

        assert!(normalize_lufs(&stereo, 2, FS, f64::NAN)
            .unwrap_err()
            .contains("target_lufs"));
        assert!(normalize_lufs(&stereo, 2, FS, 1.0)
            .unwrap_err()
            .contains("target_lufs"));
        assert!(normalize_lufs(&stereo, 2, FS, -101.0)
            .unwrap_err()
            .contains("target_lufs"));
    }

    #[test]
    fn lowpass_and_highpass_match_expected_cutoffs() {
        let q = std::f64::consts::FRAC_1_SQRT_2;
        let low_signal = tone_for_filter(100.0, FS);
        let out = lowpass(&low_signal, 1, FS, 1000.0, q).unwrap();
        let gain = relative_gain_db(&out, &low_signal, 1);
        assert!(gain.abs() < 0.2, "100 Hz lowpass passband gain {gain}");
        assert_eq!(low_signal, tone_for_filter(100.0, FS));

        let high_signal = tone_for_filter(10_000.0, FS);
        let out = lowpass(&high_signal, 1, FS, 1000.0, q).unwrap();
        let gain = relative_gain_db(&out, &high_signal, 1);
        assert!(gain < -20.0, "10 kHz lowpass stopband gain {gain}");

        let out = highpass(&high_signal, 1, FS, 1000.0, q).unwrap();
        let gain = relative_gain_db(&out, &high_signal, 1);
        assert!(gain.abs() < 0.2, "10 kHz highpass passband gain {gain}");

        let low_signal = tone_for_filter(50.0, FS);
        let out = highpass(&low_signal, 1, FS, 1000.0, q).unwrap();
        let gain = relative_gain_db(&out, &low_signal, 1);
        assert!(gain < -20.0, "50 Hz highpass stopband gain {gain}");

        for bad in [
            lowpass(&low_signal, 1, FS, 0.0, q),
            lowpass(&low_signal, 1, FS, 24_000.0, q),
            lowpass(&low_signal, 1, FS, f64::NAN, q),
            lowpass(&low_signal, 1, FS, 1000.0, 0.0),
            lowpass(&low_signal, 1, FS, 1000.0, -1.0),
            lowpass(&low_signal, 1, 0, 1000.0, q),
            lowpass(&low_signal, 7, FS, 1000.0, q),
            lowpass(&[f32::INFINITY], 1, FS, 1000.0, q),
        ] {
            assert!(bad.is_err());
        }
    }

    #[test]
    fn bandpass_and_notch_select_frequencies() {
        let center_signal = tone_for_filter(1000.0, FS);
        let out = bandpass(&center_signal, 1, FS, 1000.0, 2.0).unwrap();
        let gain = relative_gain_db(&out, &center_signal, 1);
        assert!(gain.abs() < 0.2, "bandpass center gain {gain}");

        for freq in [100.0, 10_000.0] {
            let signal = tone_for_filter(freq, FS);
            let out = bandpass(&signal, 1, FS, 1000.0, 2.0).unwrap();
            let gain = relative_gain_db(&out, &signal, 1);
            assert!(gain < -12.0, "bandpass {freq} Hz gain {gain}");
        }

        let out = notch(&center_signal, 1, FS, 1000.0, 2.0).unwrap();
        let gain = relative_gain_db(&out, &center_signal, 1);
        assert!(gain < -25.0, "notch target gain {gain}");

        let far = tone_for_filter(5000.0, FS);
        let out = notch(&far, 1, FS, 1000.0, 2.0).unwrap();
        let gain = relative_gain_db(&out, &far, 1);
        assert!((-1.0..0.2).contains(&gain), "notch distant gain {gain}");

        assert!(bandpass(&center_signal, 1, FS, 1000.0, 0.0).is_err());
        assert!(notch(&center_signal, 1, FS, 30_000.0, 1.0).is_err());
    }

    #[test]
    fn eq_band_boosts_target_and_shelves_shape_bands() {
        let target = tone_for_filter(1000.0, FS);
        let boosted = eq_band(&target, 1, FS, 1000.0, 6.0, 1.0).unwrap();
        let gain = relative_gain_db(&boosted, &target, 1);
        assert!((gain - 6.0).abs() < 0.2, "eq boost gain {gain}");

        let cut = eq_band(&target, 1, FS, 1000.0, -6.0, 1.0).unwrap();
        let gain = relative_gain_db(&cut, &target, 1);
        assert!((gain + 6.0).abs() < 0.2, "eq cut gain {gain}");

        let unity = eq_band(&target, 1, FS, 1000.0, 0.0, 1.0).unwrap();
        for (after, before) in unity.iter().zip(&target) {
            assert!((after - before).abs() < 1e-6, "0 dB eq must be unity");
        }

        let q = std::f64::consts::FRAC_1_SQRT_2;
        let low = tone_for_filter(50.0, FS);
        let out = low_shelf(&low, 1, FS, 200.0, 6.0, q).unwrap();
        let gain = relative_gain_db(&out, &low, 1);
        assert!((gain - 6.0).abs() < 0.5, "low shelf boost {gain}");
        let high = tone_for_filter(10_000.0, FS);
        let out = low_shelf(&high, 1, FS, 200.0, 6.0, q).unwrap();
        let gain = relative_gain_db(&out, &high, 1);
        assert!(gain.abs() < 0.2, "low shelf leaves highs {gain}");

        let high = tone_for_filter(12_000.0, FS);
        let out = high_shelf(&high, 1, FS, 4000.0, 6.0, q).unwrap();
        let gain = relative_gain_db(&out, &high, 1);
        assert!((gain - 6.0).abs() < 0.5, "high shelf boost {gain}");
        let low = tone_for_filter(100.0, FS);
        let out = high_shelf(&low, 1, FS, 4000.0, -6.0, q).unwrap();
        let gain = relative_gain_db(&out, &low, 1);
        assert!(gain.abs() < 0.2, "high shelf leaves lows {gain}");

        assert!(eq_band(&target, 1, FS, 1000.0, f64::NAN, 1.0).is_err());
        assert!(low_shelf(&target, 1, FS, 1000.0, 6.0, 0.0).is_err());
        assert!(high_shelf(&target, 1, FS, 1000.0, f64::INFINITY, 1.0).is_err());
        let nan_biquad = Biquad {
            b0: f64::NAN,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
        };
        assert!(apply_biquad(&target, 1, &nan_biquad)
            .unwrap_err()
            .contains("finite"));
    }

    #[test]
    fn dc_remove_strips_offset_and_preserves_tone() {
        let frames = 9600;
        let mut input = sine_mono(1000.0, 0.5, frames, FS);
        for sample in &mut input {
            *sample += 0.5;
        }
        let original = input.clone();
        let out = dc_remove(&input, 1, FS).unwrap();
        assert_eq!(input, original);
        let tail = &out[frames / 2..];
        let mean = tail.iter().map(|&s| s as f64).sum::<f64>() / tail.len() as f64;
        assert!(mean.abs() < 1e-3, "residual DC offset {mean}");
        let ac = sine_mono(1000.0, 0.5, frames, FS);
        let gain = relative_gain_db(&out, &ac, 1);
        assert!(gain.abs() < 0.1, "1 kHz gain after DC removal {gain}");

        let stereo = stereo_from_mono(&input);
        let out = dc_remove(&stereo, 2, FS).unwrap();
        assert_eq!(out.len(), stereo.len());
        let tail = &out[(frames / 2) * 2..];
        let mean = tail.iter().map(|&s| s as f64).sum::<f64>() / tail.len() as f64;
        assert!(mean.abs() < 1e-3);

        assert!(dc_remove(&input, 1, 0).is_err());
        assert!(dc_remove(&input, 7, FS).is_err());
        assert!(dc_remove(&[f32::NAN], 1, FS).is_err());
    }

    #[test]
    fn compress_reduces_loud_bursts_and_is_unity_at_ratio_one() {
        let signal = sine_mono(1000.0, 1.0, 48_000, FS);
        let out = compress(&signal, 1, FS, -12.0, 4.0, 1.0, 100.0, 0.0).unwrap();
        assert_eq!(out.len(), signal.len());
        let gain = relative_gain_db(&out, &signal, 1);
        assert!((-10.0..-7.5).contains(&gain), "compressed tail gain {gain}");

        let unity = compress(&signal, 1, FS, -12.0, 1.0, 1.0, 100.0, 0.0).unwrap();
        for (after, before) in unity.iter().zip(&signal) {
            assert!((after - before).abs() < 1e-6, "ratio 1 must be unity");
        }

        let makeup = compress(&signal, 1, FS, 0.0, 1.0, 1.0, 100.0, 6.0).unwrap();
        let gain = relative_gain_db(&makeup, &signal, 1);
        assert!((gain - 6.0).abs() < 0.05, "makeup gain {gain}");

        let quiet = sine_mono(1000.0, 0.1, 48_000, FS);
        let out = compress(&quiet, 1, FS, -12.0, 4.0, 1.0, 100.0, 0.0).unwrap();
        for (after, before) in out.iter().zip(&quiet) {
            assert!((after - before).abs() < 1e-6, "below threshold unchanged");
        }

        // Stereo link: a quiet channel receives the same gain as the hot one.
        let hot = sine_mono(1000.0, 1.0, 4800, FS);
        let quiet_ch = sine_mono(1000.0, 0.1, 4800, FS);
        let mut linked = Vec::with_capacity(9600);
        for (&h, &q) in hot.iter().zip(&quiet_ch) {
            linked.push(h);
            linked.push(q);
        }
        let out = compress(&linked, 2, FS, -12.0, 4.0, 1.0, 100.0, 0.0).unwrap();
        let h_out: Vec<f32> = out.iter().step_by(2).copied().collect();
        let q_out: Vec<f32> = out.iter().skip(1).step_by(2).copied().collect();
        let h_gain = relative_gain_db(&h_out, &hot, 1);
        let q_gain = relative_gain_db(&q_out, &quiet_ch, 1);
        assert!((h_gain - q_gain).abs() < 0.15, "stereo gain link");

        for result in [
            compress(&signal, 1, FS, f64::NAN, 4.0, 1.0, 100.0, 0.0),
            compress(&signal, 1, FS, -12.0, 0.5, 1.0, 100.0, 0.0),
            compress(&signal, 1, FS, -12.0, f64::INFINITY, 1.0, 100.0, 0.0),
            compress(&signal, 1, FS, -12.0, 4.0, -1.0, 100.0, 0.0),
            compress(&signal, 1, FS, -12.0, 4.0, 1.0, -1.0, 0.0),
            compress(&signal, 1, FS, -12.0, 4.0, 1.0, 100.0, f64::NAN),
            compress(&signal, 1, 0, -12.0, 4.0, 1.0, 100.0, 0.0),
            compress(&signal, 7, FS, -12.0, 4.0, 1.0, 100.0, 0.0),
        ] {
            assert!(result.is_err());
        }
    }

    #[test]
    fn limit_strictly_caps_peaks_and_preserves_quiet_audio() {
        let ceiling_db = -1.0;
        let ceiling = 10f64.powf(ceiling_db / 20.0);
        let hot = sine_mono(1000.0, 2.0, 9600, FS);
        let original = hot.clone();
        let out = limit(&hot, 1, FS, ceiling_db, 50.0).unwrap();
        assert_eq!(hot, original, "input must not be mutated");
        let peak = out.iter().fold(0.0_f32, |max, &s| max.max(s.abs())) as f64;
        assert!(peak <= ceiling, "limited peak {peak} exceeds {ceiling}");
        assert!(peak > ceiling * 0.9, "limiter attenuated too much: {peak}");

        let quiet = sine_mono(1000.0, 0.25, 9600, FS);
        let out = limit(&quiet, 1, FS, ceiling_db, 50.0).unwrap();
        for (after, before) in out.iter().zip(&quiet) {
            assert!((after - before).abs() < 1e-6, "quiet audio unchanged");
        }

        // Isolated hot spike: exact ceiling, smooth surrounding samples.
        let mut spike = vec![0.0_f32; 2400];
        spike[1000] = 5.0;
        let out = limit(&spike, 1, FS, -6.0, 80.0).unwrap();
        let spike_ceiling = 10f64.powf(-6.0 / 20.0);
        let peak = out.iter().fold(0.0_f32, |max, &s| max.max(s.abs())) as f64;
        assert!(peak <= spike_ceiling, "spike peak {peak}");
        assert!(
            (out[1000].abs() as f64 - spike_ceiling).abs() < 1e-4,
            "spike should land on the ceiling"
        );

        // Linked stereo: both channels share the gain reduction.
        let left = sine_mono(1000.0, 2.0, 4800, FS);
        let right = sine_mono(1000.0, 0.5, 4800, FS);
        let mut stereo = Vec::with_capacity(9600);
        for (&l, &r) in left.iter().zip(&right) {
            stereo.push(l);
            stereo.push(r);
        }
        let stereo_ceiling = 0.5_f64;
        let out = limit(&stereo, 2, FS, 20.0 * stereo_ceiling.log10(), 50.0).unwrap();
        let peak = out.iter().fold(0.0_f32, |max, &s| max.max(s.abs())) as f64;
        assert!(peak <= stereo_ceiling, "stereo peak {peak}");
        let right_peak = out
            .iter()
            .skip(1)
            .step_by(2)
            .fold(0.0_f32, |max, &s| max.max(s.abs()));
        assert!(
            (0.1..=0.15).contains(&right_peak),
            "linked right peak {right_peak}"
        );

        assert!(limit(&hot, 1, FS, 1.0, 50.0).is_err());
        assert!(limit(&hot, 1, FS, f64::NAN, 50.0).is_err());
        assert!(limit(&hot, 1, FS, -1.0, 0.0).is_err());
        assert!(limit(&hot, 1, FS, -1.0, -5.0).is_err());
        assert!(limit(&hot, 1, FS, -1.0, f64::INFINITY).is_err());
        assert!(limit(&hot, 1, 0, -1.0, 50.0).is_err());
    }

    #[test]
    fn delay_produces_echo_at_exact_offset_with_feedback() {
        let mut impulse = vec![0.0_f32; 1600];
        impulse[0] = 1.0;
        let out = delay(&impulse, 1, FS, 10.0, 0.5, 1.0).unwrap();
        assert_eq!(out.len(), impulse.len());
        assert!(out[0].abs() < 1e-6, "wet-only suppresses dry");
        for (index, &sample) in out.iter().enumerate() {
            let expected = match index {
                480 => 1.0,
                960 => 0.5,
                1440 => 0.25,
                _ => 0.0,
            };
            assert!(
                (sample - expected).abs() < 1e-6,
                "delay sample {index}: {sample} != {expected}"
            );
        }

        let out = delay(&impulse, 1, FS, 10.0, 0.5, 0.5).unwrap();
        assert!((out[0] - 0.5).abs() < 1e-6);
        assert!((out[480] - 0.5).abs() < 1e-6);
        assert!((out[960] - 0.25).abs() < 1e-6);
        assert!((out[1440] - 0.125).abs() < 1e-6);

        let dry = delay(&impulse, 1, FS, 10.0, 0.5, 0.0).unwrap();
        assert_eq!(dry, impulse);

        let mut stereo = vec![0.0_f32; 3200];
        stereo[0] = 1.0;
        let original = stereo.clone();
        let out = delay(&stereo, 2, FS, 10.0, 0.2, 1.0).unwrap();
        assert_eq!(stereo, original);
        assert!((out[960] - 1.0).abs() < 1e-6, "left echo");
        assert!(out[961].abs() < 1e-6, "right channel stays silent");
        assert!((out[1920] - 0.2).abs() < 1e-6);

        for result in [
            delay(&impulse, 1, 0, 10.0, 0.5, 0.5),
            delay(&impulse, 1, FS, 0.0, 0.5, 0.5),
            delay(&impulse, 1, FS, -1.0, 0.5, 0.5),
            delay(&impulse, 1, FS, f64::NAN, 0.5, 0.5),
            delay(&impulse, 1, FS, 10.0, 1.0, 0.5),
            delay(&impulse, 1, FS, 10.0, -0.1, 0.5),
            delay(&impulse, 1, FS, 10.0, 0.5, 1.1),
            delay(&impulse, 1, FS, 10.0, 0.5, -0.1),
            delay(&impulse, 3, FS, 10.0, 0.5, 0.5),
        ] {
            assert!(result.is_err());
        }
    }

    #[test]
    fn synthesis_sine_and_silence_have_expected_shape() {
        assert_eq!(NoiseColor::parse("white").unwrap(), NoiseColor::White);
        assert_eq!(NoiseColor::parse(" Pink ").unwrap(), NoiseColor::Pink);
        assert!(NoiseColor::parse("blue").unwrap_err().contains("white"));

        let out = sine(1000.0, 0.1, FS, 0.5).unwrap();
        assert_eq!(out.len(), 4800);
        assert!(out[0].abs() < 1e-7);
        for n in (0..out.len()).step_by(37) {
            let expected = (TAU * 1000.0 * n as f64 / FS as f64).sin() * 0.5;
            assert!(
                (out[n] as f64 - expected).abs() < 1e-5,
                "sine mismatch at {n}"
            );
        }
        let peak = out.iter().fold(0.0_f32, |max, &s| max.max(s.abs()));
        assert!((peak - 0.5).abs() < 1e-3);
        assert!(sine(0.0, 0.01, FS, 1.0).unwrap().iter().all(|&s| s == 0.0));
        assert!(sine(1000.0, 0.01, FS, 0.0)
            .unwrap()
            .iter()
            .all(|&s| s == 0.0));
        assert!(sine(1000.0, 0.0, FS, 1.0).unwrap().is_empty());

        for result in [
            sine(-1.0, 0.1, FS, 0.5),
            sine(f64::NAN, 0.1, FS, 0.5),
            sine(1000.0, -0.1, FS, 0.5),
            sine(1000.0, f64::INFINITY, FS, 0.5),
            sine(1000.0, 0.1, 0, 0.5),
            sine(1000.0, 0.1, FS, -0.5),
            sine(1000.0, 0.1, FS, f64::NAN),
            sine(1000.0, 1e9, FS, 0.5),
        ] {
            assert!(result.is_err());
        }

        let silent = silence(0.01, FS, 2).unwrap();
        assert_eq!(silent.len(), 960);
        assert!(silent.iter().all(|&s| s == 0.0));
        assert!(silence(0.01, FS, 3).unwrap().len() == 1440);
        assert!(silence(0.0, FS, 2).unwrap().is_empty());
        assert!(silence(0.01, FS, 0).is_err());
        assert!(silence(0.01, 0, 2).is_err());
        assert!(silence(-0.01, FS, 2).is_err());
        assert!(silence(1e9, FS, 2).is_err());
    }

    #[test]
    fn synthesis_noise_white_and_pink_are_deterministic_and_colored() {
        let white_a = noise(0.1, FS, NoiseColor::White, 1.0, Some(7)).unwrap();
        let white_b = noise(0.1, FS, NoiseColor::White, 1.0, Some(7)).unwrap();
        let white_c = noise(0.1, FS, NoiseColor::White, 1.0, Some(8)).unwrap();
        assert_eq!(white_a.len(), 4800);
        assert_eq!(white_a, white_b);
        assert_ne!(white_a, white_c);
        assert!(white_a.iter().all(|&s| s.abs() <= 1.0));
        let white_peak = white_a.iter().fold(0.0_f32, |m, &s| m.max(s.abs()));
        assert!(white_peak > 0.8);
        let white_rms = (white_a
            .iter()
            .map(|&s| (s as f64) * (s as f64))
            .sum::<f64>()
            / white_a.len() as f64)
            .sqrt();
        assert!((white_rms - 0.577).abs() < 0.05, "white rms {white_rms}");
        let unseeded = noise(0.01, FS, NoiseColor::White, 0.25, None).unwrap();
        assert_eq!(unseeded.len(), 480);
        assert!(unseeded.iter().all(|&s| s.abs() <= 0.25));

        let pink_a = noise(0.2, FS, NoiseColor::Pink, 1.0, Some(7)).unwrap();
        let pink_b = noise(0.2, FS, NoiseColor::Pink, 1.0, Some(7)).unwrap();
        let pink_c = noise(0.2, FS, NoiseColor::Pink, 1.0, Some(8)).unwrap();
        assert_eq!(pink_a.len(), 9600);
        assert_eq!(pink_a, pink_b);
        assert_ne!(pink_a, pink_c);
        assert!(pink_a.iter().all(|&s| s.abs() <= 1.2));
        let pink_peak = pink_a.iter().fold(0.0_f32, |m, &s| m.max(s.abs()));
        assert!(pink_peak > 0.4, "pink peak {pink_peak}");

        // Pink noise concentrates energy at low frequencies: its normalized
        // first-difference energy is much smaller than white noise's.
        let diff_ratio = |samples: &[f32]| {
            let mean_sq =
                samples.iter().map(|&s| (s as f64).powi(2)).sum::<f64>() / samples.len() as f64;
            let diff_sq = samples
                .windows(2)
                .map(|w| (w[1] as f64 - w[0] as f64).powi(2))
                .sum::<f64>()
                / (samples.len() - 1) as f64;
            diff_sq / (2.0 * mean_sq)
        };
        let white_ratio = diff_ratio(&white_a);
        let pink_ratio = diff_ratio(&pink_a);
        assert!(white_ratio > 0.85, "white diff ratio {white_ratio}");
        assert!(
            pink_ratio < white_ratio * 0.4,
            "pink diff ratio {pink_ratio} vs white {white_ratio}"
        );

        let half = noise(0.1, FS, NoiseColor::White, 0.5, Some(7)).unwrap();
        assert!(half.iter().all(|&s| s.abs() <= 0.5));

        for result in [
            noise(0.1, FS, NoiseColor::White, -0.5, Some(1)),
            noise(0.1, FS, NoiseColor::White, f64::NAN, Some(1)),
            noise(-0.1, FS, NoiseColor::White, 0.5, Some(1)),
            noise(0.1, 0, NoiseColor::White, 0.5, Some(1)),
            noise(1e9, FS, NoiseColor::Pink, 0.5, Some(1)),
        ] {
            assert!(result.is_err());
        }
    }

    #[test]
    fn synthesis_chirp_linear_and_logarithmic() {
        let linear = chirp(100.0, 1000.0, 0.5, FS, 1.0, false).unwrap();
        assert_eq!(linear.len(), 24_000);
        assert!(linear[0].abs() < 1e-7);
        for n in (0..linear.len()).step_by(997) {
            let t = n as f64 / FS as f64;
            let phase = TAU * (100.0 * t + 0.5 * 900.0 * t * t / 0.5);
            assert!(
                (linear[n] as f64 - phase.sin()).abs() < 1e-4,
                "linear chirp mismatch at {n}"
            );
        }
        let crossings = |samples: &[f32]| {
            samples
                .windows(2)
                .filter(|w| w[0] < 0.0 && w[1] >= 0.0)
                .count()
        };
        let linear_first = crossings(&linear[..6000]);
        let linear_last = crossings(&linear[18_000..]);
        assert!(
            linear_last > linear_first * 3,
            "linear chirp rises: {linear_first} -> {linear_last}"
        );
        let linear_total = crossings(&linear);

        let log = chirp(100.0, 1000.0, 0.5, FS, 1.0, true).unwrap();
        assert_eq!(log.len(), 24_000);
        assert!(log[0].abs() < 1e-7);
        for n in (0..log.len()).step_by(997) {
            let t = n as f64 / FS as f64;
            let ratio: f64 = 10.0;
            let phase = TAU * 100.0 * 0.5 * (ratio.powf(t / 0.5) - 1.0) / ratio.ln();
            assert!(
                (log[n] as f64 - phase.sin()).abs() < 1e-4,
                "log chirp mismatch at {n}"
            );
        }
        let log_first = crossings(&log[..6000]);
        let log_last = crossings(&log[18_000..]);
        assert!(
            log_last > log_first * 2,
            "log chirp rises: {log_first} -> {log_last}"
        );
        let log_total = crossings(&log);
        assert!(
            log_total < linear_total,
            "log sweep ends at higher frequency, fewer total cycles ({log_total} vs {linear_total})"
        );

        let constant_log = chirp(1000.0, 1000.0, 0.1, FS, 0.5, true).unwrap();
        let plain = sine(1000.0, 0.1, FS, 0.5).unwrap();
        for (a, b) in constant_log.iter().zip(&plain) {
            assert!((a - b).abs() < 1e-4, "equal log endpoints constant tone");
        }

        let rising_from_zero = chirp(0.0, 500.0, 0.1, FS, 0.5, false).unwrap();
        assert_eq!(rising_from_zero.len(), 4800);
        assert!(chirp(0.0, 500.0, 0.1, FS, 0.5, true).is_err());
        assert!(chirp(100.0, 0.0, 0.1, FS, 0.5, true).is_err());
        assert!(chirp(-1.0, 500.0, 0.1, FS, 0.5, false).is_err());
        assert!(chirp(100.0, 500.0, -0.1, FS, 0.5, false).is_err());
        assert!(chirp(100.0, 500.0, 0.1, 0, 0.5, false).is_err());
        assert!(chirp(100.0, 500.0, 0.1, FS, -0.5, false).is_err());
        assert!(chirp(100.0, 500.0, 1e9, FS, 0.5, false).is_err());
    }
}
