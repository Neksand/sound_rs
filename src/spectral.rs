//! Spectral analysis: STFT, ISTFT, spectrogram, mel-spectrogram and MFCC.

use num_complex::Complex32;
use realfft::RealFftPlanner;
use std::f64::consts::PI;

const WINDOW_SUM_EPSILON: f32 = 1e-11;

fn alloc_buffer<T: Clone>(len: usize, value: T, what: &str) -> Result<Vec<T>, String> {
    let mut buffer = Vec::new();
    buffer
        .try_reserve_exact(len)
        .map_err(|_| format!("Cannot allocate {what} buffer"))?;
    buffer.resize(len, value);
    Ok(buffer)
}

fn frames_of(samples: &[f32], channels: usize) -> Result<usize, String> {
    if channels == 0 || !samples.len().is_multiple_of(channels) {
        return Err("Audio buffer length must be a multiple of its channel count".to_string());
    }
    Ok(samples.len() / channels)
}

/// Analysis/synthesis window, computed in periodic form (`fftbins=True`) so
/// overlap-add stays constant.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Window {
    Hann,
    Hamming,
    Blackman,
    Rect,
}

#[allow(dead_code)]
impl Window {
    pub(crate) fn parse(name: &str) -> Result<Self, String> {
        match name.trim().to_ascii_lowercase().as_str() {
            "hann" => Ok(Self::Hann),
            "hamming" => Ok(Self::Hamming),
            "blackman" => Ok(Self::Blackman),
            "rect" | "boxcar" => Ok(Self::Rect),
            other => Err(format!(
                "Unknown window '{other}'; expected hann, hamming, blackman, or rect"
            )),
        }
    }

    fn values(self, n_fft: usize) -> Result<Vec<f32>, String> {
        let mut values = Vec::new();
        values
            .try_reserve_exact(n_fft)
            .map_err(|_| "Cannot allocate window buffer".to_string())?;
        let denominator = n_fft as f64;
        let two_pi = 2.0 * PI;
        for i in 0..n_fft {
            let phase = two_pi * i as f64 / denominator;
            let value = match self {
                Self::Hann => 0.5 - 0.5 * phase.cos(),
                Self::Hamming => 0.54 - 0.46 * phase.cos(),
                Self::Blackman => 0.42 - 0.5 * phase.cos() + 0.08 * (2.0 * phase).cos(),
                Self::Rect => 1.0,
            };
            values.push(value as f32);
        }
        Ok(values)
    }
}

fn validate_analysis(
    samples: &[f32],
    channels: usize,
    n_fft: usize,
    hop_length: Option<usize>,
) -> Result<(usize, usize, usize), String> {
    if n_fft < 2 {
        return Err(format!("n_fft must be at least 2, got {n_fft}"));
    }
    let hop = hop_length.unwrap_or((n_fft / 4).max(1));
    if hop == 0 {
        return Err("hop_length must be at least 1".to_string());
    }
    let frames = frames_of(samples, channels)?;
    crate::edit::check_finite(samples)?;
    Ok((frames, hop, n_fft / 2 + 1))
}

fn stft_time_frames(
    frames: usize,
    n_fft: usize,
    hop: usize,
    center: bool,
) -> Result<usize, String> {
    let available = if center {
        let pad = n_fft / 2;
        frames
            .checked_add(pad * 2)
            .ok_or_else(|| "STFT length is too large".to_string())?
    } else {
        frames
    };
    Ok(if available < n_fft {
        0
    } else {
        1 + (available - n_fft) / hop
    })
}

fn reflect_distance(distance: usize, frames: usize) -> usize {
    let period = 2 * (frames - 1);
    let mirrored = distance % period;
    if mirrored < frames {
        mirrored
    } else {
        period - mirrored
    }
}

fn padded_source_index(pos: usize, frames: usize, pad_left: usize) -> Option<usize> {
    if frames == 0 {
        return None;
    }
    if pos < pad_left {
        if frames < 2 {
            return None;
        }
        Some(reflect_distance(pad_left - pos, frames))
    } else if pos < pad_left + frames {
        Some(pos - pad_left)
    } else {
        if frames < 2 {
            return None;
        }
        let distance = pos - (pad_left + frames) + 1;
        Some(frames - 1 - reflect_distance(distance, frames))
    }
}

fn window_into(dst: &mut [f32], samples: &[f32], base: usize, stride: usize, window: &[f32]) {
    if stride == 1 {
        for (slot, (&sample, &weight)) in dst
            .iter_mut()
            .zip(samples[base..].iter().zip(window.iter()))
        {
            *slot = sample * weight;
        }
    } else {
        for (j, (slot, &weight)) in dst.iter_mut().zip(window.iter()).enumerate() {
            *slot = samples[base + j * stride] * weight;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn fill_windowed_frame(
    dst: &mut [f32],
    samples: &[f32],
    channels: usize,
    channel: usize,
    frame_index: usize,
    hop: usize,
    n_fft: usize,
    frames: usize,
    pad_left: usize,
    center: bool,
    window: &[f32],
) {
    let origin = frame_index * hop;
    if !center {
        window_into(dst, samples, origin * channels + channel, channels, window);
        return;
    }
    if origin >= pad_left && origin + n_fft <= pad_left + frames {
        let start = origin - pad_left;
        window_into(dst, samples, start * channels + channel, channels, window);
        return;
    }
    for (j, (slot, &weight)) in dst.iter_mut().zip(window.iter()).enumerate() {
        *slot = match padded_source_index(origin + j, frames, pad_left) {
            Some(source) => samples[source * channels + channel] * weight,
            None => 0.0,
        };
    }
}

#[allow(clippy::too_many_arguments)]
fn run_stft_frames<F>(
    samples: &[f32],
    channels: usize,
    frames: usize,
    n_fft: usize,
    hop: usize,
    window: &[f32],
    center: bool,
    time_frames: usize,
    mut on_frame: F,
) -> Result<(), String>
where
    F: FnMut(usize, usize, &[Complex32]),
{
    let mut planner = RealFftPlanner::<f32>::new();
    let r2c = planner.plan_fft_forward(n_fft);
    let mut input = r2c.make_input_vec();
    let mut spectrum = r2c.make_output_vec();
    let mut scratch = r2c.make_scratch_vec();
    let pad_left = n_fft / 2;
    for channel in 0..channels {
        for frame in 0..time_frames {
            fill_windowed_frame(
                &mut input, samples, channels, channel, frame, hop, n_fft, frames, pad_left,
                center, window,
            );
            r2c.process_with_scratch(&mut input, &mut spectrum, &mut scratch)
                .map_err(|error| format!("STFT failed: {error}"))?;
            on_frame(channel, frame, &spectrum);
        }
    }
    Ok(())
}

#[allow(dead_code)]
#[derive(Debug)]
pub(crate) struct StftOutput {
    pub data: Vec<Complex32>,
    pub channels: usize,
    pub freq_bins: usize,
    pub time_frames: usize,
}

#[allow(dead_code)]
pub(crate) fn stft(
    samples: &[f32],
    channels: usize,
    n_fft: usize,
    hop_length: Option<usize>,
    window: Window,
    center: bool,
) -> Result<StftOutput, String> {
    let (frames, hop, freq_bins) = validate_analysis(samples, channels, n_fft, hop_length)?;
    let time_frames = stft_time_frames(frames, n_fft, hop, center)?;
    let total = channels
        .checked_mul(freq_bins)
        .and_then(|product| product.checked_mul(time_frames))
        .ok_or_else(|| "STFT output is too large".to_string())?;
    let mut data = alloc_buffer(total, Complex32::new(0.0, 0.0), "STFT output")?;
    if time_frames > 0 {
        let window_values = window.values(n_fft)?;
        let channel_stride = freq_bins * time_frames;
        run_stft_frames(
            samples,
            channels,
            frames,
            n_fft,
            hop,
            &window_values,
            center,
            time_frames,
            |channel, frame, spectrum| {
                let base = channel * channel_stride;
                for (bin, value) in spectrum.iter().enumerate() {
                    data[base + bin * time_frames + frame] = *value;
                }
            },
        )?;
    }
    Ok(StftOutput {
        data,
        channels,
        freq_bins,
        time_frames,
    })
}

#[allow(dead_code)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn istft(
    spec: &[Complex32],
    channels: usize,
    freq_bins: usize,
    time_frames: usize,
    hop_length: Option<usize>,
    window: Window,
    center: bool,
    length: Option<usize>,
    n_fft: Option<usize>,
) -> Result<Vec<f32>, String> {
    if channels == 0 {
        return Err("Channel count must be positive".to_string());
    }
    if freq_bins < 2 {
        return Err(format!("freq_bins must be at least 2, got {freq_bins}"));
    }
    let n_fft = match n_fft {
        Some(n_fft) => {
            if n_fft < 2 {
                return Err(format!("n_fft must be at least 2, got {n_fft}"));
            }
            if freq_bins != n_fft / 2 + 1 {
                return Err(format!(
                    "freq_bins {freq_bins} does not match n_fft {n_fft} (expected {})",
                    n_fft / 2 + 1
                ));
            }
            n_fft
        }
        None => (freq_bins - 1)
            .checked_mul(2)
            .ok_or_else(|| "freq_bins is too large".to_string())?,
    };
    let hop = hop_length.unwrap_or((n_fft / 4).max(1));
    if hop == 0 {
        return Err("hop_length must be at least 1".to_string());
    }
    let expected = channels
        .checked_mul(freq_bins)
        .and_then(|product| product.checked_mul(time_frames))
        .ok_or_else(|| "ISTFT input is too large".to_string())?;
    if spec.len() != expected {
        return Err(format!(
            "Spectrum length {} does not match ({channels}, {freq_bins}, {time_frames}) = {expected}",
            spec.len()
        ));
    }
    for (index, value) in spec.iter().enumerate() {
        if !value.re.is_finite() || !value.im.is_finite() {
            return Err(format!(
                "Spectrum contains a non-finite value at flat index {index}: ({}, {})",
                value.re, value.im
            ));
        }
    }

    let raw_len = if time_frames == 0 {
        0
    } else {
        (time_frames - 1)
            .checked_mul(hop)
            .and_then(|product| product.checked_add(n_fft))
            .ok_or_else(|| "ISTFT output is too large".to_string())?
    };
    let pad = n_fft / 2;
    let (keep_start, keep_end, natural_len) = if center {
        let start = pad.min(raw_len);
        let end = raw_len.saturating_sub(pad).max(start);
        (start, end, end - start)
    } else {
        (0, raw_len, raw_len)
    };
    let out_frames = length.unwrap_or(natural_len);
    // With an explicit length, the centered right trim is replaced by fitting the
    // requested sample count, so the last partial hop stays reconstructable.
    let available_end = if length.is_some() { raw_len } else { keep_end };
    let total = out_frames
        .checked_mul(channels)
        .ok_or_else(|| "ISTFT output is too large".to_string())?;
    let mut output = alloc_buffer(total, 0.0_f32, "ISTFT output")?;

    if time_frames > 0 {
        let mut window_values = window.values(n_fft)?;
        let mut window_sum = alloc_buffer(raw_len, 0.0_f32, "ISTFT window sum")?;
        for frame in 0..time_frames {
            let base = frame * hop;
            let sum_slice = &mut window_sum[base..base + n_fft];
            for (sum, &weight) in sum_slice.iter_mut().zip(window_values.iter()) {
                *sum += weight * weight;
            }
        }
        for sum in &mut window_sum {
            *sum = if *sum > WINDOW_SUM_EPSILON {
                1.0 / *sum
            } else {
                0.0
            };
        }
        let scale = 1.0 / n_fft as f32;
        for weight in &mut window_values {
            *weight *= scale;
        }

        let mut channel_buf = alloc_buffer(raw_len, 0.0_f32, "ISTFT overlap")?;
        let mut planner = RealFftPlanner::<f32>::new();
        let c2r = planner.plan_fft_inverse(n_fft);
        let mut spectrum = c2r.make_input_vec();
        let mut time_buf = c2r.make_output_vec();
        let mut scratch = c2r.make_scratch_vec();
        let channel_stride = freq_bins * time_frames;
        for channel in 0..channels {
            channel_buf.fill(0.0);
            let channel_base = channel * channel_stride;
            for frame in 0..time_frames {
                for (bin, slot) in spectrum.iter_mut().enumerate() {
                    *slot = spec[channel_base + bin * time_frames + frame];
                }
                // The real inverse ignores imaginary DC and Nyquist components;
                // odd n_fft has no Nyquist bin, so its last bin is an ordinary one.
                spectrum[0].im = 0.0;
                if n_fft % 2 == 0 {
                    spectrum[freq_bins - 1].im = 0.0;
                }
                c2r.process_with_scratch(&mut spectrum, &mut time_buf, &mut scratch)
                    .map_err(|error| format!("ISTFT failed: {error}"))?;
                let base = frame * hop;
                let out_slice = &mut channel_buf[base..base + n_fft];
                for ((slot, &sample), &weight) in out_slice
                    .iter_mut()
                    .zip(time_buf.iter())
                    .zip(window_values.iter())
                {
                    *slot += sample * weight;
                }
            }
            let copy_len = available_end.saturating_sub(keep_start).min(out_frames);
            for frame in 0..copy_len {
                let raw_index = keep_start + frame;
                output[frame * channels + channel] = channel_buf[raw_index] * window_sum[raw_index];
            }
        }
    }
    Ok(output)
}

#[allow(dead_code)]
#[derive(Debug)]
pub(crate) struct SpecOutput {
    pub data: Vec<f32>,
    pub channels: usize,
    pub freq_bins: usize,
    pub time_frames: usize,
}

#[allow(dead_code)]
pub(crate) fn spectrogram(
    samples: &[f32],
    channels: usize,
    n_fft: usize,
    hop_length: Option<usize>,
    power: f64,
    window: Window,
    center: bool,
) -> Result<SpecOutput, String> {
    if !power.is_finite() || power <= 0.0 {
        return Err(format!(
            "power must be a positive finite number, got {power}"
        ));
    }
    let (frames, hop, freq_bins) = validate_analysis(samples, channels, n_fft, hop_length)?;
    let time_frames = stft_time_frames(frames, n_fft, hop, center)?;
    let total = channels
        .checked_mul(freq_bins)
        .and_then(|product| product.checked_mul(time_frames))
        .ok_or_else(|| "Spectrogram output is too large".to_string())?;
    let mut data = alloc_buffer(total, 0.0_f32, "spectrogram output")?;
    if time_frames > 0 {
        let window_values = window.values(n_fft)?;
        let channel_stride = freq_bins * time_frames;
        #[derive(Clone, Copy)]
        enum PowerMode {
            Magnitude,
            Power,
            General(f32),
        }
        let mode = if power == 1.0 {
            PowerMode::Magnitude
        } else if power == 2.0 {
            PowerMode::Power
        } else {
            PowerMode::General(power as f32 * 0.5)
        };
        run_stft_frames(
            samples,
            channels,
            frames,
            n_fft,
            hop,
            &window_values,
            center,
            time_frames,
            |channel, frame, spectrum| {
                let base = channel * channel_stride;
                for (bin, value) in spectrum.iter().enumerate() {
                    let energy = value.re * value.re + value.im * value.im;
                    let magnitude = match mode {
                        PowerMode::Magnitude => energy.sqrt(),
                        PowerMode::Power => energy,
                        PowerMode::General(exponent) => energy.powf(exponent),
                    };
                    data[base + bin * time_frames + frame] = magnitude;
                }
            },
        )?;
    }
    Ok(SpecOutput {
        data,
        channels,
        freq_bins,
        time_frames,
    })
}

fn hz_to_mel(hz: f64) -> f64 {
    let linear_spacing = 200.0 / 3.0;
    if hz >= 1000.0 {
        let log_step = 6.4_f64.ln() / 27.0;
        15.0 + (hz / 1000.0).ln() / log_step
    } else {
        hz / linear_spacing
    }
}

fn mel_to_hz(mel: f64) -> f64 {
    let linear_spacing = 200.0 / 3.0;
    if mel >= 15.0 {
        let log_step = 6.4_f64.ln() / 27.0;
        1000.0 * (log_step * (mel - 15.0)).exp()
    } else {
        linear_spacing * mel
    }
}

struct MelBand {
    start: usize,
    weights: Vec<f32>,
}

fn mel_filterbank(
    sample_rate: u32,
    n_fft: usize,
    n_mels: usize,
    fmin: f64,
    fmax: f64,
) -> Vec<MelBand> {
    let min_mel = hz_to_mel(fmin);
    let max_mel = hz_to_mel(fmax);
    let mut mel_points = Vec::with_capacity(n_mels + 2);
    for i in 0..=n_mels + 1 {
        let hz = if i == 0 {
            fmin
        } else if i == n_mels + 1 {
            fmax
        } else {
            let mel = min_mel + (max_mel - min_mel) * i as f64 / (n_mels + 1) as f64;
            mel_to_hz(mel)
        };
        mel_points.push(hz);
    }

    let freq_bins = n_fft / 2 + 1;
    let sr = sample_rate as f64;
    let n_fft_f64 = n_fft as f64;
    let fft_freqs: Vec<f64> = (0..freq_bins)
        .map(|bin| bin as f64 * sr / n_fft_f64)
        .collect();
    let mut bands = Vec::with_capacity(n_mels);
    for m in 0..n_mels {
        let lower = mel_points[m];
        let center = mel_points[m + 1];
        let upper = mel_points[m + 2];
        let enorm = 2.0 / (upper - lower);
        let mut start = 0;
        let mut weights = Vec::new();
        for (bin, &freq) in fft_freqs.iter().enumerate() {
            let lower_slope = (freq - lower) / (center - lower);
            let upper_slope = (upper - freq) / (upper - center);
            let weight = lower_slope.min(upper_slope).max(0.0);
            if weight > 0.0 {
                if weights.is_empty() {
                    start = bin;
                }
                weights.push((weight * enorm) as f32);
            }
        }
        bands.push(MelBand { start, weights });
    }
    bands
}

fn power_to_db(data: &mut [f32]) {
    const AMIN: f64 = 1e-10;
    const TOP_DB: f64 = 80.0;
    let max_linear = data
        .iter()
        .fold(0.0_f64, |max, &value| max.max(value as f64));
    let max_db = 10.0 * max_linear.max(AMIN).log10();
    let floor = (max_db - TOP_DB) as f32;
    for value in data.iter_mut() {
        let db_value = 10.0 * (*value as f64).max(AMIN).log10();
        *value = (db_value as f32).max(floor);
    }
}

#[allow(dead_code)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn mel_spectrogram(
    samples: &[f32],
    channels: usize,
    sample_rate: u32,
    n_fft: usize,
    hop_length: Option<usize>,
    n_mels: usize,
    fmin: f64,
    fmax: Option<f64>,
    power: f64,
    window: Window,
    center: bool,
    db: bool,
) -> Result<SpecOutput, String> {
    if sample_rate == 0 {
        return Err("sample_rate must be positive".to_string());
    }
    if n_mels == 0 {
        return Err("n_mels must be at least 1".to_string());
    }
    let nyquist = f64::from(sample_rate) / 2.0;
    let fmax = fmax.unwrap_or(nyquist);
    if !fmin.is_finite() || !fmax.is_finite() {
        return Err("fmin and fmax must be finite".to_string());
    }
    if fmin < 0.0 || fmin >= fmax {
        return Err(format!(
            "fmin ({fmin}) must be non-negative and less than fmax ({fmax})"
        ));
    }
    if fmax > nyquist {
        return Err(format!(
            "fmax ({fmax}) must not exceed the Nyquist frequency ({nyquist})"
        ));
    }
    if !power.is_finite() || power <= 0.0 {
        return Err(format!(
            "power must be a positive finite number, got {power}"
        ));
    }

    let spec = spectrogram(samples, channels, n_fft, hop_length, power, window, center)?;
    let bands = mel_filterbank(sample_rate, n_fft, n_mels, fmin, fmax);
    let time_frames = spec.time_frames;
    let total = channels
        .checked_mul(n_mels)
        .and_then(|product| product.checked_mul(time_frames))
        .ok_or_else(|| "Mel spectrogram output is too large".to_string())?;
    let mut data = alloc_buffer(total, 0.0_f32, "mel spectrogram output")?;
    let spec_channel_stride = spec.freq_bins * time_frames;
    let mel_channel_stride = n_mels * time_frames;
    for channel in 0..channels {
        let spec_base = channel * spec_channel_stride;
        let mel_base = channel * mel_channel_stride;
        for (band_index, band) in bands.iter().enumerate() {
            if band.weights.is_empty() || time_frames == 0 {
                continue;
            }
            let out_start = mel_base + band_index * time_frames;
            let out_row = &mut data[out_start..out_start + time_frames];
            for (offset, &weight) in band.weights.iter().enumerate() {
                let spec_start = spec_base + (band.start + offset) * time_frames;
                let spec_row = &spec.data[spec_start..spec_start + time_frames];
                for (out, &value) in out_row.iter_mut().zip(spec_row.iter()) {
                    *out += weight * value;
                }
            }
        }
    }
    if db {
        power_to_db(&mut data);
    }
    Ok(SpecOutput {
        data,
        channels,
        freq_bins: n_mels,
        time_frames,
    })
}

#[allow(dead_code)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn mfcc(
    samples: &[f32],
    channels: usize,
    sample_rate: u32,
    n_mfcc: usize,
    n_fft: usize,
    hop_length: Option<usize>,
    n_mels: usize,
    fmin: f64,
    fmax: Option<f64>,
    window: Window,
    center: bool,
) -> Result<SpecOutput, String> {
    if n_mfcc == 0 || n_mfcc > n_mels {
        return Err(format!(
            "n_mfcc ({n_mfcc}) must be between 1 and n_mels ({n_mels})"
        ));
    }
    let mel = mel_spectrogram(
        samples,
        channels,
        sample_rate,
        n_fft,
        hop_length,
        n_mels,
        fmin,
        fmax,
        2.0,
        window,
        center,
        true,
    )?;
    let time_frames = mel.time_frames;
    let basis_len = n_mfcc
        .checked_mul(n_mels)
        .ok_or_else(|| "MFCC basis is too large".to_string())?;
    let mut basis = alloc_buffer(basis_len, 0.0_f64, "MFCC basis")?;
    for k in 0..n_mfcc {
        let scale = if k == 0 {
            (1.0 / n_mels as f64).sqrt()
        } else {
            (2.0 / n_mels as f64).sqrt()
        };
        for mel_index in 0..n_mels {
            let angle = PI * k as f64 * (mel_index as f64 + 0.5) / n_mels as f64;
            basis[k * n_mels + mel_index] = scale * angle.cos();
        }
    }
    let total = channels
        .checked_mul(n_mfcc)
        .and_then(|product| product.checked_mul(time_frames))
        .ok_or_else(|| "MFCC output is too large".to_string())?;
    let mut data = alloc_buffer(total, 0.0_f32, "MFCC output")?;
    let acc_len = n_mfcc
        .checked_mul(time_frames)
        .ok_or_else(|| "MFCC output is too large".to_string())?;
    let mut channel_acc = alloc_buffer(acc_len, 0.0_f64, "MFCC accumulation")?;
    let mel_channel_stride = n_mels * time_frames;
    let mfcc_channel_stride = n_mfcc * time_frames;
    for channel in 0..channels {
        channel_acc.fill(0.0);
        let mel_base = channel * mel_channel_stride;
        for k in 0..n_mfcc {
            let row = &mut channel_acc[k * time_frames..(k + 1) * time_frames];
            for mel_index in 0..n_mels {
                let weight = basis[k * n_mels + mel_index];
                let src_start = mel_base + mel_index * time_frames;
                let src_row = &mel.data[src_start..src_start + time_frames];
                for (acc, &value) in row.iter_mut().zip(src_row.iter()) {
                    *acc += weight * f64::from(value);
                }
            }
        }
        let out_base = channel * mfcc_channel_stride;
        for (index, &value) in channel_acc.iter().enumerate() {
            data[out_base + index] = value as f32;
        }
    }
    Ok(SpecOutput {
        data,
        channels,
        freq_bins: n_mfcc,
        time_frames,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine(freq: f64, sample_rate: u32, frames: usize, amplitude: f32) -> Vec<f32> {
        (0..frames)
            .map(|n| {
                let phase = 2.0 * PI * freq * n as f64 / f64::from(sample_rate);
                amplitude * phase.sin() as f32
            })
            .collect()
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| (x - y).abs())
            .fold(0.0_f32, f32::max)
    }

    #[test]
    fn window_parse_and_periodic_values() {
        assert_eq!(Window::parse("hann").unwrap(), Window::Hann);
        assert_eq!(Window::parse("hamming").unwrap(), Window::Hamming);
        assert_eq!(Window::parse("blackman").unwrap(), Window::Blackman);
        assert_eq!(Window::parse("rect").unwrap(), Window::Rect);
        assert_eq!(Window::parse("boxcar").unwrap(), Window::Rect);
        assert_eq!(Window::parse("Hamming").unwrap(), Window::Hamming);
        assert!(Window::parse("kaiser")
            .unwrap_err()
            .contains("Unknown window"));

        let hann = Window::Hann.values(4).unwrap();
        let expected_hann = [0.0, 0.5, 1.0, 0.5];
        for (got, expected) in hann.iter().zip(expected_hann) {
            assert!((*got - expected).abs() < 1e-7);
        }
        let hamming = Window::Hamming.values(4).unwrap();
        let expected_hamming = [0.08, 0.54, 1.0, 0.54];
        for (got, expected) in hamming.iter().zip(expected_hamming) {
            assert!((*got - expected).abs() < 1e-7);
        }
        let blackman = Window::Blackman.values(4).unwrap();
        let expected_blackman = [0.0, 0.34, 1.0, 0.34];
        for (got, expected) in blackman.iter().zip(expected_blackman) {
            assert!((*got - expected).abs() < 1e-7);
        }
        assert_eq!(Window::Rect.values(4).unwrap(), vec![1.0; 4]);
    }

    #[test]
    fn stft_shapes_padding_and_validation() {
        let mono = sine(440.0, 44100, 44100, 0.5);
        let out = stft(&mono, 1, 1024, Some(256), Window::Hann, true).unwrap();
        assert_eq!(out.channels, 1);
        assert_eq!(out.freq_bins, 513);
        assert_eq!(out.time_frames, 1 + 44100 / 256);
        assert_eq!(out.data.len(), out.freq_bins * out.time_frames);
        assert!(out
            .data
            .iter()
            .all(|value| value.re.is_finite() && value.im.is_finite()));

        let uncentered = stft(&mono, 1, 1024, Some(256), Window::Hann, false).unwrap();
        assert_eq!(uncentered.time_frames, 1 + (44100 - 1024) / 256);
        assert_eq!(
            uncentered.data.len(),
            uncentered.freq_bins * uncentered.time_frames
        );

        let short = [0.25_f32];
        let centered = stft(&short, 1, 8, Some(2), Window::Hann, true).unwrap();
        assert_eq!(centered.time_frames, 1);
        assert_eq!(centered.data.len(), 5);
        let uncentered_short = stft(&short, 1, 8, Some(2), Window::Hann, false).unwrap();
        assert_eq!(uncentered_short.time_frames, 0);
        assert!(uncentered_short.data.is_empty());
        let empty: [f32; 0] = [];
        let centered_empty = stft(&empty, 1, 8, Some(2), Window::Hann, true).unwrap();
        assert_eq!(centered_empty.time_frames, 1);
        assert!(centered_empty
            .data
            .iter()
            .all(|value| value.re == 0.0 && value.im == 0.0));

        let default_hop = stft(&mono, 1, 1024, None, Window::Hann, true).unwrap();
        assert_eq!(default_hop.time_frames, 1 + 44100 / 256);

        assert!(stft(&short, 1, 1, Some(1), Window::Hann, true)
            .unwrap_err()
            .contains("n_fft"));
        assert!(stft(&short, 1, 8, Some(0), Window::Hann, true)
            .unwrap_err()
            .contains("hop_length"));
        assert!(stft(&[f32::NAN], 1, 8, Some(2), Window::Hann, true)
            .unwrap_err()
            .contains("non-finite"));
        assert!(stft(&short, 0, 8, Some(2), Window::Hann, true).is_err());
        assert!(stft(&[0.0, 1.0, 2.0], 2, 8, Some(2), Window::Hann, true).is_err());
    }

    #[test]
    fn stft_localizes_sine_peak_to_expected_bin() {
        let sample_rate = 44100;
        let n_fft = 1024;
        let signal = sine(440.0, sample_rate, 8192, 0.5);
        let out = stft(&signal, 1, n_fft, Some(256), Window::Hann, true).unwrap();
        let expected_bin = (440.0 * n_fft as f64 / sample_rate as f64).round() as usize;
        let frame = out.time_frames / 2;
        let peak_bin = (0..out.freq_bins)
            .max_by(|&a, &b| {
                let ma = out.data[a * out.time_frames + frame].norm_sqr();
                let mb = out.data[b * out.time_frames + frame].norm_sqr();
                ma.partial_cmp(&mb).unwrap()
            })
            .unwrap();
        assert_eq!(peak_bin, expected_bin);
    }

    #[test]
    fn stft_istft_roundtrip_centered_mono_and_stereo() {
        let sample_rate = 16000;
        let frames = 13579;
        let n_fft = 1024;
        let hop = 256;
        for window in [Window::Hann, Window::Hamming, Window::Blackman] {
            let mono = sine(440.0, sample_rate, frames, 0.5);
            let spec = stft(&mono, 1, n_fft, Some(hop), window, true).unwrap();
            let restored = istft(
                &spec.data,
                1,
                spec.freq_bins,
                spec.time_frames,
                Some(hop),
                window,
                true,
                Some(frames),
                None,
            )
            .unwrap();
            assert_eq!(restored.len(), frames);
            let error = max_abs_diff(&mono, &restored);
            assert!(error < 1e-5, "{window:?} mono roundtrip error {error}");

            let mut stereo = Vec::with_capacity(frames * 2);
            for n in 0..frames {
                let t = n as f64 / f64::from(sample_rate);
                let phase = 2.0 * PI * (200.0 * t + 600.0 * t * t);
                stereo.push(0.5 * phase.sin() as f32);
                stereo.push(0.4 * (phase * 1.3).cos() as f32);
            }
            let spec = stft(&stereo, 2, n_fft, Some(hop), window, true).unwrap();
            assert_eq!(spec.channels, 2);
            assert_eq!(spec.data.len(), 2 * spec.freq_bins * spec.time_frames);
            let restored = istft(
                &spec.data,
                2,
                spec.freq_bins,
                spec.time_frames,
                Some(hop),
                window,
                true,
                Some(frames),
                None,
            )
            .unwrap();
            assert_eq!(restored.len(), frames * 2);
            let error = max_abs_diff(&stereo, &restored);
            assert!(error < 1e-5, "{window:?} stereo roundtrip error {error}");
        }
    }

    #[test]
    fn stft_istft_roundtrip_odd_n_fft() {
        let sample_rate = 16000;
        let frames = 1000;
        let hop = 31;
        let signal = sine(440.0, sample_rate, frames, 0.2);
        for n_fft in [127, 255] {
            let spec = stft(&signal, 1, n_fft, Some(hop), Window::Hann, true).unwrap();
            assert_eq!(spec.freq_bins, n_fft / 2 + 1);
            let restored = istft(
                &spec.data,
                1,
                spec.freq_bins,
                spec.time_frames,
                Some(hop),
                Window::Hann,
                true,
                Some(frames),
                Some(n_fft),
            )
            .unwrap();
            assert_eq!(restored.len(), frames);
            let error = max_abs_diff(&signal, &restored);
            assert!(error < 1e-5, "n_fft {n_fft} roundtrip error {error}");
        }
        let spec = stft(&signal, 1, 127, Some(hop), Window::Hann, true).unwrap();
        assert!(istft(
            &spec.data,
            1,
            spec.freq_bins,
            spec.time_frames,
            Some(hop),
            Window::Hann,
            true,
            None,
            Some(128),
        )
        .unwrap_err()
        .contains("does not match"));
        assert!(istft(
            &spec.data,
            1,
            spec.freq_bins,
            spec.time_frames,
            Some(hop),
            Window::Hann,
            true,
            None,
            Some(1),
        )
        .unwrap_err()
        .contains("n_fft"));
    }

    #[test]
    fn istft_fits_explicit_length_and_centered_default() {
        let sample_rate = 16000;
        let frames = 13579;
        let n_fft = 1024;
        let hop = 256;
        let mono = sine(440.0, sample_rate, frames, 0.5);
        let spec = stft(&mono, 1, n_fft, Some(hop), Window::Hann, true).unwrap();
        let full = istft(
            &spec.data,
            1,
            spec.freq_bins,
            spec.time_frames,
            Some(hop),
            Window::Hann,
            true,
            None,
            None,
        )
        .unwrap();
        let expected_default = hop * (spec.time_frames - 1);
        assert_eq!(full.len(), expected_default);
        assert!(max_abs_diff(&mono[..expected_default], &full) < 1e-5);

        let short = istft(
            &spec.data,
            1,
            spec.freq_bins,
            spec.time_frames,
            Some(hop),
            Window::Hann,
            true,
            Some(500),
            None,
        )
        .unwrap();
        assert_eq!(short.len(), 500);
        assert!(max_abs_diff(&mono[..500], &short) < 1e-5);

        let long_len = 20000;
        let long = istft(
            &spec.data,
            1,
            spec.freq_bins,
            spec.time_frames,
            Some(hop),
            Window::Hann,
            true,
            Some(long_len),
            None,
        )
        .unwrap();
        assert_eq!(long.len(), long_len);
        assert!(max_abs_diff(&mono, &long[..frames]) < 1e-5);
        let reconstructable = (spec.time_frames - 1) * hop + n_fft - n_fft / 2;
        assert!(reconstructable > frames && reconstructable < long_len);
        assert!(long[reconstructable..].iter().all(|&value| value == 0.0));
    }

    #[test]
    fn stft_istft_roundtrip_uncentered_windows() {
        let sample_rate = 22050;
        let n_fft = 1024;
        let hop = 256;
        let aligned_frames = n_fft + 40 * hop;

        // Hamming is non-zero at the edges, so an aligned signal roundtrips everywhere.
        let signal = sine(330.0, sample_rate, aligned_frames, 0.5);
        let spec = stft(&signal, 1, n_fft, Some(hop), Window::Hamming, false).unwrap();
        let restored = istft(
            &spec.data,
            1,
            spec.freq_bins,
            spec.time_frames,
            Some(hop),
            Window::Hamming,
            false,
            Some(aligned_frames),
            None,
        )
        .unwrap();
        assert_eq!(restored.len(), aligned_frames);
        let error = max_abs_diff(&signal, &restored);
        assert!(error < 1e-5, "Hamming uncentered error {error}");

        // Periodic Hann hits zero at the frame edges; the stable COLA region is the interior.
        let spec = stft(&signal, 1, n_fft, Some(hop), Window::Hann, false).unwrap();
        let restored = istft(
            &spec.data,
            1,
            spec.freq_bins,
            spec.time_frames,
            Some(hop),
            Window::Hann,
            false,
            Some(aligned_frames),
            None,
        )
        .unwrap();
        let start = n_fft;
        let end = aligned_frames - n_fft;
        let error = max_abs_diff(&signal[start..end], &restored[start..end]);
        assert!(error < 1e-5, "Hann uncentered interior error {error}");

        // Non-power-of-two stereo chirp: frames cover all but the unaligned tail.
        let frames = 13579;
        let mut stereo = Vec::with_capacity(frames * 2);
        for n in 0..frames {
            let t = n as f64 / f64::from(sample_rate);
            let phase = 2.0 * PI * (180.0 * t + 500.0 * t * t);
            stereo.push(0.5 * phase.sin() as f32);
            stereo.push(0.4 * (phase * 1.1).sin() as f32);
        }
        let spec = stft(&stereo, 2, n_fft, Some(hop), Window::Hamming, false).unwrap();
        let restored = istft(
            &spec.data,
            2,
            spec.freq_bins,
            spec.time_frames,
            Some(hop),
            Window::Hamming,
            false,
            Some(frames),
            None,
        )
        .unwrap();
        let covered_frames = (spec.time_frames - 1) * hop + n_fft;
        assert!(covered_frames < frames);
        let error = max_abs_diff(
            &stereo[..covered_frames * 2],
            &restored[..covered_frames * 2],
        );
        assert!(error < 1e-5, "stereo uncentered error {error}");
        assert!(restored[covered_frames * 2..]
            .iter()
            .all(|&value| value == 0.0));
    }

    #[test]
    fn istft_validates_shape_and_values() {
        let spectrum = vec![Complex32::new(0.0, 0.0); 5 * 2];
        assert!(
            istft(&spectrum, 1, 1, 2, None, Window::Hann, true, None, None)
                .unwrap_err()
                .contains("freq_bins")
        );
        assert!(
            istft(&spectrum, 1, 5, 2, Some(0), Window::Hann, true, None, None)
                .unwrap_err()
                .contains("hop_length")
        );
        assert!(
            istft(&spectrum, 1, 5, 3, Some(2), Window::Hann, true, None, None)
                .unwrap_err()
                .contains("does not match")
        );
        let mut bad_real = spectrum.clone();
        bad_real[3] = Complex32::new(f32::NAN, 0.0);
        assert!(
            istft(&bad_real, 1, 5, 2, Some(2), Window::Hann, true, None, None)
                .unwrap_err()
                .contains("non-finite")
        );
        let mut bad_imag = spectrum.clone();
        bad_imag[4] = Complex32::new(0.0, f32::INFINITY);
        assert!(
            istft(&bad_imag, 1, 5, 2, Some(2), Window::Hann, true, None, None)
                .unwrap_err()
                .contains("non-finite")
        );
        assert!(istft(&[], 0, 5, 0, Some(2), Window::Hann, true, None, None).is_err());

        let empty = istft(&[], 1, 5, 0, Some(2), Window::Hann, true, Some(7), None).unwrap();
        assert_eq!(empty, vec![0.0; 7]);
    }

    #[test]
    fn spectrogram_matches_stft_magnitudes_and_layout() {
        let sample_rate = 16000;
        let frames = 4096;
        let n_fft = 512;
        let hop = 128;
        let left = sine(440.0, sample_rate, frames, 0.5);
        let right = sine(880.0, sample_rate, frames, 0.5);
        let mut stereo = Vec::with_capacity(frames * 2);
        for i in 0..frames {
            stereo.push(left[i]);
            stereo.push(right[i]);
        }
        let spec = stft(&stereo, 2, n_fft, Some(hop), Window::Hann, true).unwrap();
        let magnitude = spectrogram(&stereo, 2, n_fft, Some(hop), 1.0, Window::Hann, true).unwrap();
        let power = spectrogram(&stereo, 2, n_fft, Some(hop), 2.0, Window::Hann, true).unwrap();
        assert_eq!(magnitude.channels, 2);
        assert_eq!(magnitude.freq_bins, n_fft / 2 + 1);
        assert_eq!(magnitude.time_frames, spec.time_frames);
        assert_eq!(
            magnitude.data.len(),
            2 * magnitude.freq_bins * magnitude.time_frames
        );
        for (index, value) in spec.data.iter().enumerate() {
            let energy = value.re * value.re + value.im * value.im;
            let expected_magnitude = energy.sqrt();
            assert!(
                (magnitude.data[index] - expected_magnitude).abs()
                    <= 1e-4 * expected_magnitude.max(1.0)
            );
            assert!((power.data[index] - energy).abs() <= 1e-4 * energy.max(1.0));
        }

        let half_power =
            spectrogram(&stereo, 2, n_fft, Some(hop), 0.5, Window::Hann, false).unwrap();
        let uncentered = stft(&stereo, 2, n_fft, Some(hop), Window::Hann, false).unwrap();
        assert_eq!(half_power.time_frames, uncentered.time_frames);
        assert_eq!(half_power.data.len(), uncentered.data.len());
        for (index, value) in uncentered.data.iter().enumerate() {
            let energy = value.re * value.re + value.im * value.im;
            let expected = energy.powf(0.25);
            let got = half_power.data[index];
            assert!((got - expected).abs() <= 1e-4 * expected.max(1.0));
        }

        let frame = magnitude.time_frames / 2;
        let peak_bin = |channel: usize| -> usize {
            let base = channel * magnitude.freq_bins * magnitude.time_frames;
            (0..magnitude.freq_bins)
                .max_by(|&a, &b| {
                    let va = magnitude.data[base + a * magnitude.time_frames + frame];
                    let vb = magnitude.data[base + b * magnitude.time_frames + frame];
                    va.partial_cmp(&vb).unwrap()
                })
                .unwrap()
        };
        assert_eq!(
            peak_bin(0),
            (440.0 * n_fft as f64 / f64::from(sample_rate)).round() as usize
        );
        assert_eq!(
            peak_bin(1),
            (880.0 * n_fft as f64 / f64::from(sample_rate)).round() as usize
        );
    }

    #[test]
    fn spectrogram_rejects_invalid_parameters() {
        let audio = [0.0_f32; 16];
        for power in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(
                spectrogram(&audio, 1, 8, Some(2), power, Window::Hann, true)
                    .unwrap_err()
                    .contains("power")
            );
        }
        assert!(spectrogram(&audio, 1, 1, Some(2), 2.0, Window::Hann, true)
            .unwrap_err()
            .contains("n_fft"));
        assert!(spectrogram(&audio, 1, 8, Some(0), 2.0, Window::Hann, true)
            .unwrap_err()
            .contains("hop_length"));
        assert!(
            spectrogram(&[f32::NAN; 8], 1, 8, Some(2), 2.0, Window::Hann, true)
                .unwrap_err()
                .contains("non-finite")
        );
        let empty = spectrogram(&[], 1, 8, Some(2), 2.0, Window::Hann, true).unwrap();
        assert_eq!(empty.time_frames, 1);
        assert!(empty
            .data
            .iter()
            .all(|&value| value.is_finite() && value == 0.0));
    }

    #[test]
    fn slaney_mel_scale_and_filterbank_are_consistent() {
        for &hz in &[
            0.0, 31.25, 200.0, 440.0, 999.0, 1000.0, 1234.5, 4000.0, 16000.0, 22050.0,
        ] {
            let mel = hz_to_mel(hz);
            let roundtrip = mel_to_hz(mel);
            assert!(
                (roundtrip - hz).abs() < 1e-9,
                "hz {hz} -> mel {mel} -> {roundtrip}"
            );
        }
        assert!((hz_to_mel(1000.0) - 15.0).abs() < 1e-12);
        assert!((hz_to_mel(200.0 / 3.0) - 1.0).abs() < 1e-12);
        assert!((mel_to_hz(15.0) - 1000.0).abs() < 1e-9);

        let sample_rate = 44100;
        let n_fft = 2048;
        let hop = 512;
        let n_mels = 128;
        let bands = mel_filterbank(sample_rate, n_fft, n_mels, 0.0, 22050.0);
        assert_eq!(bands.len(), n_mels);
        for band in &bands {
            assert!(!band.weights.is_empty());
            assert!(band
                .weights
                .iter()
                .all(|&weight| weight.is_finite() && weight > 0.0));
            assert!(band.start + band.weights.len() <= n_fft / 2 + 1);
        }

        let audio = sine(440.0, sample_rate, 8192, 0.5);
        let spec = spectrogram(&audio, 1, n_fft, Some(hop), 2.0, Window::Hann, true).unwrap();
        let mel = mel_spectrogram(
            &audio,
            1,
            sample_rate,
            n_fft,
            Some(hop),
            n_mels,
            0.0,
            None,
            2.0,
            Window::Hann,
            true,
            false,
        )
        .unwrap();
        assert_eq!(mel.channels, 1);
        assert_eq!(mel.freq_bins, n_mels);
        assert_eq!(mel.time_frames, spec.time_frames);

        let min_mel = hz_to_mel(0.0);
        let max_mel = hz_to_mel(22050.0);
        let expected_band = (0..n_mels)
            .min_by(|&a, &b| {
                let center_a =
                    mel_to_hz(min_mel + (max_mel - min_mel) * (a + 1) as f64 / (n_mels + 1) as f64);
                let center_b =
                    mel_to_hz(min_mel + (max_mel - min_mel) * (b + 1) as f64 / (n_mels + 1) as f64);
                (center_a - 440.0)
                    .abs()
                    .partial_cmp(&(center_b - 440.0).abs())
                    .unwrap()
            })
            .unwrap();
        let frame = mel.time_frames / 2;
        let peak_band = (0..n_mels)
            .max_by(|&a, &b| {
                let va = mel.data[a * mel.time_frames + frame];
                let vb = mel.data[b * mel.time_frames + frame];
                va.partial_cmp(&vb).unwrap()
            })
            .unwrap();
        assert_eq!(peak_band, expected_band);

        for &band_index in &[0usize, 1, expected_band, 64, n_mels - 1] {
            let band = &bands[band_index];
            for &time in &[0usize, frame, mel.time_frames - 1] {
                let mut expected = 0.0_f32;
                for (offset, &weight) in band.weights.iter().enumerate() {
                    let bin = band.start + offset;
                    expected += weight * spec.data[bin * spec.time_frames + time];
                }
                let got = mel.data[band_index * mel.time_frames + time];
                assert!(
                    (got - expected).abs() <= 1e-4 * expected.max(1.0),
                    "band {band_index} frame {time}: {got} vs {expected}"
                );
            }
        }
    }

    #[test]
    fn mel_db_matches_power_to_db_and_caps_range() {
        let sample_rate = 16000;
        let frames = 8192;
        let n_fft = 512;
        let hop = 128;
        let mut audio = vec![0.0_f32; frames];
        let tone = sine(440.0, sample_rate, frames / 2, 0.5);
        audio[..frames / 2].copy_from_slice(&tone);
        let linear = mel_spectrogram(
            &audio,
            1,
            sample_rate,
            n_fft,
            Some(hop),
            32,
            0.0,
            None,
            2.0,
            Window::Hann,
            true,
            false,
        )
        .unwrap();
        let db = mel_spectrogram(
            &audio,
            1,
            sample_rate,
            n_fft,
            Some(hop),
            32,
            0.0,
            None,
            2.0,
            Window::Hann,
            true,
            true,
        )
        .unwrap();
        assert_eq!(linear.channels, db.channels);
        assert_eq!(linear.freq_bins, db.freq_bins);
        assert_eq!(linear.time_frames, db.time_frames);
        let max_db = linear
            .data
            .iter()
            .map(|&value| 10.0 * f64::from(value.max(1e-10)).log10())
            .fold(f64::NEG_INFINITY, f64::max);
        let floor = max_db - 80.0;
        for (&linear_value, &db_value) in linear.data.iter().zip(db.data.iter()) {
            let expected = (10.0 * f64::from(linear_value.max(1e-10)).log10()).max(floor) as f32;
            assert!(db_value.is_finite());
            assert!(
                (db_value - expected).abs() < 1e-3,
                "{db_value} vs {expected}"
            );
        }
        let max_value = db.data.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let min_value = db.data.iter().copied().fold(f32::INFINITY, f32::min);
        assert!(max_value - min_value <= 80.0 + 1e-3);
        assert!(
            (min_value - (max_value - 80.0)).abs() < 1e-3,
            "range did not reach the floor: {min_value} .. {max_value}"
        );

        let silence = vec![0.0_f32; 2048];
        let silent = mel_spectrogram(
            &silence,
            1,
            sample_rate,
            n_fft,
            Some(hop),
            16,
            0.0,
            None,
            2.0,
            Window::Hann,
            true,
            true,
        )
        .unwrap();
        assert!(silent.data.iter().all(|value| value.is_finite()));
        let first = silent.data[0];
        assert!(silent
            .data
            .iter()
            .all(|&value| (value - first).abs() < 1e-5));
        assert!((first - (-100.0)).abs() < 1e-4);

        let empty = mel_spectrogram(
            &[],
            1,
            sample_rate,
            n_fft,
            Some(hop),
            8,
            0.0,
            None,
            2.0,
            Window::Hann,
            true,
            true,
        )
        .unwrap();
        assert_eq!(empty.time_frames, 1);
        assert!(empty.data.iter().all(|value| value.is_finite()));
    }

    #[test]
    fn mfcc_matches_orthonormal_dct_and_captures_dc_in_c0() {
        let sample_rate = 8000;
        let frames = 2048;
        let n_fft = 256;
        let hop = 64;
        let n_mels = 20;
        let n_mfcc = 8;
        let left: Vec<f32> = sine(300.0, sample_rate, frames, 0.25)
            .into_iter()
            .map(|value| value + 0.2)
            .collect();
        let right = sine(600.0, sample_rate, frames, 0.2);
        let mut stereo = Vec::with_capacity(frames * 2);
        for (l, r) in left.iter().zip(right.iter()) {
            stereo.push(*l);
            stereo.push(*r);
        }
        let mel = mel_spectrogram(
            &stereo,
            2,
            sample_rate,
            n_fft,
            Some(hop),
            n_mels,
            0.0,
            None,
            2.0,
            Window::Hann,
            true,
            true,
        )
        .unwrap();
        let coeffs = mfcc(
            &stereo,
            2,
            sample_rate,
            n_mfcc,
            n_fft,
            Some(hop),
            n_mels,
            0.0,
            None,
            Window::Hann,
            true,
        )
        .unwrap();
        assert_eq!(coeffs.channels, 2);
        assert_eq!(coeffs.freq_bins, n_mfcc);
        assert_eq!(coeffs.time_frames, mel.time_frames);
        assert_eq!(coeffs.data.len(), 2 * n_mfcc * coeffs.time_frames);
        assert!(coeffs.data.iter().all(|value| value.is_finite()));

        let m = n_mels as f64;
        for channel in 0..2 {
            for time in 0..coeffs.time_frames {
                for k in 0..n_mfcc {
                    let scale = if k == 0 {
                        (1.0 / m).sqrt()
                    } else {
                        (2.0 / m).sqrt()
                    };
                    let mut sum = 0.0_f64;
                    for mel_index in 0..n_mels {
                        let angle = PI * k as f64 * (mel_index as f64 + 0.5) / m;
                        let value =
                            mel.data[(channel * n_mels + mel_index) * coeffs.time_frames + time];
                        sum += f64::from(value) * angle.cos();
                    }
                    let expected = (scale * sum) as f32;
                    let got = coeffs.data[(channel * n_mfcc + k) * coeffs.time_frames + time];
                    assert!(
                        (got - expected).abs() <= 1e-3 * expected.abs().max(1.0),
                        "channel {channel} time {time} k {k}: {got} vs {expected}"
                    );
                }
            }
        }

        let mid = coeffs.time_frames / 2;
        let dc_coefficients: Vec<f32> = (0..n_mfcc)
            .map(|k| coeffs.data[k * coeffs.time_frames + mid])
            .collect();
        let peak_k = (0..n_mfcc)
            .max_by(|&a, &b| {
                dc_coefficients[a]
                    .abs()
                    .partial_cmp(&dc_coefficients[b].abs())
                    .unwrap()
            })
            .unwrap();
        assert_eq!(
            peak_k, 0,
            "c[0] should capture DC energy: {dc_coefficients:?}"
        );
    }

    #[test]
    fn mel_and_mfcc_reject_invalid_parameters() {
        let audio = [0.0_f32; 64];
        assert!(mel_spectrogram(
            &audio,
            1,
            0,
            16,
            Some(4),
            8,
            0.0,
            None,
            2.0,
            Window::Hann,
            true,
            false
        )
        .unwrap_err()
        .contains("sample_rate"));
        assert!(mel_spectrogram(
            &audio,
            1,
            8000,
            16,
            Some(4),
            0,
            0.0,
            None,
            2.0,
            Window::Hann,
            true,
            false
        )
        .unwrap_err()
        .contains("n_mels"));
        assert!(mel_spectrogram(
            &audio,
            1,
            8000,
            16,
            Some(4),
            8,
            -1.0,
            None,
            2.0,
            Window::Hann,
            true,
            false
        )
        .unwrap_err()
        .contains("fmin"));
        assert!(mel_spectrogram(
            &audio,
            1,
            8000,
            16,
            Some(4),
            8,
            3000.0,
            Some(3000.0),
            2.0,
            Window::Hann,
            true,
            false
        )
        .unwrap_err()
        .contains("fmin"));
        assert!(mel_spectrogram(
            &audio,
            1,
            8000,
            16,
            Some(4),
            8,
            0.0,
            Some(5000.0),
            2.0,
            Window::Hann,
            true,
            false
        )
        .unwrap_err()
        .contains("Nyquist"));
        assert!(mel_spectrogram(
            &audio,
            1,
            8000,
            16,
            Some(4),
            8,
            0.0,
            Some(0.0),
            2.0,
            Window::Hann,
            true,
            false
        )
        .unwrap_err()
        .contains("fmin"));
        assert!(mel_spectrogram(
            &audio,
            1,
            8000,
            16,
            Some(4),
            8,
            0.0,
            None,
            0.0,
            Window::Hann,
            true,
            false
        )
        .unwrap_err()
        .contains("power"));
        assert!(mel_spectrogram(
            &audio,
            1,
            8000,
            1,
            Some(4),
            8,
            0.0,
            None,
            2.0,
            Window::Hann,
            true,
            false
        )
        .unwrap_err()
        .contains("n_fft"));
        assert!(mel_spectrogram(
            &[f32::NAN; 64],
            1,
            8000,
            16,
            Some(4),
            8,
            0.0,
            None,
            2.0,
            Window::Hann,
            true,
            false
        )
        .unwrap_err()
        .contains("non-finite"));

        assert!(mfcc(
            &audio,
            1,
            8000,
            0,
            16,
            Some(4),
            8,
            0.0,
            None,
            Window::Hann,
            true
        )
        .unwrap_err()
        .contains("n_mfcc"));
        assert!(mfcc(
            &audio,
            1,
            8000,
            9,
            16,
            Some(4),
            8,
            0.0,
            None,
            Window::Hann,
            true
        )
        .unwrap_err()
        .contains("n_mfcc"));
        assert!(mfcc(
            &audio,
            1,
            0,
            4,
            16,
            Some(4),
            8,
            0.0,
            None,
            Window::Hann,
            true
        )
        .unwrap_err()
        .contains("sample_rate"));
    }
}
