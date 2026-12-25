//! Incremental decoding for files larger than memory.
//!
//! `Decoder` keeps one container reader and decoder alive, returns fixed-size
//! blocks, and optionally folds to mono or resamples with retained filter
//! state. It is deliberately separate from `Player`, which adds a device and a
//! real-time ring.

use pyo3::prelude::*;
use std::path::PathBuf;

use crate::audio::{self, convert_channels, Resampler};

struct DecoderCore {
    stream: audio::Stream,
    skip: u32,
    mono: bool,
    target_rate: u32,
    source_channels: u16,
    target_channels: u16,
    resampler: Option<Resampler>,
    pending: Vec<f32>,
    eof: bool,
    duration: Option<f64>,
    /// Output frames delivered to callers (plus any seek anchor), in target
    /// rate units. `position()` converts this to seconds.
    emitted_frames: u64,
}

impl DecoderCore {
    fn open(path: &str, sample_rate: Option<u32>, mono: bool) -> Result<Self, String> {
        let stream = audio::Stream::open(path)?;
        let source_channels = stream.channels;
        let target_channels = if mono { 1 } else { source_channels };
        let target_rate = sample_rate.unwrap_or(stream.sample_rate);
        let skip = stream.delay_frames();
        let duration = stream.duration_seconds();
        let mut core = Self {
            stream,
            skip,
            mono,
            target_rate,
            source_channels,
            target_channels,
            resampler: None,
            pending: Vec::new(),
            eof: false,
            duration,
            emitted_frames: 0,
        };
        if core.source_channels > 0 {
            core.ensure_resampler()?;
        } else {
            core.prime()?;
        }
        Ok(core)
    }

    fn ensure_resampler(&mut self) -> Result<(), String> {
        if self.resampler.is_some() || self.target_rate == self.stream.sample_rate {
            return Ok(());
        }
        let resampler = Resampler::new(
            self.stream.sample_rate,
            self.target_rate,
            self.target_channels as usize,
        );
        if !resampler.is_active() {
            return Err("Cannot create resampler for this decoder".to_string());
        }
        self.resampler = Some(resampler);
        Ok(())
    }

    fn channels(&self) -> u16 {
        self.target_channels
    }

    fn duration(&self) -> Option<f64> {
        self.duration
    }

    fn position(&self) -> f64 {
        if self.target_rate == 0 {
            return 0.0;
        }
        self.emitted_frames as f64 / self.target_rate as f64
    }

    fn seek(&mut self, seconds: f64) -> Result<(), String> {
        self.stream.seek(seconds)?;
        self.skip = 0;
        self.pending.clear();
        if let Some(resampler) = &mut self.resampler {
            resampler.reset();
        }
        self.eof = false;
        // Keep position aligned with the frame the container actually landed
        // on after clamping/rounding, expressed in target-rate frames.
        let source_rate = self.stream.sample_rate as u128;
        let target_rate = self.target_rate as u128;
        let source_frames = self.stream.emitted_frames() as u128;
        let target_frames = (source_frames * target_rate + source_rate / 2)
            .checked_div(source_rate)
            .unwrap_or(0);
        self.emitted_frames = target_frames.min(u64::MAX as u128) as u64;
        Ok(())
    }

    fn read(&mut self, frames: usize) -> Result<Vec<f32>, String> {
        if frames == 0 {
            return Ok(Vec::new());
        }
        if self.target_channels == 0 {
            self.prime()?;
        }
        let channels = self.target_channels as usize;
        if channels == 0 {
            return Ok(Vec::new());
        }
        let wanted = frames
            .checked_mul(channels)
            .ok_or("Requested block is too large")?;
        let mut out = std::mem::take(&mut self.pending);

        while out.len() < wanted && !self.eof {
            let Some(chunk) = self.stream.next_chunk(&mut self.skip)? else {
                self.eof = true;
                if let Some(resampler) = &mut self.resampler {
                    out.extend(resampler.flush());
                }
                break;
            };
            if self.source_channels == 0 {
                self.source_channels = self.stream.channels;
                self.target_channels = if self.mono { 1 } else { self.source_channels };
                self.ensure_resampler()?;
            }
            let source_channels = self.source_channels.max(1);
            let converted = if self.mono {
                convert_channels(&chunk, source_channels, 1)
            } else if source_channels != self.target_channels {
                convert_channels(&chunk, source_channels, self.target_channels)
            } else {
                chunk
            };
            if let Some(resampler) = &mut self.resampler {
                out.extend(resampler.process(&converted));
            } else {
                out.extend(converted);
            }
        }

        let take = wanted.min(out.len());
        let rest = out.split_off(take);
        self.pending = rest;
        self.emitted_frames = self
            .emitted_frames
            .saturating_add((take / channels.max(1)) as u64);
        Ok(out)
    }

    /// AAC-in-MP4 has no channel layout in the container. Decode one packet so
    /// the public channel count and resampler are correct before the first
    /// block is requested.
    fn prime(&mut self) -> Result<(), String> {
        if self.source_channels != 0 || self.eof {
            return Ok(());
        }
        let Some(chunk) = self.stream.next_chunk(&mut self.skip)? else {
            self.eof = true;
            return Ok(());
        };
        self.source_channels = self.stream.channels;
        self.target_channels = if self.mono { 1 } else { self.source_channels };
        self.ensure_resampler()?;
        let source_channels = self.source_channels.max(1);
        let converted = if self.mono {
            convert_channels(&chunk, source_channels, 1)
        } else {
            chunk
        };
        if let Some(resampler) = &mut self.resampler {
            self.pending.extend(resampler.process(&converted));
        } else {
            self.pending.extend(converted);
        }
        Ok(())
    }
}

/// Incremental decoder. Yields `(frames, channels)` float32 blocks.
#[pyclass(unsendable)]
pub struct Decoder {
    core: Option<DecoderCore>,
    block_frames: usize,
}

#[pymethods]
impl Decoder {
    #[new]
    #[pyo3(signature = (file_path, block_frames=48_000, sample_rate=None, mono=false))]
    fn new(
        py: Python<'_>,
        file_path: PathBuf,
        block_frames: usize,
        sample_rate: Option<u32>,
        mono: bool,
    ) -> PyResult<Self> {
        if block_frames == 0 {
            return Err(crate::error_with(
                "usage",
                "block_frames must be positive".to_string(),
            ));
        }
        if sample_rate == Some(0) {
            return Err(crate::error_with(
                "usage",
                "sample_rate must be positive".to_string(),
            ));
        }
        let path = crate::path_string(file_path)?;
        let core = py
            .detach(|| DecoderCore::open(&path, sample_rate, mono))
            .map_err(crate::error)?;
        Ok(Self {
            core: Some(core),
            block_frames,
        })
    }

    #[getter]
    fn sample_rate(&self) -> u32 {
        self.core.as_ref().map(|core| core.target_rate).unwrap_or(0)
    }

    #[getter]
    fn channels(&self) -> u16 {
        self.core.as_ref().map(DecoderCore::channels).unwrap_or(0)
    }

    #[getter]
    fn duration(&self) -> Option<f64> {
        self.core.as_ref().and_then(DecoderCore::duration)
    }

    #[getter]
    fn position(&self) -> f64 {
        self.core.as_ref().map(DecoderCore::position).unwrap_or(0.0)
    }

    #[getter]
    fn block_frames(&self) -> usize {
        self.block_frames
    }

    /// Read up to `frames` frames. Returns `(0, channels)` at EOF.
    #[pyo3(signature = (frames=None))]
    fn read<'py>(&mut self, py: Python<'py>, frames: Option<usize>) -> PyResult<Bound<'py, PyAny>> {
        let wanted = frames.unwrap_or(self.block_frames);
        let core = self
            .core
            .as_mut()
            .ok_or_else(|| crate::error_with("usage", "Decoder is closed".to_string()))?;
        let samples = py.detach(|| core.read(wanted)).map_err(decoder_error)?;
        let channels = core.channels();
        decoded_array(py, samples, channels)
    }

    /// Seek to `seconds` from the start of the stream, clearing buffered audio.
    fn seek(&mut self, py: Python<'_>, seconds: f64) -> PyResult<()> {
        if !seconds.is_finite() || seconds < 0.0 {
            return Err(crate::error_with(
                "usage",
                "seconds must be finite and non-negative".to_string(),
            ));
        }
        let core = self
            .core
            .as_mut()
            .ok_or_else(|| crate::error_with("usage", "Decoder is closed".to_string()))?;
        py.detach(|| core.seek(seconds)).map_err(decoder_error)
    }

    fn close(&mut self) {
        self.core = None;
    }

    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__<'py>(&mut self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        let block_frames = self.block_frames;
        let core = self
            .core
            .as_mut()
            .ok_or_else(|| crate::error_with("usage", "Decoder is closed".to_string()))?;
        let samples = py
            .detach(|| core.read(block_frames))
            .map_err(decoder_error)?;
        if samples.is_empty() {
            return Ok(None);
        }
        let channels = core.channels();
        Ok(Some(decoded_array(py, samples, channels)?))
    }

    fn __enter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __exit__<'py>(
        &mut self,
        _py: Python<'py>,
        _ty: Bound<'py, PyAny>,
        _value: Bound<'py, PyAny>,
        _traceback: Bound<'py, PyAny>,
    ) {
        self.close();
    }
}

/// Request-size failures are caller input errors, not container format errors.
fn decoder_error(message: String) -> PyErr {
    if message.starts_with("Requested block is too large") {
        crate::error_with("usage", message)
    } else {
        crate::error(message)
    }
}

#[cfg(feature = "numpy")]
fn decoded_array<'py>(
    py: Python<'py>,
    samples: Vec<f32>,
    channels: u16,
) -> PyResult<Bound<'py, PyAny>> {
    use numpy::{PyArray1, PyArrayMethods};

    let channels = channels.max(1) as usize;
    let frames = samples.len() / channels;
    PyArray1::from_vec(py, samples)
        .reshape((frames, channels))
        .map(Bound::into_any)
        .map_err(|error| crate::error(error.to_string()))
}

#[cfg(not(feature = "numpy"))]
fn decoded_array<'py>(
    _py: Python<'py>,
    _samples: Vec<f32>,
    _channels: u16,
) -> PyResult<Bound<'py, PyAny>> {
    Err(crate::error_with(
        "unsupported",
        "NumPy support not enabled. Build with the 'numpy' feature.".to_string(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(name: &str) -> String {
        format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"))
    }

    #[test]
    fn seek_and_position_match_full_decode() {
        let path = fixture("tone.wav");
        let baseline = crate::audio::decode(&path).unwrap();
        let mut core = DecoderCore::open(&path, None, false).unwrap();
        let rate = core.target_rate;
        let channels = core.channels() as usize;
        assert_eq!(rate, baseline.sample_rate);
        assert_eq!(channels, baseline.channels as usize);
        assert_eq!(core.position(), 0.0);

        let head = core.read(1000).unwrap();
        assert_eq!(head.len(), 1000 * channels);
        assert_eq!(head, baseline.samples[..1000 * channels]);
        assert!((core.position() - 1000.0 / rate as f64).abs() < 1e-12);

        core.seek(0.1).unwrap();
        let start = (0.1 * rate as f64).round() as usize;
        assert!((core.position() - start as f64 / rate as f64).abs() < 1e-12);
        let mut rest = Vec::new();
        loop {
            let block = core.read(700).unwrap();
            if block.is_empty() {
                break;
            }
            rest.extend(block);
        }
        assert_eq!(rest, baseline.samples[start * channels..]);
        let frames_read = rest.len() / channels;
        assert!((core.position() - (start + frames_read) as f64 / rate as f64).abs() < 1e-12);

        // Seeking back to zero after EOF must clear the end state and reread.
        core.seek(0.0).unwrap();
        assert_eq!(core.position(), 0.0);
        let mut full = Vec::new();
        loop {
            let block = core.read(1000).unwrap();
            if block.is_empty() {
                break;
            }
            full.extend(block);
        }
        assert_eq!(full, baseline.samples);
    }

    #[test]
    fn seek_with_resampling_resets_state_and_tracks_position() {
        let path = fixture("tone.wav");
        let baseline = crate::audio::decode(&path).unwrap();
        let total_frames = baseline.samples.len() / baseline.channels as usize;
        let mut core = DecoderCore::open(&path, Some(16_000), true).unwrap();
        assert_eq!(core.channels(), 1);
        assert_eq!(core.target_rate, 16_000);

        let first = core.read(400).unwrap();
        assert_eq!(first.len(), 400);
        assert!((core.position() - 400.0 / 16_000.0).abs() < 1e-12);

        core.seek(0.1).unwrap();
        assert!((core.position() - 0.1).abs() < 1e-4);
        let mut tail = Vec::new();
        loop {
            let block = core.read(700).unwrap();
            if block.is_empty() {
                break;
            }
            tail.extend(block);
        }
        let start = (0.1 * baseline.sample_rate as f64).round() as usize;
        let expected_tail = ((total_frames - start) as u128 * 16_000)
            .div_ceil(baseline.sample_rate as u128) as usize;
        assert_eq!(tail.len(), expected_tail);
        assert!(
            (core.position() - (0.1 + tail.len() as f64 / 16_000.0)).abs() < 1e-3,
            "position after resampled seek: {}",
            core.position()
        );

        // Seeking backwards resets the resampler, pending buffer and EOF flag.
        core.seek(0.05).unwrap();
        assert!((core.position() - 0.05).abs() < 1e-4);
        let block = core.read(100).unwrap();
        assert_eq!(block.len(), 100);
        assert!(
            (core.position() - (0.05 + 100.0 / 16_000.0)).abs() < 1e-3,
            "position after seek + read: {}",
            core.position()
        );
    }

    #[test]
    fn duration_comes_from_the_stream_header() {
        let path = fixture("tone.wav");
        let core = DecoderCore::open(&path, None, false).unwrap();
        let expected = crate::audio::Stream::open(&path)
            .unwrap()
            .duration_seconds();
        assert_eq!(core.duration(), expected);
        assert!(core.duration().is_some_and(|duration| duration > 0.0));
    }

    #[test]
    fn seek_past_end_clamps_position() {
        let path = fixture("tone.wav");
        let mut core = DecoderCore::open(&path, None, false).unwrap();
        let duration = core.duration().unwrap();
        core.seek(duration + 10.0).unwrap();
        let position = core.position();
        assert!(position <= duration + 1e-9);
        let _ = core.read(100).unwrap();
        assert!(core.position() <= duration + 1e-9);
    }
}
