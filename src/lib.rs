//! Fast cross-platform audio playback for Python.
//!
//! Decoding is done with symphonia, output with cpal. Every decoded format is
//! converted to interleaved f32 in one place, then handed to the device with
//! whatever sample format that device actually wants.

mod audio;
mod cli;
mod decoder;
mod dsp;
mod edit;
mod mcp;
mod player;
mod recorder;
mod spectral;
mod writer;

use player::Player;
use pyo3::create_exception;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};
use std::path::{Path, PathBuf};

create_exception!(sound_rs, SoundRsError, pyo3::exceptions::PyRuntimeError);

/// Every failure from this crate is a `SoundRsError` (a `RuntimeError` subclass)
/// carrying a stable `.code` attribute. Codes are part of the public contract:
/// `io`, `format`, `device`, `stalled`, `unsupported`, `usage`.
pub(crate) fn error_with(code: &str, message: String) -> PyErr {
    use pyo3::types::PyAnyMethods;

    let err = SoundRsError::new_err(message);
    Python::attach(|py| {
        let _ = err.value(py).setattr("code", code);
    });
    err
}

/// Audio failures are either a file we could not open (`io`), a container we
/// could not understand (`format`), or a conversion the build cannot perform
/// (`unsupported`).
pub(crate) fn error(message: String) -> PyErr {
    let code = if message.starts_with("Cannot open") {
        "io"
    } else if message.starts_with("Cannot create resampler")
        || message.starts_with("Cannot resample")
        || message.starts_with("Cannot allocate")
    {
        "unsupported"
    } else {
        "format"
    };
    error_with(code, message)
}

/// Converts a Python path (`str` or `os.PathLike`) into the UTF-8 string the
/// decoder and writer use internally. Non-UTF-8 paths are refused rather than
/// silently lossy-converted.
pub(crate) fn path_string(path: PathBuf) -> PyResult<String> {
    path.into_os_string()
        .into_string()
        .map_err(|_| error_with("usage", "Path must be valid UTF-8".to_string()))
}

/// Validates the destination before any capture or encoding work starts.
pub(crate) fn wav_subtype(path: &str, subtype: &str) -> PyResult<writer::Subtype> {
    let extension = Path::new(path)
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if extension != "wav" {
        return Err(error_with(
            "usage",
            format!("Only .wav can be written so far (got '.{extension}')"),
        ));
    }
    writer::Subtype::parse(Some(subtype)).map_err(|message| error_with("usage", message))
}

#[cfg(feature = "numpy")]
fn array_channels(channels: usize) -> PyResult<u16> {
    u16::try_from(channels)
        .ok()
        .filter(|&channels| channels != 0)
        .ok_or_else(|| error_with("usage", "Array must have 1..65535 channels".to_string()))
}

/// Converted Python audio array: interleaved float32 samples plus the shape
/// information editing needs to return the same dimensionality.
pub(crate) struct FramesInput {
    pub samples: Vec<f32>,
    pub channels: u16,
    pub one_dimensional: bool,
}

fn numpy_frames_info(array: &Bound<'_, PyAny>) -> PyResult<FramesInput> {
    #[cfg(feature = "numpy")]
    {
        use numpy::{PyArray1, PyArray2, PyArrayMethods};

        if let Ok(array) = array.extract::<Bound<'_, PyArray1<f32>>>() {
            let borrowed = array
                .try_readonly()
                .map_err(|e| error_with("usage", e.to_string()))?;
            let view = borrowed.as_array();
            // Contiguous views copy in one memcpy; strided views fall back to
            // iteration so any stride layout is still accepted.
            let samples = match view.as_slice() {
                Some(slice) => slice.to_vec(),
                None => {
                    let mut samples = Vec::new();
                    samples.try_reserve_exact(view.len()).map_err(|_| {
                        error_with("unsupported", "Cannot allocate audio buffer".to_string())
                    })?;
                    samples.extend(view.iter().copied());
                    samples
                }
            };
            return Ok(FramesInput {
                samples,
                channels: 1,
                one_dimensional: true,
            });
        }

        if let Ok(array) = array.extract::<Bound<'_, PyArray2<f32>>>() {
            let borrowed = array
                .try_readonly()
                .map_err(|e| error_with("usage", e.to_string()))?;
            let view = borrowed.as_array();
            let (frames, channels) = view.dim();
            let channel_count = array_channels(channels)?;
            let interleaved = match view.as_slice() {
                Some(slice) => slice.to_vec(),
                None => {
                    let total = frames.checked_mul(channels).ok_or_else(|| {
                        error_with("unsupported", "Audio array is too large".to_string())
                    })?;
                    let mut samples = Vec::new();
                    samples.try_reserve_exact(total).map_err(|_| {
                        error_with("unsupported", "Cannot allocate audio buffer".to_string())
                    })?;
                    for frame in 0..frames {
                        for channel in 0..channels {
                            samples.push(view[[frame, channel]]);
                        }
                    }
                    samples
                }
            };
            return Ok(FramesInput {
                samples: interleaved,
                channels: channel_count,
                one_dimensional: false,
            });
        }

        Err(pyo3::exceptions::PyTypeError::new_err(
            "Expected a 1D or 2D float32 array with shape (frames,) or (frames, channels)",
        ))
    }

    #[cfg(not(feature = "numpy"))]
    {
        let _ = array;
        Err(error_with(
            "unsupported",
            "NumPy support not enabled. Build with the 'numpy' feature.".to_string(),
        ))
    }
}

/// Extracts interleaved f32 samples from a 1D mono or 2D `(frames, channels)`
/// array, the layout `load` returns.
pub(crate) fn numpy_frames(array: &Bound<'_, PyAny>) -> PyResult<(Vec<f32>, u16)> {
    let input = numpy_frames_info(array)?;
    Ok((input.samples, input.channels))
}

/// Writes an array to a file. Shared by `write()` and `Recorder.record_to()`.
pub(crate) fn write_array(
    path: &str,
    audio: &Bound<'_, PyAny>,
    sample_rate: u32,
    subtype: &str,
) -> PyResult<()> {
    let format = wav_subtype(path, subtype)?;
    let (samples, channels) = numpy_frames(audio)?;
    audio
        .py()
        .detach(|| writer::write(path, &samples, channels, sample_rate, format))
        .map_err(|err| error_with(err.code(), err.to_string()))
}

/// Write audio to a WAV file. `audio` is `(frames,)` or `(frames, channels)`,
/// the same layout `load` returns; `subtype` is `pcm16`, `pcm24` or `float32`.
#[pyfunction]
#[pyo3(signature = (file_path, audio, sample_rate, subtype="pcm16"))]
fn write(
    file_path: PathBuf,
    audio: Bound<'_, PyAny>,
    sample_rate: u32,
    subtype: &str,
) -> PyResult<()> {
    let file_path = path_string(file_path)?;
    write_array(&file_path, &audio, sample_rate, subtype)
}

/// Encode audio to the bytes of a WAV file. Same layout and subtypes as `write`,
/// but nothing touches the filesystem.
#[pyfunction]
#[pyo3(signature = (audio, sample_rate, subtype="pcm16"))]
fn write_bytes<'py>(
    py: Python<'py>,
    audio: Bound<'_, PyAny>,
    sample_rate: u32,
    subtype: &str,
) -> PyResult<Bound<'py, PyBytes>> {
    let format =
        writer::Subtype::parse(Some(subtype)).map_err(|message| error_with("usage", message))?;
    let (samples, channels) = numpy_frames(&audio)?;
    let bytes = py
        .detach(|| writer::wav_bytes(&samples, channels, sample_rate, format))
        .map_err(|message| {
            let code = if message.starts_with("Cannot allocate") {
                "unsupported"
            } else {
                "usage"
            };
            error_with(code, message)
        })?;
    Ok(PyBytes::new(py, &bytes))
}

fn write_error(err: writer::WriteError) -> PyErr {
    error_with(err.code(), err.to_string())
}

/// Incremental WAV writer over a file. Holds only a small encode buffer, so
/// memory does not grow with the number of frames written.
#[pyclass]
pub(crate) struct WavWriter {
    stream: Option<writer::WavStream<std::io::BufWriter<std::fs::File>>>,
    path: String,
    sample_rate: u32,
    channels: u16,
    subtype: writer::Subtype,
    frames: u64,
}

#[pymethods]
impl WavWriter {
    /// Opens `path` (must end in .wav) and writes a placeholder header.
    #[new]
    #[pyo3(signature = (path, sample_rate, channels, subtype="pcm16"))]
    fn new(path: PathBuf, sample_rate: u32, channels: u16, subtype: &str) -> PyResult<Self> {
        let path = path_string(path)?;
        let format = wav_subtype(&path, subtype)?;
        writer::validate_stream(channels, sample_rate, format)
            .map_err(|message| error_with("usage", message))?;
        let file = std::fs::File::create(&path)
            .map_err(|e| error_with("io", format!("Cannot create '{path}': {e}")))?;
        let inner = std::io::BufWriter::with_capacity(64 * 1024, file);
        let stream =
            writer::WavStream::new(inner, channels, sample_rate, format).map_err(write_error)?;
        Ok(Self {
            stream: Some(stream),
            path,
            sample_rate,
            channels,
            subtype: format,
            frames: 0,
        })
    }

    /// Appends a 1D mono (when `channels == 1`) or 2D `(frames, channels)`
    /// float32 array. Validates shape, samples and RIFF size before writing.
    fn write(&mut self, py: Python<'_>, audio: Bound<'_, PyAny>) -> PyResult<()> {
        let input = numpy_frames_info(&audio)?;
        if input.channels != self.channels {
            return Err(error_with(
                "usage",
                format!(
                    "WavWriter expects {} channels, got {}",
                    self.channels, input.channels
                ),
            ));
        }
        let stream = self
            .stream
            .as_mut()
            .ok_or_else(|| error_with("usage", "WavWriter is closed".to_string()))?;
        py.detach(|| stream.append(&input.samples))
            .map_err(write_error)?;
        self.frames = stream.frames();
        Ok(())
    }

    /// Flushes data and rewrites the final RIFF header sizes. Idempotent.
    fn close(&mut self, py: Python<'_>) -> PyResult<()> {
        if let Some(mut stream) = self.stream.take() {
            py.detach(move || stream.finalize()).map_err(write_error)?;
        }
        Ok(())
    }

    #[getter]
    fn path(&self) -> &str {
        &self.path
    }

    #[getter]
    fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    #[getter]
    fn channels(&self) -> u16 {
        self.channels
    }

    #[getter]
    fn subtype(&self) -> &'static str {
        self.subtype.name()
    }

    #[getter]
    fn frames(&self) -> u64 {
        self.frames
    }

    #[getter]
    fn closed(&self) -> bool {
        self.stream.is_none()
    }

    fn __enter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __exit__(
        &mut self,
        py: Python<'_>,
        _ty: Bound<'_, PyAny>,
        _value: Bound<'_, PyAny>,
        _traceback: Bound<'_, PyAny>,
    ) -> PyResult<()> {
        self.close(py)
    }
}

impl Drop for WavWriter {
    fn drop(&mut self) {
        // Best-effort finalization if the caller forgot close()/a with block.
        if let Some(mut stream) = self.stream.take() {
            let _ = stream.finalize();
        }
    }
}

fn edit_error(message: String) -> PyErr {
    let code = if message.starts_with("Cannot allocate") {
        "unsupported"
    } else {
        "usage"
    };
    error_with(code, message)
}

/// Keep the input's dimensionality when returning an edited array.
pub(crate) fn into_edit_array<'py>(
    py: Python<'py>,
    samples: Vec<f32>,
    channels: u16,
    one_dimensional: bool,
) -> PyResult<Bound<'py, PyAny>> {
    #[cfg(not(feature = "numpy"))]
    {
        let _ = (py, samples, channels, one_dimensional);
        Err(error_with(
            "unsupported",
            "NumPy support not enabled. Build with the 'numpy' feature.".to_string(),
        ))
    }

    #[cfg(feature = "numpy")]
    {
        use numpy::{PyArray1, PyArrayMethods};

        let frames = samples.len() / channels.max(1) as usize;
        let flat = PyArray1::from_vec(py, samples);
        if one_dimensional {
            return Ok(flat.into_any());
        }
        let shaped = flat
            .reshape((frames, channels as usize))
            .map_err(|e| error(e.to_string()))?;
        Ok(shaped.into_any())
    }
}

#[cfg(feature = "numpy")]
fn trim_contiguous<'py>(
    py: Python<'py>,
    audio: &Bound<'_, PyAny>,
    start: i64,
    end: Option<i64>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    use numpy::{PyArray1, PyArray2, PyArrayMethods};

    if let Ok(array) = audio.extract::<Bound<'_, PyArray1<f32>>>() {
        let borrowed = array
            .try_readonly()
            .map_err(|e| error_with("usage", e.to_string()))?;
        let view = borrowed.as_array();
        if let Some(slice) = view.as_slice() {
            let out = edit::trim_slice(slice, 1, start, end).map_err(edit_error)?;
            return Ok(Some(into_edit_array(py, out, 1, true)?));
        }
        return Ok(None);
    }
    if let Ok(array) = audio.extract::<Bound<'_, PyArray2<f32>>>() {
        let borrowed = array
            .try_readonly()
            .map_err(|e| error_with("usage", e.to_string()))?;
        let view = borrowed.as_array();
        let (_, channels) = view.dim();
        let channel_count = array_channels(channels)?;
        if let Some(slice) = view.as_slice() {
            let out =
                edit::trim_slice(slice, channel_count as usize, start, end).map_err(edit_error)?;
            return Ok(Some(into_edit_array(py, out, channel_count, false)?));
        }
        return Ok(None);
    }
    Ok(None)
}

/// Keep the half-open frame range `[start, end)` of a float32 array.
///
/// `start` and `end` are frame indices; `end` defaults to the frame count.
/// Returns a new array with the same shape layout as the input.
#[pyfunction]
#[pyo3(signature = (audio, start=0, end=None))]
fn trim<'py>(
    py: Python<'py>,
    audio: Bound<'_, PyAny>,
    start: i64,
    end: Option<i64>,
) -> PyResult<Bound<'py, PyAny>> {
    #[cfg(feature = "numpy")]
    if let Some(out) = trim_contiguous(py, &audio, start, end)? {
        return Ok(out);
    }
    let FramesInput {
        mut samples,
        channels,
        one_dimensional,
    } = numpy_frames_info(&audio)?;
    py.detach(|| edit::trim_in_place(&mut samples, channels as usize, start, end))
        .map_err(edit_error)?;
    into_edit_array(py, samples, channels, one_dimensional)
}

#[cfg(feature = "numpy")]
enum JoinArray<'py> {
    One(numpy::PyReadonlyArray1<'py, f32>),
    Two(numpy::PyReadonlyArray2<'py, f32>),
}

#[cfg(feature = "numpy")]
struct JoinPart<'py> {
    array: JoinArray<'py>,
    channels: u16,
    len: usize,
    one_dimensional: bool,
}

#[cfg(feature = "numpy")]
fn append_join_view<D: numpy::ndarray::Dimension>(
    view: numpy::ndarray::ArrayView<'_, f32, D>,
    out: &mut Vec<f32>,
) -> Result<(), String> {
    if let Some(slice) = view.as_slice() {
        edit::check_finite(slice)?;
        out.extend_from_slice(slice);
    } else {
        for (index, &sample) in view.iter().enumerate() {
            if !sample.is_finite() {
                return Err(edit::non_finite_error(index, sample));
            }
            out.push(sample);
        }
    }
    Ok(())
}

/// Concatenate float32 arrays in order. All arrays must share a channel count;
/// the result is 1D only when every input is 1D.
#[pyfunction]
fn join<'py>(py: Python<'py>, arrays: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    #[cfg(feature = "numpy")]
    {
        use numpy::PyUntypedArray;
        if arrays.is_instance_of::<PyUntypedArray>() {
            return Err(edit_error(
                "join expects a sequence of arrays, not a single array".to_string(),
            ));
        }
    }
    let arrays: Vec<Bound<'py, PyAny>> = arrays.extract().map_err(|_| {
        pyo3::exceptions::PyTypeError::new_err("join expects a sequence of 1D or 2D float32 arrays")
    })?;
    if arrays.is_empty() {
        return Err(edit_error("join requires at least one array".to_string()));
    }

    #[cfg(not(feature = "numpy"))]
    {
        let _ = py;
        Err(error_with(
            "unsupported",
            "NumPy support not enabled. Build with the 'numpy' feature.".to_string(),
        ))
    }

    #[cfg(feature = "numpy")]
    {
        use numpy::{PyArray1, PyArray2, PyArrayMethods};

        let mut parts: Vec<JoinPart<'py>> = Vec::with_capacity(arrays.len());
        for array in &arrays {
            if let Ok(array) = array.extract::<Bound<'py, PyArray1<f32>>>() {
                let borrowed = array
                    .try_readonly()
                    .map_err(|e| error_with("usage", e.to_string()))?;
                let len = borrowed.as_array().len();
                parts.push(JoinPart {
                    array: JoinArray::One(borrowed),
                    channels: 1,
                    len,
                    one_dimensional: true,
                });
                continue;
            }
            if let Ok(array) = array.extract::<Bound<'py, PyArray2<f32>>>() {
                let borrowed = array
                    .try_readonly()
                    .map_err(|e| error_with("usage", e.to_string()))?;
                let (frames, channels) = borrowed.as_array().dim();
                let channel_count = array_channels(channels)?;
                let len = frames
                    .checked_mul(channels)
                    .ok_or_else(|| edit_error("Cannot allocate joined audio buffer".to_string()))?;
                parts.push(JoinPart {
                    array: JoinArray::Two(borrowed),
                    channels: channel_count,
                    len,
                    one_dimensional: false,
                });
                continue;
            }
            return Err(pyo3::exceptions::PyTypeError::new_err(
                "Expected a 1D or 2D float32 array with shape (frames,) or (frames, channels)",
            ));
        }

        let channels = parts[0].channels;
        let mut one_dimensional = true;
        for part in &parts {
            if part.channels != channels {
                return Err(edit_error(format!(
                    "All arrays must have the same channel count (expected {channels}, got {})",
                    part.channels
                )));
            }
            if !part.one_dimensional {
                one_dimensional = false;
            }
        }

        let mut total = 0usize;
        for part in &parts {
            total = total
                .checked_add(part.len)
                .ok_or_else(|| edit_error("Cannot allocate joined audio buffer".to_string()))?;
        }
        let mut out = Vec::new();
        out.try_reserve_exact(total)
            .map_err(|_| edit_error("Cannot allocate joined audio buffer".to_string()))?;
        for part in &parts {
            let result = match &part.array {
                JoinArray::One(guard) => append_join_view(guard.as_array(), &mut out),
                JoinArray::Two(guard) => append_join_view(guard.as_array(), &mut out),
            };
            result.map_err(edit_error)?;
        }
        into_edit_array(py, out, channels, one_dimensional)
    }
}

/// Apply a gain in decibels (`factor = 10^(db/20)`) to a float32 array.
#[pyfunction]
fn gain<'py>(py: Python<'py>, audio: Bound<'_, PyAny>, db: f64) -> PyResult<Bound<'py, PyAny>> {
    let FramesInput {
        mut samples,
        channels,
        one_dimensional,
    } = numpy_frames_info(&audio)?;
    py.detach(|| edit::gain_in_place(&mut samples, db))
        .map_err(edit_error)?;
    into_edit_array(py, samples, channels, one_dimensional)
}

/// Linearly fade the first `fade_in` and last `fade_out` frames (frame counts).
#[pyfunction]
#[pyo3(signature = (audio, fade_in=0, fade_out=0))]
fn fade<'py>(
    py: Python<'py>,
    audio: Bound<'_, PyAny>,
    fade_in: i64,
    fade_out: i64,
) -> PyResult<Bound<'py, PyAny>> {
    let FramesInput {
        mut samples,
        channels,
        one_dimensional,
    } = numpy_frames_info(&audio)?;
    py.detach(|| edit::fade_in_place(&mut samples, channels as usize, fade_in, fade_out))
        .map_err(edit_error)?;
    into_edit_array(py, samples, channels, one_dimensional)
}

/// Scale the audio so its absolute peak equals `target_peak` (linear amplitude).
#[pyfunction]
#[pyo3(signature = (audio, target_peak=1.0))]
fn normalize<'py>(
    py: Python<'py>,
    audio: Bound<'_, PyAny>,
    target_peak: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let FramesInput {
        mut samples,
        channels,
        one_dimensional,
    } = numpy_frames_info(&audio)?;
    py.detach(|| edit::normalize_in_place(&mut samples, target_peak))
        .map_err(edit_error)?;
    into_edit_array(py, samples, channels, one_dimensional)
}

#[cfg(feature = "numpy")]
fn numpy_scan(audio: &Bound<'_, PyAny>, rms: bool) -> PyResult<f64> {
    use numpy::{PyArray1, PyArray2, PyArrayMethods};

    if let Ok(array) = audio.extract::<Bound<'_, PyArray1<f32>>>() {
        let borrowed = array
            .try_readonly()
            .map_err(|e| error_with("usage", e.to_string()))?;
        let view = borrowed.as_array();
        return match (view.as_slice(), rms) {
            (Some(slice), false) => edit::peak(slice).map_err(edit_error),
            (Some(slice), true) => edit::rms(slice).map_err(edit_error),
            (None, false) => edit::peak_iter(view.iter().copied()).map_err(edit_error),
            (None, true) => edit::rms_iter(view.iter().copied()).map_err(edit_error),
        };
    }
    if let Ok(array) = audio.extract::<Bound<'_, PyArray2<f32>>>() {
        let borrowed = array
            .try_readonly()
            .map_err(|e| error_with("usage", e.to_string()))?;
        let view = borrowed.as_array();
        let (_, channels) = view.dim();
        array_channels(channels)?;
        return match (view.as_slice(), rms) {
            (Some(slice), false) => edit::peak(slice).map_err(edit_error),
            (Some(slice), true) => edit::rms(slice).map_err(edit_error),
            (None, false) => edit::peak_iter(view.iter().copied()).map_err(edit_error),
            (None, true) => edit::rms_iter(view.iter().copied()).map_err(edit_error),
        };
    }
    Err(pyo3::exceptions::PyTypeError::new_err(
        "Expected a 1D or 2D float32 array with shape (frames,) or (frames, channels)",
    ))
}

/// Maximum absolute sample across every frame and channel.
#[pyfunction]
fn peak(py: Python<'_>, audio: Bound<'_, PyAny>) -> PyResult<f64> {
    #[cfg(feature = "numpy")]
    {
        let _ = py;
        numpy_scan(&audio, false)
    }
    #[cfg(not(feature = "numpy"))]
    {
        let _ = (py, audio);
        Err(error_with(
            "unsupported",
            "NumPy support not enabled. Build with the 'numpy' feature.".to_string(),
        ))
    }
}

/// Root mean square over every frame and channel.
#[pyfunction]
fn rms(py: Python<'_>, audio: Bound<'_, PyAny>) -> PyResult<f64> {
    #[cfg(feature = "numpy")]
    {
        let _ = py;
        numpy_scan(&audio, true)
    }
    #[cfg(not(feature = "numpy"))]
    {
        let _ = (py, audio);
        Err(error_with(
            "unsupported",
            "NumPy support not enabled. Build with the 'numpy' feature.".to_string(),
        ))
    }
}

/// Extracts interleaved f32 samples from a 1D mono or 2D `(channels, frames)`
/// numpy array, and the channel count that goes with them.
pub(crate) fn numpy_samples(array: &Bound<'_, PyAny>) -> PyResult<(Vec<f32>, u16)> {
    #[cfg(feature = "numpy")]
    {
        use numpy::{PyArray1, PyArray2, PyArrayMethods};

        if let Ok(array) = array.extract::<Bound<'_, PyArray1<f32>>>() {
            // `as_slice` rejects non-contiguous views; iterating the ndarray
            // view handles strides and copies, which is what callers expect.
            let borrowed = array
                .try_readonly()
                .map_err(|e| error_with("usage", e.to_string()))?;
            let view = borrowed.as_array();
            let samples = match view.as_slice() {
                Some(slice) => slice.to_vec(),
                None => {
                    let mut samples = Vec::new();
                    samples.try_reserve_exact(view.len()).map_err(|_| {
                        error_with("unsupported", "Cannot allocate audio buffer".to_string())
                    })?;
                    samples.extend(view.iter().copied());
                    samples
                }
            };
            return Ok((samples, 1));
        }

        if let Ok(array) = array.extract::<Bound<'_, PyArray2<f32>>>() {
            let borrowed = array
                .try_readonly()
                .map_err(|e| error_with("usage", e.to_string()))?;
            let view = borrowed.as_array();
            let (channels, frames) = view.dim();
            let channel_count = array_channels(channels)?;
            let total = channels
                .checked_mul(frames)
                .ok_or_else(|| error_with("unsupported", "Audio array is too large".to_string()))?;
            let mut interleaved = Vec::new();
            interleaved.try_reserve_exact(total).map_err(|_| {
                error_with("unsupported", "Cannot allocate audio buffer".to_string())
            })?;
            for frame in 0..frames {
                for channel in 0..channels {
                    interleaved.push(view[[channel, frame]]);
                }
            }
            return Ok((interleaved, channel_count));
        }

        Err(pyo3::exceptions::PyTypeError::new_err(
            "Input must be a 1D or 2D numpy array of float32",
        ))
    }

    #[cfg(not(feature = "numpy"))]
    {
        let _ = array;
        Err(error_with(
            "unsupported",
            "NumPy support not enabled. Build with the 'numpy' feature.".to_string(),
        ))
    }
}

/// Play audio file (anything symphonia can probe: WAV, MP3, FLAC, OGG, M4A, AAC).
///
/// Blocks until playback finishes and releases the GIL while it does.
#[pyfunction]
#[pyo3(signature = (file_path, device=None))]
fn play_audio(py: Python<'_>, file_path: PathBuf, device: Option<String>) -> PyResult<()> {
    let file_path = path_string(file_path)?;
    let mut player = Player::new(device)?;
    player.play_file(py, file_path.into())?;
    player.wait(py)
}

/// Check if the file can be decoded, without decoding it.
#[pyfunction]
fn is_supported_format(py: Python<'_>, file_path: PathBuf) -> PyResult<bool> {
    let file_path = path_string(file_path)?;
    Ok(py.detach(|| audio::open(&file_path).is_ok()))
}

/// Get `(sample_rate, channels, duration_seconds)` from the container header.
///
/// Only decodes when the header does not carry a frame count (some VBR MP3s),
/// or one packet for AAC, whose container has no channel layout.
#[pyfunction]
fn get_audio_info(py: Python<'_>, file_path: PathBuf) -> PyResult<(u32, u16, f32)> {
    let file_path = path_string(file_path)?;
    py.detach(|| audio::info_or_decode(&file_path))
        .map_err(error)
}

/// Metadata as a dictionary: codec, bit depth, rate, channels, frames and
/// duration. Unknown fields are `None`.
#[pyfunction]
fn probe<'py>(py: Python<'py>, file_path: PathBuf) -> PyResult<Bound<'py, PyDict>> {
    let file_path = path_string(file_path)?;
    let details = py.detach(|| audio::details(&file_path)).map_err(error)?;
    let result = PyDict::new(py);
    result.set_item("file", &file_path)?;
    result.set_item("sample_rate", details.sample_rate)?;
    result.set_item("channels", details.channels)?;
    result.set_item("duration_seconds", details.duration_seconds)?;
    result.set_item("frames", details.frames)?;
    result.set_item("codec", details.codec)?;
    result.set_item("bit_depth", details.bit_depth)?;
    Ok(result)
}

fn load_options(
    sample_rate: Option<u32>,
    mono: bool,
    offset: f64,
    duration: Option<f64>,
) -> PyResult<audio::LoadOptions> {
    if sample_rate == Some(0) {
        return Err(error_with(
            "usage",
            "sample_rate must be positive".to_string(),
        ));
    }
    if !offset.is_finite() || offset < 0.0 || duration.is_some_and(|d| !d.is_finite() || d < 0.0) {
        return Err(error_with(
            "usage",
            "offset and duration must be finite and non-negative".to_string(),
        ));
    }
    Ok(audio::LoadOptions {
        sample_rate,
        mono,
        offset,
        duration,
    })
}

/// Decode a file to `(array, sample_rate)`, shape `(frames, channels)`, float32.
///
/// `sample_rate` resamples, `mono` folds every channel into one, `offset` and
/// `duration` are seconds and decode only that window.
#[pyfunction]
#[pyo3(signature = (file_path, sample_rate=None, mono=false, offset=0.0, duration=None))]
fn load<'py>(
    py: Python<'py>,
    file_path: PathBuf,
    sample_rate: Option<u32>,
    mono: bool,
    offset: f64,
    duration: Option<f64>,
) -> PyResult<(Bound<'py, PyAny>, u32)> {
    let options = load_options(sample_rate, mono, offset, duration)?;
    let file_path = path_string(file_path)?;
    let audio = py
        .detach(|| audio::decode_with_options(&file_path, options))
        .map_err(error)?;
    into_array(py, audio)
}

pub(crate) fn into_array(py: Python<'_>, audio: audio::Audio) -> PyResult<(Bound<'_, PyAny>, u32)> {
    #[cfg(not(feature = "numpy"))]
    {
        let _ = (py, audio);
        Err(error_with(
            "unsupported",
            "NumPy support not enabled. Build with the 'numpy' feature.".to_string(),
        ))
    }

    #[cfg(feature = "numpy")]
    {
        use numpy::{PyArray1, PyArrayMethods};

        let channels = audio.channels.max(1) as usize;
        let frames = audio.samples.len() / channels;
        let flat = PyArray1::from_vec(py, audio.samples);
        let shaped = flat
            .reshape((frames, channels))
            .map_err(|e| error(e.to_string()))?;
        Ok((shaped.into_any(), audio.sample_rate))
    }
}

/// Decode audio bytes already in memory. Returns the same shape and rate as
/// `load`, with optional resampling, mono folding and windowed decoding.
/// MP4 priming is read from the bytes; all MP3 paths use Symphonia.
#[pyfunction]
#[pyo3(signature = (data, sample_rate=None, mono=false, offset=0.0, duration=None))]
fn load_bytes<'py>(
    py: Python<'py>,
    data: &[u8],
    sample_rate: Option<u32>,
    mono: bool,
    offset: f64,
    duration: Option<f64>,
) -> PyResult<(Bound<'py, PyAny>, u32)> {
    let options = load_options(sample_rate, mono, offset, duration)?;
    let audio = py
        .detach(|| audio::decode_bytes_with_options(data, options))
        .map_err(error)?;
    into_array(py, audio)
}

/// One decoded file in a batch: `None` when `on_error="skip"` swallowed a failure.
type DecodedFile<'py> = Option<(Bound<'py, PyAny>, u32)>;

/// Decode many files in parallel. Returns `[(array, sample_rate), ...]` in the
/// same order as `paths`. `on_error="raise"` raises for the first failure in
/// input order; `on_error="skip"` returns `None` for files that fail to decode.
#[pyfunction]
#[pyo3(signature = (paths, threads=None, sample_rate=None, mono=false, on_error="raise"))]
fn load_many<'py>(
    py: Python<'py>,
    paths: &Bound<'py, PyAny>,
    threads: Option<usize>,
    sample_rate: Option<u32>,
    mono: bool,
    on_error: &str,
) -> PyResult<Vec<DecodedFile<'py>>> {
    use rayon::prelude::*;

    let paths: Vec<PathBuf> = paths.extract().map_err(|_| {
        pyo3::exceptions::PyTypeError::new_err(
            "load_many expects a sequence of file paths; wrap a single path in a list",
        )
    })?;
    let skip_errors = match on_error {
        "raise" => false,
        "skip" => true,
        other => {
            return Err(error_with(
                "usage",
                format!("Unknown on_error '{other}'. Use raise or skip"),
            ))
        }
    };
    if sample_rate == Some(0) {
        return Err(error_with(
            "usage",
            "sample_rate must be positive".to_string(),
        ));
    }
    let paths = paths
        .into_iter()
        .map(path_string)
        .collect::<PyResult<Vec<_>>>()?;

    let options = audio::LoadOptions {
        sample_rate,
        mono,
        offset: 0.0,
        duration: None,
    };
    let decoded: Vec<Result<audio::Audio, String>> = py.detach(|| {
        let decode = |path: &String| audio::decode_with_options(path, options);
        if paths.len() <= 1 {
            return paths.iter().map(decode).collect();
        }
        match threads {
            // Omitted or 0: reuse Rayon's global pool instead of creating
            // (and tearing down) a thread pool on every call.
            None | Some(0) => paths.par_iter().map(decode).collect(),
            Some(1) => paths.iter().map(decode).collect(),
            Some(count) => match rayon::ThreadPoolBuilder::new().num_threads(count).build() {
                Ok(pool) => pool.install(|| paths.par_iter().map(decode).collect()),
                Err(_) => paths.iter().map(decode).collect(),
            },
        }
    });

    decoded
        .into_iter()
        .map(|result| match result {
            Ok(audio) => Ok(Some(into_array(py, audio)?)),
            Err(_) if skip_errors => Ok(None),
            Err(message) => Err(error(message)),
        })
        .collect()
}

/// Play a NumPy array of f32: 1D mono `(samples,)` or 2D `(channels, samples)`
/// by default. Pass `layout="frames"` for `(frames, channels)`.
#[pyfunction]
#[pyo3(signature = (array, sample_rate, layout="channels"))]
fn play_array(
    py: Python<'_>,
    array: Bound<'_, PyAny>,
    sample_rate: u32,
    layout: &str,
) -> PyResult<()> {
    if sample_rate == 0 {
        return Err(error_with(
            "usage",
            "sample_rate must be positive".to_string(),
        ));
    }
    let (samples, channels) = match layout {
        "channels" => numpy_samples(&array)?,
        "frames" => numpy_frames(&array)?,
        other => {
            return Err(error_with(
                "usage",
                format!("Unknown layout '{other}'. Use channels or frames"),
            ))
        }
    };
    let mut player = Player::new(None)?;
    player.play_samples(samples, channels, sample_rate)?;
    player.wait(py)
}

/// Generate a sine tone and play it.
#[pyfunction]
fn play_sine_wave(py: Python<'_>, frequency: f32, duration: f32, sample_rate: u32) -> PyResult<()> {
    if sample_rate == 0
        || !frequency.is_finite()
        || frequency < 0.0
        || !duration.is_finite()
        || duration < 0.0
    {
        return Err(error_with(
            "usage",
            "frequency and duration must be finite and non-negative; sample_rate must be positive"
                .to_string(),
        ));
    }
    let count = duration as f64 * sample_rate as f64;
    if count >= (isize::MAX as usize / std::mem::size_of::<f32>()) as f64 {
        return Err(error_with(
            "usage",
            "Tone is too long to fit in memory".to_string(),
        ));
    }
    let frames = count as usize;
    let mut samples = Vec::new();
    samples
        .try_reserve_exact(frames)
        .map_err(|_| error_with("unsupported", "Cannot allocate tone buffer".to_string()))?;
    // Use f64 phase arithmetic so finite f32 inputs cannot overflow to NaN.
    let step = frequency as f64 * 2.0 * std::f64::consts::PI / sample_rate as f64;
    py.detach(|| samples.extend((0..frames).map(|i| ((i as f64 * step).sin() * 0.5) as f32)));

    let mut player = Player::new(None)?;
    player.play_samples(samples, 1, sample_rate)?;
    player.wait(py)
}

/// Output devices as `(index, name, is_default)`. Shared by the API and the CLI.
pub(crate) fn devices() -> Result<Vec<(usize, String, bool)>, String> {
    use cpal::traits::{DeviceTrait, HostTrait};

    let host = cpal::default_host();
    let default_name = host.default_output_device().and_then(|d| d.name().ok());
    let mut devices = Vec::new();
    let enumerated = host
        .output_devices()
        .map_err(|e| format!("Cannot enumerate output devices: {e}"))?
        .filter_map(|device| device.name().ok())
        .enumerate();
    for (index, name) in enumerated {
        let is_default = default_name.as_deref() == Some(name.as_str());
        devices.push((index, name, is_default));
    }
    Ok(devices)
}

/// List output devices as `(index, name, is_default)`.
#[pyfunction]
fn list_devices() -> PyResult<Vec<(usize, String, bool)>> {
    devices().map_err(|message| error_with("device", message))
}

/// List input devices as `(index, name, is_default)`.
#[pyfunction]
fn list_input_devices() -> PyResult<Vec<(usize, String, bool)>> {
    recorder::input_devices().map_err(|message| error_with("device", message))
}

// Keep the existing GIL requirement; dependency updates must not silently opt
// the NumPy and device APIs into unverified free-threaded operation.
/// Audio for Python without ffmpeg: play, stream, decode, record, edit and write audio.
///
/// Array APIs accept 1D mono `(frames,)` or 2D `(frames, channels)` float32 NumPy
/// arrays. Editing helpers (`trim`, `join`, `gain`, `fade`, `normalize`, `peak`,
/// `rms`) use frame counts, return new arrays and never mutate their inputs.
/// Library failures raise `SoundRsError` with a stable `.code`.
/// Documentation: https://neksand.github.io/sound_rs/
#[pymodule(gil_used = true)]
fn sound_rs(_py: Python<'_>, m: Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Player>()?;
    m.add_class::<WavWriter>()?;
    m.add_class::<decoder::Decoder>()?;
    m.add_class::<recorder::Recorder>()?;
    m.add("SoundRsError", _py.get_type::<SoundRsError>())?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add(
        "__all__",
        vec![
            "Player",
            "WavWriter",
            "SoundRsError",
            "get_audio_info",
            "probe",
            "is_supported_format",
            "list_devices",
            "load",
            "Recorder",
            "list_input_devices",
            "load_bytes",
            "load_many",
            "play_array",
            "play_audio",
            "write",
            "write_bytes",
            "trim",
            "join",
            "gain",
            "fade",
            "normalize",
            "peak",
            "rms",
            "play_sine_wave",
            "cli",
            "Decoder",
            "__version__",
        ],
    )?;
    m.add_function(wrap_pyfunction!(play_audio, &m)?)?;
    m.add_function(wrap_pyfunction!(is_supported_format, &m)?)?;
    m.add_function(wrap_pyfunction!(get_audio_info, &m)?)?;
    m.add_function(wrap_pyfunction!(probe, &m)?)?;
    m.add_function(wrap_pyfunction!(load, &m)?)?;
    m.add_function(wrap_pyfunction!(load_bytes, &m)?)?;
    m.add_function(wrap_pyfunction!(write, &m)?)?;
    m.add_function(wrap_pyfunction!(write_bytes, &m)?)?;
    m.add_function(wrap_pyfunction!(trim, &m)?)?;
    m.add_function(wrap_pyfunction!(join, &m)?)?;
    m.add_function(wrap_pyfunction!(gain, &m)?)?;
    m.add_function(wrap_pyfunction!(fade, &m)?)?;
    m.add_function(wrap_pyfunction!(normalize, &m)?)?;
    m.add_function(wrap_pyfunction!(peak, &m)?)?;
    m.add_function(wrap_pyfunction!(rms, &m)?)?;
    m.add_function(wrap_pyfunction!(load_many, &m)?)?;
    m.add_function(wrap_pyfunction!(play_array, &m)?)?;
    m.add_function(wrap_pyfunction!(play_sine_wave, &m)?)?;
    m.add_function(wrap_pyfunction!(list_devices, &m)?)?;
    m.add_function(wrap_pyfunction!(list_input_devices, &m)?)?;
    m.add_function(wrap_pyfunction!(cli::cli, &m)?)?;
    Ok(())
}
