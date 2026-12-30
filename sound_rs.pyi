from os import PathLike
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import numpy.typing as npt

_Path = Union[str, PathLike[str]]

__version__: str

__all__ = [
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
    "mix",
    "overlay",
    "crossfade",
    "reverse",
    "to_mono",
    "to_stereo",
    "pan",
    "resample",
    "change_speed",
    "detect_silence",
    "trim_silence",
    "split_on_silence",
    "lufs",
    "normalize_lufs",
    "lowpass",
    "highpass",
    "bandpass",
    "notch",
    "eq_band",
    "low_shelf",
    "high_shelf",
    "dc_remove",
    "compress",
    "limit",
    "delay",
    "sine",
    "noise",
    "silence",
    "chirp",
    "stft",
    "istft",
    "spectrogram",
    "mel_spectrogram",
    "mfcc",
    "play_sine_wave",
    "cli",
    "__version__",
    "Decoder",
]

class SoundRsError(RuntimeError):
    code: str

def play_audio(file_path: _Path, device: Optional[str] = None) -> None:
    """Play a file, blocking until it ends. Releases the GIL while playing."""

def is_supported_format(file_path: _Path) -> bool:
    """True if the container can be probed. Does not decode the audio."""

def get_audio_info(file_path: _Path) -> Tuple[int, int, float]:
    """`(sample_rate, channels, duration_seconds)` from the container header."""

def probe(file_path: _Path) -> Dict[str, object]:
    """Metadata dictionary: `file`, `sample_rate`, `channels`,
    `duration_seconds`, `frames`, `codec`, `bit_depth`.

    Unknown fields are `None`. Unlike `get_audio_info`, this keeps codec and
    bit depth and never decodes a whole file just to report metadata.
    """

def load(
    file_path: _Path,
    sample_rate: Optional[int] = None,
    mono: bool = False,
    offset: float = 0.0,
    duration: Optional[float] = None,
) -> Tuple[npt.NDArray[np.float32], int]:
    """Decode to a float32 array of shape `(frames, channels)` and its rate.

    `sample_rate` resamples, `mono` folds to one channel, `offset` and
    `duration` (seconds) decode only that window. Times must be finite and
    non-negative; a requested sample rate must be positive. `duration=0` or an
    `offset` at/past the end returns an empty `(0, channels)` array; a valid
    zero-frame WAV also loads as empty.
    """

def write(
    file_path: _Path,
    audio: npt.NDArray[np.float32],
    sample_rate: int,
    subtype: str = "pcm16",
) -> None:
    """Write `(frames,)` or `(frames, channels)` float32 to a WAV, FLAC or AIFF file.

    Format is chosen by file extension (`.wav`, `.flac`, `.aiff`/`.aif`/`.aifc`).
    `subtype` is `pcm16`, `pcm24` or `float32` (FLAC supports `pcm16`/`pcm24`).
    Samples outside -1..1 are clipped. Non-finite samples and invalid dimensions
    raise SoundRsError(code="usage"). File failures use code="io". Encoding and
    disk I/O release the GIL.
    """

def load_bytes(
    data: bytes,
    sample_rate: Optional[int] = None,
    mono: bool = False,
    offset: float = 0.0,
    duration: Optional[float] = None,
) -> Tuple[npt.NDArray[np.float32], int]:
    """Decode audio that is already in memory.

    Supports the same `sample_rate`, `mono`, `offset` and `duration` options
    and validation as `load`.
    """

def write_bytes(
    audio: npt.NDArray[np.float32],
    sample_rate: int,
    subtype: str = "pcm16",
    format: str = "wav",
) -> bytes:
    """Encode `(frames,)` or `(frames, channels)` float32 as WAV, FLAC or AIFF bytes.

    `format` is `wav`, `flac` or `aiff`. Same layout, subtypes and validation
    as `write`, but nothing is saved.
    """

def trim(
    audio: npt.NDArray[np.float32],
    start: int = 0,
    end: Optional[int] = None,
) -> npt.NDArray[np.float32]:
    """Keep the half-open frame range `[start, end)`; `end` defaults to the frame count.

    Input is a 1D mono or 2D `(frames, channels)` float32 array; the result is a
    new array with the same dimensionality. `0 <= start <= end <= frames` and all
    input samples must be finite; otherwise SoundRsError(code="usage").
    """

def join(arrays: Sequence[npt.NDArray[np.float32]]) -> npt.NDArray[np.float32]:
    """Concatenate clips in order. All arrays must have the same channel count.

    Pass a sequence of arrays (list or tuple); a single ndarray raises
    SoundRsError(code="usage") instead of iterating its rows. The result is 1D
    only when every input is 1D; otherwise it is 2D `(frames, channels)`. An
    empty sequence raises SoundRsError(code="usage"). Inputs are never modified.
    """

def gain(audio: npt.NDArray[np.float32], db: float) -> npt.NDArray[np.float32]:
    """Apply a gain in decibels: multiply every sample by `10 ** (db / 20)`.

    `db` and all samples must be finite and the result must stay finite;
    otherwise SoundRsError(code="usage"). Returns a new array with the same shape.
    """

def fade(
    audio: npt.NDArray[np.float32],
    fade_in: int = 0,
    fade_out: int = 0,
) -> npt.NDArray[np.float32]:
    """Linear fade over the first `fade_in` and last `fade_out` frames.

    Both counts are frame counts, non-negative and must not exceed the audio
    length together. Curves reach exactly 0 and 1 (a 1-frame fade mutes that
    frame). Returns a new array with the same dimensionality.
    """

def normalize(
    audio: npt.NDArray[np.float32],
    target_peak: float = 1.0,
) -> npt.NDArray[np.float32]:
    """Scale the audio so its absolute peak equals `target_peak` within float32 rounding.

    `target_peak` is a linear amplitude that must be finite and positive in the
    float32 range. Silent or empty input is returned unchanged as a new array.
    Returns a new array with the same shape.
    """

def peak(audio: npt.NDArray[np.float32]) -> float:
    """Maximum absolute sample across every frame and channel; 0.0 for empty audio.

    Returned as a Python float preserving the exact float32 sample magnitude.
    """

def rms(audio: npt.NDArray[np.float32]) -> float:
    """Root mean square over every frame and channel, accumulated in f64.

    Returns the f64 result as a Python float (not rounded through float32);
    0.0 for empty audio.
    """

def mix(
    arrays: Sequence[npt.NDArray[np.float32]],
    gains_db: Optional[Sequence[float]] = None,
    normalize: bool = False,
) -> npt.NDArray[np.float32]:
    """Mix one or more clips with optional per-track dB gains and peak normalization."""

def overlay(
    base: npt.NDArray[np.float32],
    overlay: npt.NDArray[np.float32],
    offset: int = 0,
    gain_db: float = 0.0,
) -> npt.NDArray[np.float32]:
    """Mix `overlay` onto `base` starting at frame `offset` with optional gain in dB."""

def crossfade(
    a: npt.NDArray[np.float32],
    b: npt.NDArray[np.float32],
    frames: int,
    curve: str = "equal_power",
) -> npt.NDArray[np.float32]:
    """Join `a` and `b` with an overlap crossfade of `frames` frames (`equal_power` or `linear`)."""

def reverse(audio: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """Reverse frame order while preserving channel layout."""

def to_mono(audio: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """Average all channels into one; preserves 1D vs 2D dimensionality."""

def to_stereo(audio: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """Convert mono or stereo audio to a 2D `(frames, 2)` float32 array."""

def pan(audio: npt.NDArray[np.float32], position: float) -> npt.NDArray[np.float32]:
    """Constant-power stereo panning for `position` in `-1.0..1.0` (returns 2D stereo)."""

def resample(
    audio: npt.NDArray[np.float32],
    sample_rate: int,
    target_rate: int,
) -> npt.NDArray[np.float32]:
    """Resample an in-memory float32 array from `sample_rate` to `target_rate` via rubato FFT."""

def change_speed(audio: npt.NDArray[np.float32], speed: float) -> npt.NDArray[np.float32]:
    """Tape-style speed and pitch scaling (`0.0625 <= speed <= 16.0`)."""

def detect_silence(
    audio: npt.NDArray[np.float32],
    sample_rate: int,
    threshold_db: float = -40.0,
    min_silence: float = 0.3,
) -> List[Tuple[int, int]]:
    """Detect silent `(start_frame, end_frame)` intervals below `threshold_db`."""

def trim_silence(
    audio: npt.NDArray[np.float32],
    sample_rate: int,
    threshold_db: float = -40.0,
    pad_frames: int = 0,
) -> npt.NDArray[np.float32]:
    """Trim leading and trailing silence below `threshold_db`, keeping `pad_frames` margin."""

def split_on_silence(
    audio: npt.NDArray[np.float32],
    sample_rate: int,
    threshold_db: float = -40.0,
    min_silence: float = 0.3,
    keep_silence: float = 0.1,
) -> List[npt.NDArray[np.float32]]:
    """Split audio into non-silent segments separated by silent gaps."""

def lufs(audio: npt.NDArray[np.float32], sample_rate: int) -> float:
    """ITU-R BS.1770-4 K-weighted gated integrated loudness in LUFS (`-inf` for silence)."""

def normalize_lufs(
    audio: npt.NDArray[np.float32],
    sample_rate: int,
    target_lufs: float = -14.0,
) -> npt.NDArray[np.float32]:
    """Scale audio to `target_lufs` integrated loudness (leaves silence unchanged)."""

def lowpass(
    audio: npt.NDArray[np.float32],
    sample_rate: int,
    cutoff_hz: float,
    q: float = 0.7071067811865476,
) -> npt.NDArray[np.float32]:
    """RBJ biquad low-pass filter with f64 internal state."""

def highpass(
    audio: npt.NDArray[np.float32],
    sample_rate: int,
    cutoff_hz: float,
    q: float = 0.7071067811865476,
) -> npt.NDArray[np.float32]:
    """RBJ biquad high-pass filter with f64 internal state."""

def bandpass(
    audio: npt.NDArray[np.float32],
    sample_rate: int,
    center_hz: float,
    q: float = 0.7071067811865476,
) -> npt.NDArray[np.float32]:
    """RBJ biquad band-pass filter with f64 internal state."""

def notch(
    audio: npt.NDArray[np.float32],
    sample_rate: int,
    center_hz: float,
    q: float = 10.0,
) -> npt.NDArray[np.float32]:
    """RBJ biquad notch filter with f64 internal state."""

def eq_band(
    audio: npt.NDArray[np.float32],
    sample_rate: int,
    freq_hz: float,
    gain_db: float,
    q: float = 1.0,
) -> npt.NDArray[np.float32]:
    """RBJ peaking EQ filter with f64 internal state."""

def low_shelf(
    audio: npt.NDArray[np.float32],
    sample_rate: int,
    freq_hz: float,
    gain_db: float,
    q: float = 0.7071067811865476,
) -> npt.NDArray[np.float32]:
    """RBJ low-shelf EQ filter with f64 internal state."""

def high_shelf(
    audio: npt.NDArray[np.float32],
    sample_rate: int,
    freq_hz: float,
    gain_db: float,
    q: float = 0.7071067811865476,
) -> npt.NDArray[np.float32]:
    """RBJ high-shelf EQ filter with f64 internal state."""

def dc_remove(
    audio: npt.NDArray[np.float32],
    sample_rate: int,
) -> npt.NDArray[np.float32]:
    """Remove DC offset with a 20 Hz first-order high-pass filter."""

def compress(
    audio: npt.NDArray[np.float32],
    sample_rate: int,
    threshold_db: float = -20.0,
    ratio: float = 4.0,
    attack_ms: float = 10.0,
    release_ms: float = 100.0,
    makeup_db: float = 0.0,
) -> npt.NDArray[np.float32]:
    """Linked-channel dynamic range compressor with smooth attack/release envelope."""

def limit(
    audio: npt.NDArray[np.float32],
    sample_rate: int,
    ceiling_db: float = -1.0,
    release_ms: float = 50.0,
) -> npt.NDArray[np.float32]:
    """Lookahead peak limiter guaranteeing peak output at or below `ceiling_db`."""

def delay(
    audio: npt.NDArray[np.float32],
    sample_rate: int,
    delay_ms: float = 250.0,
    feedback: float = 0.35,
    mix: float = 0.3,
) -> npt.NDArray[np.float32]:
    """Per-channel feedback delay / echo effect."""

def sine(
    frequency: float,
    duration: float,
    sample_rate: int = 44100,
    amplitude: float = 0.5,
) -> npt.NDArray[np.float32]:
    """Generate a 1D float32 sine wave."""

def noise(
    duration: float,
    sample_rate: int = 44100,
    color: str = "white",
    amplitude: float = 0.1,
    seed: Optional[int] = None,
) -> npt.NDArray[np.float32]:
    """Generate 1D float32 `white` or `pink` noise (deterministic when `seed` is given)."""

def silence(
    duration: float,
    sample_rate: int = 44100,
    channels: int = 1,
) -> npt.NDArray[np.float32]:
    """Generate silence as 1D `(frames,)` when `channels == 1` or 2D `(frames, channels)`."""

def chirp(
    start_freq: float,
    end_freq: float,
    duration: float,
    sample_rate: int = 44100,
    amplitude: float = 0.5,
    logarithmic: bool = False,
) -> npt.NDArray[np.float32]:
    """Generate a linear or logarithmic 1D float32 frequency sweep."""

def stft(
    audio: npt.NDArray[np.float32],
    n_fft: int = 2048,
    hop_length: Optional[int] = None,
    window: str = "hann",
    center: bool = True,
) -> npt.NDArray[np.complex64]:
    """Short-Time Fourier Transform (`complex64`, shape `(freq_bins, frames)` or `(channels, freq_bins, frames)`)."""

def istft(
    spec: npt.NDArray[np.complex64],
    hop_length: Optional[int] = None,
    window: str = "hann",
    center: bool = True,
    length: Optional[int] = None,
    n_fft: Optional[int] = None,
) -> npt.NDArray[np.float32]:
    """Inverse STFT with COLA overlap-add normalization returning float32 audio.

    Pass `n_fft` to reconstruct odd FFT sizes; otherwise it is `2 * (freq_bins - 1)`.
    """

def spectrogram(
    audio: npt.NDArray[np.float32],
    n_fft: int = 2048,
    hop_length: Optional[int] = None,
    power: float = 2.0,
    window: str = "hann",
    center: bool = True,
) -> npt.NDArray[np.float32]:
    """Magnitude (`power=1.0`) or power (`power=2.0`) STFT spectrogram."""

def mel_spectrogram(
    audio: npt.NDArray[np.float32],
    sample_rate: int,
    n_fft: int = 2048,
    hop_length: Optional[int] = None,
    n_mels: int = 128,
    fmin: float = 0.0,
    fmax: Optional[float] = None,
    power: float = 2.0,
    window: str = "hann",
    center: bool = True,
    db: bool = False,
) -> npt.NDArray[np.float32]:
    """Slaney-normalized Mel spectrogram (`db=True` applies power-to-dB with 80 dB top_db)."""

def mfcc(
    audio: npt.NDArray[np.float32],
    sample_rate: int,
    n_mfcc: int = 20,
    n_fft: int = 2048,
    hop_length: Optional[int] = None,
    n_mels: int = 128,
    fmin: float = 0.0,
    fmax: Optional[float] = None,
    window: str = "hann",
    center: bool = True,
) -> npt.NDArray[np.float32]:
    """Mel-Frequency Cepstral Coefficients via orthonormal Type-II DCT on log-mel power."""

def load_many(
    paths: Sequence[_Path],
    threads: Optional[int] = None,
    sample_rate: Optional[int] = None,
    mono: bool = False,
    on_error: str = "raise",
) -> List[Optional[Tuple[npt.NDArray[np.float32], int]]]:
    """Decode several files in parallel, in the order given.

    Pass a sequence of paths; a bare path string raises TypeError. `threads=None`
    or 0 uses the shared automatic pool. `on_error="raise"` raises for the first
    file that fails; `"skip"` puts `None` in that slot instead.
    """

def play_array(
    array: npt.NDArray[np.float32],
    sample_rate: int,
    layout: str = "channels",
) -> None:
    """Play a 1D mono or 2D float32 array.

    `layout="channels"` expects `(channels, frames)`; `layout="frames"` expects
    `(frames, channels)`, the layout `load` returns.
    """

def play_sine_wave(frequency: float, duration: float, sample_rate: int) -> None: ...

def cli() -> int:
    """Entry point for the `soundrs` console command (reads sys.argv)."""

def list_input_devices() -> List[Tuple[int, str, bool]]:
    """Input devices as `(index, name, is_default)`."""

class Recorder:
    """Records from an input device."""

    def __init__(self, device: Optional[str] = None) -> None: ...
    def __enter__(self) -> Recorder: ...
    def __exit__(self, exc_type, exc_value, traceback) -> None: ...
    @property
    def device(self) -> str: ...
    @property
    def sample_rate(self) -> int: ...
    @property
    def channels(self) -> int: ...
    def start(self) -> None: ...
    def stop(self) -> Tuple[npt.NDArray[np.float32], int]: ...
    def record(self, seconds: float) -> Tuple[npt.NDArray[np.float32], int]:
        """Record for 0 to 3600 seconds; longer takes use start() and stop()."""
    def record_to(
        self, path: _Path, seconds: float, subtype: str = "pcm16", streaming: bool = False
    ) -> None:
        """Record to memory, then write a WAV; validates `path` and `subtype` first.

        `seconds` is limited to 0..3600; longer takes use start() and stop().
        With `streaming=True`, chunks are encoded to a temporary file during
        capture (bounded memory), finalized and renamed into place only after a
        successful take; faults remove the temp and leave an existing
        destination untouched. The streamed take is bounded by classic RIFF WAV
        size instead of the 230 M sample in-memory limit.
        """

def list_devices() -> List[Tuple[int, str, bool]]:
    """Output devices as `(index, name, is_default)`."""

class Decoder:
    """Incremental decoder for files larger than memory.

    Yields `(frames, channels)` float32 blocks. `sample_rate` resamples with
    retained filter state and `mono` folds channels.
    """

    def __init__(
        self,
        file_path: _Path,
        block_frames: int = 48000,
        sample_rate: Optional[int] = None,
        mono: bool = False,
    ) -> None: ...
    @property
    def sample_rate(self) -> int: ...
    @property
    def channels(self) -> int: ...
    @property
    def duration(self) -> Optional[float]: ...
    @property
    def position(self) -> float: ...
    @property
    def block_frames(self) -> int: ...
    def read(self, frames: Optional[int] = None) -> npt.NDArray[np.float32]:
        """Read up to `frames` frames; returns an empty block at EOF.

        An oversized request that overflows the sample count raises
        SoundRsError(code="usage") and leaves the decoder usable.
        """
    def seek(self, seconds: float) -> None:
        """Seek to `seconds` from the start of the stream, clearing buffered audio."""
    def close(self) -> None: ...
    def __iter__(self) -> Decoder: ...
    def __next__(self) -> npt.NDArray[np.float32]: ...
    def __enter__(self) -> Decoder: ...
    def __exit__(self, *args: object) -> None: ...

class WavWriter:
    """Incremental WAV writer with bounded memory.

    Opens `path` (must end in `.wav`) and writes a placeholder header, then
    appends complete float32 frames chunk by chunk. `close()` or leaving a
    `with` block writes padding and rewrites the final RIFF/data sizes.
    Crash/kill before finalization leaves an incomplete file; writes are not
    atomic until `close()` finishes. `subtype` is `pcm16`, `pcm24` or `float32`.
    """

    def __init__(
        self, path: _Path, sample_rate: int, channels: int, subtype: str = "pcm16"
    ) -> None: ...
    @property
    def path(self) -> str: ...
    @property
    def sample_rate(self) -> int: ...
    @property
    def channels(self) -> int: ...
    @property
    def subtype(self) -> str: ...
    @property
    def frames(self) -> int:
        """Frames appended so far."""

    @property
    def closed(self) -> bool: ...
    def write(self, audio: npt.NDArray[np.float32]) -> None:
        """Append a 1D mono (only when `channels == 1`) or 2D `(frames, channels)` array.

        The array must have exactly the writer's channel count and finite
        samples; validation and the RIFF size limit are checked before writing.
        After `close()` this raises SoundRsError(code="usage").
        """

    def close(self) -> None:
        """Finalize padding and header sizes. Idempotent; I/O failures raise code="io"."""

    def __enter__(self) -> WavWriter: ...
    def __exit__(self, exc_type, exc_value, traceback) -> None: ...

class Player:
    """One output stream kept open, so playback starts without re-opening the device."""

    def __init__(self, device: Optional[str] = None) -> None: ...
    @property
    def device(self) -> str: ...
    @property
    def sample_rate(self) -> int: ...
    @property
    def channels(self) -> int: ...
    @property
    def volume(self) -> float: ...
    @volume.setter
    def volume(self, value: float) -> None: ...
    @property
    def position(self) -> float: ...
    @property
    def duration(self) -> Optional[float]: ...
    @property
    def is_playing(self) -> bool: ...
    @property
    def paused(self) -> bool: ...
    def play_file(self, path: _Path) -> None:
        """Stream a file; returns immediately, audio is decoded as it plays."""
    def play_array(
        self,
        array: npt.NDArray[np.float32],
        sample_rate: int,
        layout: str = "channels",
    ) -> None: ...
    def play_samples(self, samples: Sequence[float], src_channels: int, sample_rate: int) -> None:
        """Play interleaved samples with an explicit source channel count."""
    def pause(self) -> None: ...
    def resume(self) -> None: ...
    def stop(self) -> None: ...
    def seek(self, seconds: float) -> None: ...
    def wait(self) -> None:
        """Block until the current source finishes."""
    @property
    def underruns(self) -> int: ...
    @property
    def latency(self) -> Optional[float]: ...
    def enqueue(self, path: _Path) -> None: ...
    @property
    def queue(self) -> List[str]: ...
    def clear_queue(self) -> None: ...
    def begin_feed(self, sample_rate: int) -> None: ...
    def feed(self, array: npt.NDArray[np.float32]) -> None: ...
    def end_feed(self) -> None: ...
    def __enter__(self) -> "Player": ...
    def __exit__(self, *args: object) -> None: ...
