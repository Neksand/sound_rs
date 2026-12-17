# Hardware smoke report — 2026-12-17

Local, one-machine hardware validation (not CI, not cross-platform proof).

- Machine: Apple M5 Pro (arm64), macOS 26.6.2, Python 3.14.7
- Build: release extension, `sound_rs` 0.9.4 (`maturin develop --release`)
- Output device: `MacBook Pro Speakers` (default); input device:
  `MacBook Pro Microphone` (default), plus Steam virtual devices visible
- No audio saved to the repository; a temporary WAV was created under the OS temp dir
  and removed.

## Commands and observed results

```bash
SOUND_RS_PLAY=1 python tests/smoke.py
# soak ok (rss +0.0 MB, underruns 0)
# smoke ok
```

This exercised real output/input streams: `play_audio`, persistent `Player`
(pause/resume/seek/volume/position), queue handover, a five-block fed stream with zero
underruns, 100 playback cycles (RSS growth +0.0 MB, 0 underruns), and microphone
creation/recording (the optional timed-take assertions pass or skip only when no input
device exists; this machine has one).

Additional targeted checks on the same machine:

```python
with sound_rs.Recorder() as rec:
    rec.record_to("stream-take.wav", 0.25, subtype="pcm24", streaming=True)
audio, rate = sound_rs.load("stream-take.wav")
```

Observed: `audio.shape == (11776, 1)`, `rate == 48000`, file size `35372` bytes
(= 44-byte WAV header + 11776 × 3-byte PCM24, finalized with correct header), peak
≈ 0.0247 (quiet room microphone input). This validates the incremental
`record_to(streaming=True)` path on real macOS input hardware: bounded collection,
PCM24 encoding, header finalization and rename all completed and the result decodes.

A separate `Recorder().record(0.25)` check from the smoke script also passed.

## What this does not establish

- No Windows or Linux physical device run was performed in this report.
- No hot-swap/disconnect/reconnect test, Bluetooth-device test or long-duration soak.
- Results are one machine/date/device; headless CI still does not prove device behavior.
- Microphone permission was already granted for this environment; a denied-permission
  flow was not re-exercised here.
