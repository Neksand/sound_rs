# sound_rs launch kit — status 0.9.4 (2026-12-17)

Companion to [GROWTH_RESEARCH_2026-12-17.md](GROWTH_RESEARCH_2026-12-17.md) and
[LAUNCH_ARTICLE_2026-12-17.md](LAUNCH_ARTICLE_2026-12-17.md).

## Current status (already shipped)

- PyPI **0.9.4** (6 wheels + sdist) and GitHub releases `v0.8.1` … `v0.9.4`.
- CI green on Linux / Windows / macOS, Python 3.10–3.14; docs site and `llms.txt` live.
- README/PyPI page rewritten, comparison table, current benchmarks with losing rows,
  color accents + syntax highlighting on docs, social card `docs/assets/card.png`.
- Community files: `CONTRIBUTING.md`, `SECURITY.md`, issue/PR templates.
- Features shipped since 0.8.0:
  - frame-first editing & levels (`trim`, `join`, `gain` dB, `fade`, `normalize`, `peak`, `rms`);
  - `soundrs edit` CLI and MCP `edit_audio` tool (seconds/dB/linear options, JSON summary, no NumPy);
  - streaming `WavWriter` and `Recorder.record_to(..., streaming=True)` (bounded memory,
    temp-file finalize/rename);
  - edge fixes: offset at/past end, zero-frame WAV round-trip, `join(ndarray)` guard,
    `load_many` path hint, MCP `audio_info` with codec/bit-depth/frames;
  - f64 `peak`/`rms`, contiguous NumPy memcpy path, in-place unary edits, Rayon pool reuse.
- **Awesome-list PRs opened:**
  - https://github.com/faroit/awesome-python-scientific-audio/pull/102 (Read-Write, count 68 → 69)
  - https://github.com/andreimatveyeu/awesome-python-audio/pull/7 (Audio Processing & I/O; CSV + regenerated README)
  - https://github.com/rp-libs/awesome-rust-python/pull/5 (new Audio & Multimedia category)
  - https://github.com/kfrncs/awesome-rust-audio/pull/7 (Standalone)
  - `rust-unofficial/awesome-rust#3231` was closed: its bot requires 50+ GitHub stars or 2,000+
    crates.io downloads; revisit after adoption grows (sound_rs is on PyPI, not crates.io).
- **conda-forge staged-recipes PR opened and green:** https://github.com/conda-forge/staged-recipes/pull/36184
  (v1 recipe, source copied to `packaging/conda-forge/recipe.yaml`). Linter: "All recipes are
  excellent". All platform builds and tests pass: `linux_64`, `osx_64`, `win_64`, `fast finish`,
  `build status`. The earlier Windows test failure (`soundrs --version`) was fixed by declaring
  `build.python.entry_points` (`soundrs`/`sound-rs = sound_rs:cli`) for conda-native launchers.
- **macOS hardware smoke passed (0.9.4, one machine):**
  [HARDWARE_SMOKE_2026-12-17.md](HARDWARE_SMOKE_2026-12-17.md) — real playback
  (Player/pause/seek/queue/feed), 100-cycle soak (0.0 MB RSS growth, 0 underruns) and
  `record_to(..., streaming=True)` capturing 11776 PCM24 frames from the built-in
  microphone into a finalized WAV.
- GitHub description/topics/homepage updated (`audio-editing`, `mcp`, `recording` topics).

Remaining before posting:
1. Upload `docs/assets/card.png` in GitHub **Settings → General → Social preview** (manual UI).
2. Read/proofread [LAUNCH_ARTICLE_2026-12-17.md](LAUNCH_ARTICLE_2026-12-17.md), publish on
   dev.to / personal blog, and submit to PyCoder's Weekly (https://pycoders.com/submissions)
   and Python Weekly (https://www.pythonweekly.com/).
3. Post Show HN + Reddit/r/rust/Lobsters yourself from your accounts (below), and stay
   available 4–6 hours to reply. Agents cannot post to HN/Reddit for you.
4. No bought stars/downloads, no upvote rings, disclose authorship, keep limits visible
   (WAV-only, no mixing/effects/FFT/compressed export, benchmark one machine/date,
   hardware device tests are not proven by headless CI).

---

## Launch sequence (one coordinated week)

### Day 1 — article + newsletters
- Publish the technical article (draft ready) linking the repo, docs, benchmark report and
  `docs/reports/0.9.0-report.md` / `0.9.1-report.md` / `0.9.2-report.md` / `0.9.3-report.md`.
- Submit to PyCoder's Weekly and Python Weekly.
- Wait for maintainer response on awesome-list PR #102 (adjust wording if requested).

### Day 2 or 3 — Show HN (Tue–Thu morning US time heuristic)
- Submit the **GitHub repo URL**.
- Post the first comment immediately; answer every comment; **never ask for upvotes**.
- If it does not get traction, don't repost immediately; try a technical blog submission later.

### Day 4–5 — Reddit / Lobsters
- **r/Python:** only in the monthly **Showcase Thread** (rule #1 removes standalone
  showcases). Short human text, disclose you maintain it.
- **r/rust:** architecture self-post; check current rules, be transparent about ownership.
- **Lobsters:** link repo or article; tags `python`, `rust`, `audio`, `show` (or without `show` for article).

### Week 2–4
- Reply to every issue/comment; fix first real friction point and mention it.
- Consider conda-forge feedstock PR (needs sdist recipe with Rust + ALSA on each platform).
- Defer `awesome-python` until adoption evidence exists (capped 3+2 per use case, weighs
  PyPI downloads). Don't re-announce patches without a new capability/story.

---

## Copy bank (current)

### GitHub description / one-liner
> Fast Rust audio for Python: play, stream, decode, record, edit and write MP3, FLAC, WAV,
> M4A and Opus without ffmpeg. One wheel, typed, CLI + MCP.

Short pitch:
> Audio for Python, without ffmpeg. One wheel for playback, streaming decode, editing,
> recording and WAV output.

### Show HN
**Title:** `Show HN: sound_rs – play, edit and record audio in Python without ffmpeg`

**First comment:**
> Hi HN — I built sound_rs after one too many "play an MP3 in Python" paths ended in an
> abandoned package or an ffmpeg/PortAudio install. It is a Rust/PyO3 library that compiles
> MP3, FLAC, WAV, OGG, AAC/ALAC, Opus, AIFF and CAF decoders into one wheel, with streaming
> playback (bounded ring, seek/pause), NumPy decode with resampling, microphone recording,
> frame-first editing/levels, incremental WAV output, a CLI and an MCP server.
>
> `pip install sound_rs` then:
> ```python
> import sound_rs
> sound_rs.play_audio("music.mp3")
> with sound_rs.Player() as p:
>     p.play_file("long.flac"); p.seek(42.0); p.wait()
> ```
> No-device CLI edit also works: `soundrs edit in.mp3 out.wav --start 5 --end 20 --fade-in 0.3 --fade-out 1 --gain -3 --normalize 0.9 --json`.
>
> Benchmarks (Apple M5 Pro, Python 3.14, method in repo): first sound on a 10-minute FLAC
> 10 ms / 39 MB RSS vs 475 ms / 252 MB for soundfile+sounddevice; FLAC decode 260 ms vs
> 458 ms. It loses on WAV decode (120 vs 113 ms miniaudio) and MP3 decode (311 vs 266 ms
> soundfile) — the report has every row. It does not do multitrack mixing, effects or
> MP3/FLAC export (WAV output only).
>
> Code + docs + benchmark report: https://github.com/Neksand/sound_rs
> Feedback welcome, especially device quirks on Windows/Linux.

### r/Python monthly showcase thread
> **sound_rs — play, stream, edit, record and write audio without ffmpeg**
>
> I maintain a Rust-backed Python audio library. Decoders (MP3, FLAC, OGG, AAC/ALAC, Opus,
> AIFF, CAF, WAV) are compiled into the wheel, so there is no ffmpeg or PortAudio step:
> `pip install sound_rs`, then `sound_rs.play_audio("song.mp3")`. It also has a persistent
> `Player` (seek/pause/volume), NumPy `load` with resampling, a streaming `Decoder`,
> microphone recording, frame-first editing/levels (`trim`, `join`, `gain` in dB, `fade`,
> `normalize`, `peak`, `rms`), incremental `WavWriter`, a `soundrs` CLI (`edit`, `convert`,
> `info --json`) and an MCP server (`audio_info`, `convert`, `edit_audio`) for agents.
> Python 3.10+ wheels for Linux/macOS/Windows, typed.
>
> Not for multitrack mixing, effects or MP3 export — WAV output only — but it covers
> playback, datasets, recording, editing and writing in one dependency. Docs:
> https://neksand.github.io/sound_rs/ · repo: https://github.com/Neksand/sound_rs (MIT).

### r/rust self-post
**Title:** `sound_rs: audio playback, editing, recording and streaming WAV output for Python via PyO3`

> Architecture notes for a Python audio library I maintain: Symphonia 0.6 + symphonia-opus
> decoders, rubato streaming resampler, cpal output/input, an rtrb bounded ring fed by a
> decoder thread so playback doesn't retain the whole file, allocation-free audio callbacks,
> PyO3 abi3 wheels and cargo-audit-clean dependency updates. Newer pieces: frame-first
> editing on the decoded buffer, an incremental WAV writer that finalizes headers on close,
> and a temp-file streaming recorder (capture collector encodes directly to disk, renames on
> success). Fuzz/property tests cover parsers and ring/collector paths. Repo:
> https://github.com/Neksand/sound_rs (MIT). Feedback on internals welcome.

### Lobsters
**Title:** `sound_rs – audio for Python without ffmpeg`
**Tags:** `python`, `rust`, `audio`, `show`

### Newsletter blurb (~110 words)
> sound_rs is a Rust-backed Python audio library with decoders compiled into the wheel: play
> and stream MP3, FLAC, WAV, OGG, M4A/AAC, ALAC and Opus without ffmpeg or PortAudio; decode
> to NumPy with resampling; record from a microphone (streaming to disk with bounded memory);
> edit with trim/join/gain/fade/normalize and peak/RMS levels; and write WAV one-shot or
> incrementally with `WavWriter`. It ships a persistent seekable `Player`, a bounded-memory
> `Decoder`, parallel `load_many`, typed stubs, wheels for Linux/macOS/Windows on Python
> 3.10–3.14, a `soundrs` CLI and an MCP server for agents. Docs:
> https://neksand.github.io/sound_rs/

### awesome-python-scientific-audio — already submitted
PR https://github.com/faroit/awesome-python-scientific-audio/pull/102 with entry:
```markdown
* [sound_rs](https://github.com/Neksand/sound_rs) [:octocat:](https://github.com/Neksand/sound_rs) [:package:](https://pypi.org/project/sound-rs/) - Play, stream, edit, record and write audio with compiled-in decoders and no ffmpeg.
```

---

## Post-launch metrics

Baseline before launch (2026-12-17, after 0.9.4): 3 stars, 0 forks, 0 issues; last
14-day repository views 4 / 3 unique; PyPI was 3,347 downloads/30 days on the Dec 17
snapshot. Check day 7 and day 30:

```bash
gh api repos/Neksand/sound_rs --jq '{stars:.stargazers_count,forks:.forks_count,issues:.open_issues_count}'
gh api repos/Neksand/sound_rs/traffic/views --jq '{count,uniques}'
gh api repos/Neksand/sound_rs/traffic/clones --jq '{count,uniques}'
gh api repos/Neksand/sound_rs/traffic/popular/referrers --jq '.[] | {referrer,count,uniques}'
curl -s https://pypistats.org/api/packages/sound-rs/recent
curl -s "https://pypistats.org/api/packages/sound-rs/overall?mirrors=false"
```

Realistic 30-day goals: 15–50 new stars if a launch lands, 1–5 external issues/PRs,
5k–15k downloads/month, one external listing. A front-page HN hit can add 100+ stars in a
day but is high-variance; track it, don't promise it.

## Guardrails

- Never buy stars/downloads or join vote-exchange rings.
- No standalone showcases in r/Python; use the monthly/daily thread.
- Always disclose that you maintain the project.
- Keep limitations visible: WAV-only output, no mixing/effects/FFT/compressed export,
  benchmark numbers are one machine/date, hardware device behavior is not proven by headless CI.
- One launch per story: a new post needs a real new capability or a new technical write-up.
