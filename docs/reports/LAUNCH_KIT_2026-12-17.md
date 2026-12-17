# sound_rs launch kit — 2026-12-17

Practical companion to [GROWTH_RESEARCH_2026-12-17.md](GROWTH_RESEARCH_2026-12-17.md).
Nothing here has been pushed, tagged, published or posted: the repository gate
requires the maintainer's explicit approval after reviewing this report and the diff.

Ground rules: no bought stars/downloads, no upvote rings, no fabricated users, no
standalone showcase posts in communities that ban them (r/Python), and honest limits
in every post (WAV-only output, no mixing/effects or compressed export, benchmark
date/hardware, device caveats).

---

## 0. What is already changed locally (ready to commit)

| File | Why |
|---|---|
| `README.md` | conversion-focused PyPI/GitHub page: hero, quickstart, comparison, 2026-11-12 benchmark headline with losses, migration CTA, star CTA |
| `pyproject.toml` | searchable description, keywords, classifiers, changelog URL |
| `docs/_content.py` | updated landing figures + comparison, retitled migration page, current benchmark table, FAQ fixes + high-intent questions |
| `docs/_build.py` | OG/Twitter cards, JSON-LD, favicon, theme-color, llms.txt copy |
| `docs/assets/card.png` | 1200×630 social/README card |
| `docs/assets/favicon.svg` | docs favicon |
| `docs/reports/GROWTH_RESEARCH_2026-12-17.md` | research report |
| `docs/reports/LAUNCH_KIT_2026-12-17.md` | this playbook |
| `CONTRIBUTING.md`, `SECURITY.md` | contribution + vulnerability reporting paths |
| `.github/ISSUE_TEMPLATE/*`, `.github/PULL_REQUEST_TEMPLATE.md` | issue/PR hygiene |
| `examples/demo.py` | runnable no-audio-device demo (`python examples/demo.py`) |
| generated `docs/*.html`, `*.md`, `llms.txt`, `search.json`, `sitemap.xml` | rebuilt and checked with `docs/check_site.py` and `docs/check_api.py` |

Checks already run locally: `docs/_build.py`, `check_api.py`, `check_site.py`,
`tests/smoke.py`, `python -m unittest discover -s tests -p 'test_*.py'` (58 tests),
`examples/demo.py`. Full cargo/clippy/audit and real-device tests were not rerun for
these docs-only changes; CI will cover the headless matrix.

---

## 1. Ship it (needs maintainer approval)

PyPI renders the README and `pyproject.toml` metadata only when a new version is
uploaded, so plan a metadata refresh release (e.g. `0.8.1`) or fold this into the
next feature release.

```bash
# review
git diff --stat
python3 docs/_build.py
python docs/check_api.py && python docs/check_site.py

# commit + push
git add -A
git commit -m "docs: conversion-focused README, refreshed site, community files, growth research"
git push origin master
```

Update the GitHub repository metadata (stale "~9 ms" description, PyPI homepage,
topics capped at 20 so swap two, optional Discussions):

```bash
gh repo edit Neksand/sound_rs \
  --description "Fast Rust audio for Python: play, stream, decode, record and write MP3, FLAC, WAV, M4A and Opus without ffmpeg. One wheel, typed, CLI + MCP." \
  --homepage "https://neksand.github.io/sound_rs/" \
  --remove-topic cpal --remove-topic maturin \
  --add-topic recording --add-topic mcp
```

Manual, no API: **Settings → General → Social preview → upload `docs/assets/card.png`**
(also update the repo Website field if the homepage change is not enough).

Metadata-only PyPI refresh:

```bash
# bump Cargo.toml version 0.8.0 -> 0.8.1, rebuild docs so the header version matches
python3 docs/_build.py
git add -A && git commit -m "0.8.1: README, docs and metadata refresh"
git tag -a v0.8.1 -m "0.8.1 — README and docs refresh"
git push origin master v0.8.1
gh release create v0.8.1 --title "0.8.1 — docs, metadata and launch polish" --generate-notes
```

The existing `release.yml` builds all wheels/sdist and publishes to PyPI on the tag.

---

## 2. Launch sequence (one coordinated week, not drive-by posting)

### Day 0 — prerequisites
- Release is live on PyPI and `pip install sound_rs` shows the new page.
- `python examples/demo.py` works after a fresh install.
- GitHub social preview and description are updated.
- Maintainer is available to reply to comments for 4–6 hours on launch day.

### Day 1 — awesome list + newsletters (low risk, compounding)
1. **awesome-python-scientific-audio PR** (one link per PR, entry format below).
   Section: `Read-Write` (also plausible: `Realtime applications`; pick one).
2. **PyCoder's Weekly** submission (https://pycoders.com/submissions) and
   **Python Weekly** (https://www.pythonweekly.com/), plus any newsletter that
   accepts tool links.
3. **Technical article** (dev.to / personal blog) with the build + benchmark story;
   link the repo, docs and the full benchmark report.

### Day 2 or 3 — Show HN (Tue–Thu morning US time is the usual heuristic)
- Submit the **GitHub repo URL**, not the PyPI page or a landing page.
- Post the first comment immediately; stay and answer everything.
- Do not ask anyone to upvote or comment (HN rule).
- If it does not get traction, do not repost immediately; try a regular
  technical submission or a different angle later.

### Day 4–5 — Reddit / Lobsters
- **r/Python:** post only in the monthly **Showcase Thread** (rule #1 removes
  standalone showcases). Disclose authorship; keep it short and human.
- **r/rust:** self-post about the PyO3/Symphonia/rubato/ring-buffer architecture;
  check current rules and be transparent that it is your project.
- **Lobsters:** link the repo/article with tags `python`, `rust`, `audio`.

### Week 2–4 — follow-through
- Reply to every issue/comment; fix the first real friction point and mention it.
- Submit the **conda-forge** feedstock PR (P2; needs a conda-forge-ready recipe
  that builds from sdist with Rust + ALSA on each platform — not a one-liner).
- Revisit `awesome-python` only once adoption evidence exists (their CONTRIBUTING
  caps entries at 3 obvious + 2 challengers per use case and weighs PyPI downloads;
  a 3-star project is likely rejected today).
- Do not re-announce every patch; post again only for a real headline feature.

---

## 3. Copy bank

### GitHub description / one-liner
> Fast Rust audio for Python: play, stream, decode, record and write MP3, FLAC, WAV,
> M4A and Opus without ffmpeg. One wheel, typed, CLI + MCP.

Short pitch:
> Audio for Python, without ffmpeg. One wheel for playback, streaming decode,
> recording and WAV output.

### Show HN
**Title:** `Show HN: sound_rs – play and stream audio in Python without ffmpeg`

**First comment:**
> Hi HN — I built sound_rs because every "play an MP3 in Python" path I tried ended
> in either an abandoned package or an ffmpeg/PortAudio install. It is a Rust/PyO3
> audio library that compiles MP3, FLAC, OGG, AAC/ALAC, Opus, AIFF, CAF and WAV
> decoders into one wheel, with streaming playback (bounded ring buffer, seek/pause),
> NumPy decode with resampling, microphone recording and WAV writing.
>
> `pip install sound_rs` then:
> ```python
> import sound_rs
> sound_rs.play_audio("music.mp3")
> with sound_rs.Player() as p:
>     p.play_file("long.flac"); p.seek(42.0); p.wait()
> ```
> In my local benchmarks (Apple M5 Pro, Python 3.14, method in the repo) first sound
> on a 10-minute FLAC is 10 ms / 39 MB RSS vs 475 ms / 252 MB for
> soundfile+sounddevice, and FLAC decode is 260 ms vs 458 ms. It loses on WAV decode
> (120 vs 113 ms miniaudio) and MP3 decode (311 vs 266 ms soundfile) — the report has
> all the rows. Frame-first editing covers trim/join/gain in dB/fade/normalize and
> peak/RMS levels; it still does not do multitrack mixing/effects or MP3/FLAC export
> (WAV output only).
>
> Code, docs and the full benchmark report: https://github.com/Neksand/sound_rs
> Happy to hear what is missing or wrong — especially device quirks on
> Windows/Linux.

### r/Python monthly showcase thread
> **sound_rs — play, stream, decode, record and write audio without ffmpeg**
>
> I maintain a Rust-backed Python audio library. The decoders (MP3, FLAC, OGG,
> AAC/ALAC, Opus, AIFF, CAF, WAV) are compiled into the wheel, so there is no ffmpeg
> or PortAudio step: `pip install sound_rs`, then `sound_rs.play_audio("song.mp3")`.
> It also has a persistent `Player` with seek/pause/volume, NumPy `load` with
> resampling, a streaming `Decoder`, microphone recording, WAV writing, a CLI and an
> MCP server, plus frame-first editing (trim, join, gain in dB, fade, normalize,
> peak/RMS levels). Python 3.10+ wheels for Linux/macOS/Windows, typed.
>
> Not for multitrack mixing, effects or MP3 export — WAV output only — but it
> covers playback, datasets, recording, writing and single-clip editing in one
> dependency. Docs:
> https://neksand.github.io/sound_rs/ · repo:
> https://github.com/Neksand/sound_rs (MIT). Feedback welcome.

### r/rust self-post
**Title:** `sound_rs: audio playback, decoding, recording and WAV writing for Python via PyO3`

> A short write-up of the architecture behind a Python audio library I maintain:
> Symphonia 0.6 + symphonia-opus for decoding in pure Rust, rubato for streaming
> resampling, cpal for output/input, an rtrb bounded ring fed by a decoder thread
> so playback doesn't retain the whole file, PyO3 abi3 wheels, fuzz/property tests
> on the parsers. Interesting bits were gapless MP3/AAC trimming, the ring
> underrun/stall handling, and keeping the audio callback allocation-free. It also
> exposes a CLI and a stdio MCP server. Repo: https://github.com/Neksand/sound_rs
> (MIT). Feedback on the Rust internals is very welcome.

### Lobsters
**Title:** `sound_rs – audio for Python without ffmpeg`
**Tags:** `python`, `rust`, `audio`, `show`

### Newsletter blurb (100 words)
> sound_rs is a Rust-backed Python audio library with the decoders compiled into the
> wheel: play and stream MP3, FLAC, WAV, OGG, M4A/AAC, ALAC and Opus without ffmpeg
> or PortAudio, decode to NumPy with resampling, record from a microphone, and write
> WAV. It ships a persistent seekable `Player`, a bounded-memory streaming `Decoder`,
> parallel `load_many`, typed stubs, wheels for Linux/macOS/Windows on Python
> 3.10–3.14, a `soundrs` CLI and an MCP server. Docs:
> https://neksand.github.io/sound_rs/

### awesome-python-scientific-audio PR entry (Read-Write)
```markdown
* [sound_rs](https://github.com/Neksand/sound_rs) [:octocat:](https://github.com/Neksand/sound_rs) [:package:](https://pypi.org/project/sound-rs/) - Play, stream, decode, record and write audio with compiled-in decoders and no ffmpeg.
```
PR note: one link, MIT, Python 3.10+, wheels on Linux/macOS/Windows; description
matches the list's format (no "Python" mention).

---

## 4. Post-launch metrics (check day 7 and day 30)

| Metric | Baseline (2026-12-17) | Source |
|---|---|---|
| GitHub stars | 3 | GitHub API |
| Views / clones (14 d) | 3 / 34 | GitHub traffic API (auth token needed) |
| PyPI downloads, 30 d (with mirrors) | 3,347 | pypistats recent |
| PyPI downloads, mirror-free | small; see `/overall?mirrors=false` | pypistats API |
| External issues / PRs | 0 | GitHub |
| Awesome/newsletter/blog mentions | 0 | manual |

Useful calls:

```bash
gh api repos/Neksand/sound_rs --jq '{stars:.stargazers_count,forks:.forks_count,issues:.open_issues_count}'
gh api repos/Neksand/sound_rs/traffic/views --jq '{count,uniques}'
gh api repos/Neksand/sound_rs/traffic/clones --jq '{count,uniques}'
gh api repos/Neksand/sound_rs/traffic/popular/referrers --jq '.[] | {referrer,count,uniques}'
curl -s https://pypistats.org/api/packages/sound-rs/recent
curl -s "https://pypistats.org/api/packages/sound-rs/overall?mirrors=false"
```

Realistic 30-day goals: 15–50 new stars if a launch lands, 1–5 external
issues/PRs, 5k–15k downloads/month, one external listing. A front-page HN hit can
add 100+ stars in a day but is high-variance; track it, don't promise it.

---

## 5. Guardrails

- Never buy stars/downloads or join vote-exchange rings.
- Do not post standalone showcases in r/Python; use the monthly/daily thread.
- Always disclose that you maintain the project.
- Keep the limitations visible: no mixing/effects or compressed export, WAV-only
  output, device testing is local/headless in CI, benchmark numbers are one
  machine/date.
- One launch per story: a new post needs a real new capability or a genuinely new
  technical write-up, not a reworded announcement.
