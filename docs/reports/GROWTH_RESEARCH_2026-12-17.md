# Deep Research: Growing sound_rs (downloads and GitHub stars)

**Date:** 2026-12-17 · **Depth:** exhaustive · **Repo:** https://github.com/Neksand/sound_rs

**Method note:** Firecrawl CLI/MCP was not available in this workspace, so evidence
was collected with live PyPI/PyPI Stats/GitHub APIs plus web search and page fetches.
Every number below is either fetched directly or cited to a source in the Sources
section. Nothing in this report was purchased, boosted or fabricated.

---

## Executive Summary

`sound_rs` 0.8.0 is technically ahead of its distribution. It is a single typed wheel
that plays, streams, decodes, records and writes audio on Linux/macOS/Windows without
ffmpeg, PortAudio or libsndfile, with honest benchmarks and unusually complete docs.
Yet the public funnel is almost silent: **3 GitHub stars, 0 forks, 0 open issues, 3
repository views and 34 clones in the last 14 days**, while PyPI reports
**3,347 downloads in the last 30 days** (pypistats, including mirrors). The gap
between "people who install it" and "people who see it" is the bottleneck, not
missing features.

The market has a real opening. The simple incumbent libraries are stale or broken for
modern Python: `pydub` last released 0.25.1 in **March 2021** and imports the removed
`audioop` module on Python 3.13; `playsound` last released 1.3.0 in **July 2021**;
`simpleaudio` last released in **2019**. Together they still see ~17.3M + 55k + 23k
downloads per month. The healthy incumbents, `soundfile` (37.1M/month) and
`sounddevice` (15.2M/month), are two separate libraries with array-first playback,
no AAC in libsndfile, and no built-in seek/pause player. The strongest story is not
"Rust is fast" — it is **"audio I/O for Python without ffmpeg, without a stack of
dependencies, in one maintained wheel."**

High-leverage work is therefore: (1) turn the README/PyPI page and docs landing into a
conversion-focused product page with a clear comparison and a 30-second demo; (2)
refresh metadata, social cards and community files so the repo looks alive and easy to
try; (3) launch once with a coherent, honest technical story (Show HN, r/Python's
showcase thread, newsletters, awesome-python-scientific-audio, conda-forge); (4) use
the pydub/playsound breakage as a migration wedge; (5) measure views/clones/downloads
and iterate. Realistic outcomes from a well-executed launch are tens to low hundreds
of stars and a step-up in real downloads — not guaranteed virality. Anything promising
guaranteed stars or using bought engagement is noise and risks account bans.

---

## Key Findings

1. **Discovery, not installs, is the constraint.** GitHub traffic for the last 14 days:
   3 views / 2 unique visitors and 34 clones / 24 unique cloners, against 3,347 PyPI
   downloads in 30 days. The repo had 22 PyPI releases and 14 GitHub releases, mostly
   clustered in November 2026, with no open issues or forks. Release cadence alone has
   not created an audience. Sources: GitHub traffic API; pypistats.org/packages/sound-rs.

2. **The simple-audio incumbents are vulnerable.** `pydub` 0.25.1 (2021-03-10) is the
   de facto "manipulate audio" tutorial library with **17,260,694 downloads/month**, but
   it shells out to ffmpeg for non-WAV formats, has no seek/scrub playback, and fails to
   import on Python 3.13 without `audioop-lts` because `audioop` was removed from the
   standard library. Its repo still has 9,812 stars, so search traffic keeps flowing to
   a five-year-stale release. Sources: pypistats; PyPI JSON; docs.python.org audioop;
   pydub issue #839; realpython.com.

3. **`playsound` and `simpleaudio` are effectively abandoned.** `playsound` 1.3.0 is
   from 2021-07-24 (last repo push 2024-07-30); `simpleaudio` 1.0.4 is from 2019-11-29.
   The maintained fork `playsound3` has only ~92 stars and 42,485 downloads/month. The
   "I just want to play this MP3" query still has enormous tutorial SEO volume, and
   sound_rs's one-liner (`sound_rs.play_audio("track.mp3")`) fits it exactly.

4. **The healthy incumbents are a two-library stack.** `soundfile` (37.1M/month, 879
   stars, latest 0.14.0 in June 2026) decodes but does not play; `sounddevice`
   (15.2M/month, 1,294 stars, latest 0.5.6 in August 2026) plays/records arrays through
   PortAudio but does not decode files; libsndfile cannot read AAC/M4A. Streaming file
   playback with pause/seek/volume requires a custom `OutputStream` plus queue. This is
   the exact integration cost sound_rs removes.

5. **README quality is product quality on PyPI.** PyPI renders the README as the long
   description and explicitly recommends a structured, scannable, current long
   description; the short description is the first thing seen in search. The pre-change
   README opened with "that I built and maintain", a 40-bullet feature dump, and
   historical 0.3.0 benchmark math near the top of the benchmark section, with no
   quickstart hero, comparison table, or migration CTA. The new README (this change)
   puts install + quickstart + comparison + current benchmark headline first.

6. **Docs were deep but had conversion leaks.** The landing page still headlined 0.3.0
   figures (11 ms, 43 MB), the FAQ claimed only three platforms had wheels while the
   install page listed six wheel targets, the browser tab had no favicon, shared links
   had no `og:image`/Twitter card, and the migration page title did not mention
   sounddevice/soundfile/pydub/playsound. All fixed locally and regenerated; the
   benchmark page now leads with the 2026-11-12 run and keeps 0.3.0 as historical.

7. **Repo hygiene gaps were visible.** No `CONTRIBUTING.md`, `SECURITY.md`, issue
   templates or PR template; no CI or stars badge in the README; no social preview
   image; GitHub description still says "~9 ms to first sound" while the current report
   says 10.2 ms. These are low-effort trust signals, especially for a native-code
   decoder that parses untrusted files.

8. **Launch rules matter more than launch effort.** Show HN requires something people
   can try, worked on personally, with no solicited upvotes. r/Python rule #1 routes
   showcase/project posts into the monthly showcase thread or daily threads; standalone
   showcases are removed. `awesome-python` (340k stars) now caps use cases at 3 obvious
   choices + 2 challengers and decides mainly on PyPI adoption, so it is a poor early
   target; `awesome-python-scientific-audio` (1,727 stars) is active and accepts
   Read/Write entries with one link per PR. Sources: HN showhn.html; r/Python rules;
   awesome-python CONTRIBUTING; awesome-python-scientific-audio CONTRIBUTING.

9. **The benchmark story is strong when stated honestly.** 2026-11-12 local run
   (Apple M5 Pro, Python 3.14): cold import 1.0 ms vs 28.3 ms soundfile; metadata on a
   10-minute MP3 1.1 ms; first sound on a 10-minute FLAC 10.2 ms / 39 MB RSS vs 475 ms
   / 252 MB for soundfile+sounddevice; playback overhead +26 ms vs +216 ms; FLAC decode
   260 ms vs 458 ms; AAC/M4A decode 353 ms vs 577 ms pydub (libsndfile cannot read it).
   It also loses cleanly: WAV decode 120 vs 113 ms miniaudio, MP3 decode 311 vs 266 ms
   soundfile. Keeping those two losing rows in the pitch builds credibility on HN and
   Reddit, where benchmark marketing gets audited in the comments.

10. **Feature roadmap does not match the funnel.** The roadmap's next planned work is
    editing/level analysis and incremental disk recording. That may be valuable later,
    but the current blockers are awareness and first-run conversion. An editing API
    would also collide with pydub's actual strengths (cut/mix/export) and with NumPy
    one-liners; validate demand with users first. The pydub migration page and FAQ
    already frame the honest boundary: playback/decode/record/WAV yes, editing no.

---

## Detailed Analysis

### Positioning

**One-liner (short):** Fast Rust audio for Python: play, stream, decode, record and
write MP3, FLAC, WAV, OGG, M4A and Opus without ffmpeg.

**Message hierarchy:**
1. No ffmpeg / no PortAudio / no libsndfile — decoders and recorder are in one wheel.
2. Playback that streams, seeks and pauses with bounded memory (a real `Player`).
3. One API for playback, NumPy decode + resample, recording, WAV writing, CLI and MCP.
4. Honest performance numbers, including the rows where it loses.
5. Typed, Python 3.10–3.14, Linux/macOS/Windows wheels.

**Who to target first:** (a) developers following "play an MP3 in Python" tutorials who
hit playsound/pydub/ffmpeg failures; (b) ML/audio-data users who want `load(...,
sample_rate=16000, mono=True)` and parallel `load_many` without libsndfile's format
gaps; (c) tool/app developers who need a seekable player or microphone-to-WAV in one
dependency. The MCP server is a secondary angle for the 2026 agent-tooling wave.

### Competitive snapshot (2026-12-17)

| Package | PyPI downloads / 30 d | GitHub stars | Latest release | Weakness sound_rs addresses |
|---|---:|---:|---|---|
| soundfile | 37,072,449 | 879 | 0.14.0 (2026-06-06) | decode only; no AAC/M4A; no playback |
| pydub | 17,260,694 | 9,812 | 0.25.1 (2021-03-10) | ffmpeg subprocess; audioop broken on 3.13; no seek |
| sounddevice | 15,178,149 | 1,294 | 0.5.6 (2026-08-17) | PortAudio binding; array-first; no file decoding |
| librosa | 12,876,445 | 10,159 | — | analysis-focused; heavy import; no playback/recording |
| miniaudio | 2,102,583 | — | — | decode/playback niche; no rich streaming/metadata story |
| pyaudio | 1,171,439 | — | — | PortAudio binding; setup friction |
| pedalboard | 1,059,559 | — | — | effects/DSP focus, not lightweight I/O |
| soundcard | 405,267 | — | — | playback/recording wrapper; niche OS quirks |
| audiofile | 51,082 | — | — | decode only |
| playsound | 54,857 | 547 | 1.3.0 (2021-07-24) | abandoned; broken releases; no controls |
| playsound3 | 42,485 | 92 | active fork | still one-shot playback only |
| simpleaudio | 23,318 | — | 1.0.4 (2019-11-29) | unmaintained; no modern formats |
| just-playback | 1,796 | — | — | tiny; playback only |
| **sound_rs** | **3,347** | **3** | **0.8.0 (2026-11-21)** | — |

(Blank stars mean the GitHub API lookup did not return a value; not claimed as zero.)

### Funnel audit and changes made locally

| Surface | Problem found | Change prepared |
|---|---|---|
| `README.md` / PyPI long description | maintainer-first intro, feature wall, stale historical benchmark headline, no comparison or demo | rewritten: one-line pitch, install, quickstart, persistent player, no-device demo, comparison table, 2026-11-12 benchmark with losses, condensed features, migration CTA, star CTA |
| `pyproject.toml` | keyword list missing recording/microphone/converter/CLI/MCP terms; description did not mention record/write; sparse classifiers; changelog URL pointed at releases index | description, keywords, classifiers and Changelog URL updated |
| Docs landing | 0.3.0 figures, no comparison snapshot | current figures with date/caveat, comparison table, migration link |
| Docs migration | title not searchable by competitor names; pydub stale-release fact missing | retitled/described, pydub 0.25.1 + audioop note, expanded trade-off table |
| Docs benchmarks | led with 0.3.0 historical table | leads with 2026-11-12 results and loses section; 0.3.0 kept as historical |
| Docs FAQ | stale wheel/platform claim; no high-intent questions | fixed platform list; added "play MP3 without ffmpeg", "pydub replacement", "convert to WAV", "do I need NumPy" |
| Docs `<head>` | no og/twitter image or card, no JSON-LD, no favicon | 1200×630 social card, og/twitter meta, SoftwareApplication JSON-LD, favicon, theme-color |
| Repo community | no contributing/security/issue/PR files | added `CONTRIBUTING.md`, `SECURITY.md`, YAML issue forms, PR template |
| Examples | only a benchmark script | added `examples/demo.py`, runnable with no audio device |
| GitHub metadata (remote, pending approval) | description stale, homepage points at PyPI, topics do not mention recording/MCP, no social preview | commands and replacement description in `LAUNCH_KIT_2026-12-17.md` |

### Growth plan (priority order)

**P0 — conversion foundation (local edits done; needs commit/push/release to affect
PyPI and docs site).** PyPI only updates its rendered README/metadata when a new
version is uploaded. Either cut a metadata-only patch release (e.g. 0.8.1) right after
merging, or hold the README refresh for the next feature release. Pushing docs to
`master` updates GitHub Pages quickly; a GitHub release tag updates PyPI via the
existing workflow.

**P1 — one coordinated launch (not repeated drive-by posts).**
- Submit `awesome-python-scientific-audio` PR (Read/Write entry, one link per PR).
- Submit to PyCoder's Weekly / Python Weekly / other newsletter forms.
- Publish one technical article with the build/benchmark story: "Audio for Python
  without ffmpeg: measuring a Rust/PyO3 audio library against libsndfile and
  PortAudio" — link the repo and docs, include the losing rows.
- Show HN on a weekday morning US time with a title that names the job and a first
  comment that is personal, concrete and asks for feedback (draft in launch kit).
- r/Python monthly showcase thread (rules prohibit standalone showcases), short
  human text, disclose authorship.
- Optional: r/rust self-post about the PyO3/streaming architecture; Lobsters link.

**P2 — compounding channels.**
- conda-forge feedstock (large scientific-Python distribution channel; needs a
  maintainer account and a feedstock PR).
- Follow-up releases with one headline each (e.g. "incremental disk recording",
  "editing/level analysis") only when the feature is real and tested.
- Keep developer-facing docs pages targeting long-tail queries ("play mp3 without
  ffmpeg", "python record microphone to wav", "sounddevice alternative").
- Respond to every issue/PR quickly; add a `good first issue` from real feedback.

**P3 — retention.**
- Collect feedback in issues rather than asking for stars everywhere.
- Add a short "Who uses it" or example gallery once real users exist.
- Track metrics weekly; avoid vanity release spam.

### Metrics and realistic targets

Baseline (2026-12-17): 3 stars; 3 views / 34 clones per 14 days; 3,347 PyPI
downloads/month (with mirrors); 0 open issues.

Leading indicators after launch: GitHub unique views/clones and referrers, PyPI
downloads without mirrors (`pypistats.org/api/packages/sound-rs/overall?mirrors=false`),
newsletter/press pickups, issues and PRs from non-maintainers.

Illustrative 30-day goals (not guarantees): 15–50 new stars if a launch lands; 1–5
external issues/PRs; 5k–15k downloads/month; first external blog/awesome-list listing.
A front-page HN hit is high variance and can produce 100+ stars in a day, but cannot be
engineered — only positioned for. Stars/downloads are lagging indicators of real
usefulness; do not buy or trade them (against platform rules and worthless for
adoption).

---

## Contrarian Views And Risks

- **"No ffmpeg" is a wedge, not a moat.** ffmpeg is on almost every developer machine
  and every CI image; libsndfile/sounddevice are reliable and actively maintained.
  Users with simple WAV needs have no pain. The pitch must target the fragmentation
  (two libraries, custom stream, AAC gaps) and the install-friction segments, not
  pretend ffmpeg is broken.
- **WAV-only output limits "pydub replacement" claims.** pydub users often want MP3
  export and cutting. sound_rs explicitly does not do that. Claiming full replacement
  invites hostile comments; the docs already state the trade-off and should keep doing so.
- **Rust is not a user benefit by itself.** HN/Reddit readers will ask "why not
  soundfile/sounddevice?" The answer must be integration, formats, latency and memory
  numbers with method and date, plus the honest losses.
- **Audio device coverage is uneven and hard to prove.** CI runs headless; hardware
  playback/recording is tested only locally. Linux uses ALSA and needs
  `pipewire-alsa`/`pulseaudio-alsa`; macOS permissions differ by terminal; Windows
  exclusive-mode devices can fail. Launch copy must not claim universal device
  reliability. The "Beta" classifier is honest until broader device evidence exists.
- **Launch spikes decay.** A single successful post does not sustain downloads without
  issues answered, docs improved from feedback, and a believable release cadence. Avoid
  re-posting the same announcement across every channel on the same day; read each
  community's rules. r/Python removes standalone showcases; HN forbids asking friends
  to upvote; awesome-python caps entries and weighs adoption, so early PRs there are
  likely rejected.
- **Downloads are noisy.** pypistats "last month" includes mirrors and automated
  installers; the all-time series shows tiny non-mirror numbers in mid-2026. Judge
  growth by the mirror-free series, GitHub referrers and stars/issues together, not one
  number.
- **Feature creep risk.** Building an editing/effects API to chase pydub users would
  expand surface area and maintenance without evidence of demand, and still lack
  MP3/FLAC encoding. Keep sound_rs focused on I/O; add features when users ask.

---

## Open Questions

- Which user segment converts best: tutorial beginners playing an MP3, ML/dataset
  users decoding/resampling, or app developers needing a seekable player/recorder?
- Would a lightweight frame-first editing module (trim/join/gain/normalize) be used,
  or is NumPy enough? Needs user interviews/issues before building.
- Is WAV-only output acceptable for the target users, or is FLAC/MP3 export the
  actual reason pydub users stay?
- What does mirror-free PyPI usage look like over the next 30 days after the metadata
  refresh? (Current all-mirror count hides the real number.)
- Does the maintainer have the Reddit/HN account standing and availability to host a
  launch thread and answer comments all day? If not, newsletters/awesome lists first.
- Are there any hardware device failures on Windows/Linux that should be documented
  before asking for a wider launch?

---

## Sources

- https://pypistats.org/packages/sound-rs — sound_rs 3,347 downloads last month; mirror-free series.
- https://pypi.org/pypi/sound-rs/json — 0.8.0 metadata, 22 releases, latest upload 2026-11-21.
- https://github.com/Neksand/sound_rs — repository, README, release list, docs.
- https://api.github.com/repos/Neksand/sound_rs/traffic/views and `/traffic/clones` — 3 views / 34 clones over 14 days.
- https://pypistats.org/packages/soundfile — 37,072,449 downloads/month.
- https://pypistats.org/packages/sounddevice — 15,178,149 downloads/month.
- https://pypistats.org/packages/pydub — 17,260,694 downloads/month.
- https://pypistats.org/packages/playsound, https://pypistats.org/packages/playsound3 — 54,857 and 42,485 downloads/month.
- https://pypistats.org/packages/simpleaudio — 23,318 downloads/month.
- https://pypi.org/pypi/pydub/json — 0.25.1 uploaded 2021-03-10.
- https://pypi.org/pypi/playsound/json — 1.3.0 uploaded 2021-07-24.
- https://pypi.org/pypi/simpleaudio/json — 1.0.4 uploaded 2019-11-29.
- https://pypi.org/pypi/soundfile/json, https://pypi.org/pypi/sounddevice/json — current versions/dates.
- https://github.com/jiaaro/pydub — 9,812 stars.
- https://github.com/bastibe/python-soundfile — 879 stars.
- https://github.com/spatialaudio/python-sounddevice — 1,294 stars.
- https://github.com/TaylorSMarks/playsound — last push 2024-07-30.
- https://docs.python.org/3/library/audioop.html — audioop removed in Python 3.13.
- https://github.com/jiaaro/pydub/issues/839 — pydub ModuleNotFoundError: pyaudioop on 3.13.
- https://pypi.org/project/audioop-lts/ — compatibility shim for removed audioop.
- https://pypi.org/project/pydub-lts/ — fork fixing Python 3.13 import.
- https://www.assemblyai.com/blog/python-audio-processing-libraries — 2026 overview; pydub stale, sounddevice/soundfile healthy.
- https://realpython.com/playing-and-recording-sound-python — tutorial traffic driver; pydub/playsound/sounddevice comparisons.
- https://www.libhunt.com/compare-pydub-vs-ffmpeg-python — community complaints about missing native no-ffmpeg cross-platform playback with seeking.
- https://docs.pypi.org/project-management/project-descriptions/ — PyPI short/long description best practices.
- https://packaging.python.org/en/latest/guides/making-a-pypi-friendly-readme/ — PyPI README rendering.
- https://docs.pypi.org/project_metadata — PyPI metadata fields.
- https://news.ycombinator.com/showhn.html — Show HN guidelines (try-able, personal, no vote solicitation).
- https://www.reddit.com/r/Python/about/ — r/Python rule: showcases go in monthly/daily showcase threads.
- https://www.reddit.com/r/Python/comments/1vfemi1/showcase_thread — example monthly showcase thread (Dec 2026).
- https://github.com/vinta/awesome-python — 340,493 stars; audio list structure.
- https://github.com/vinta/awesome-python/blob/master/CONTRIBUTING.md — use-case caps, adoption evidence, challenger rules.
- https://github.com/faroit/awesome-python-scientific-audio — 1,727 stars; Read/Write section.
- https://github.com/faroit/awesome-python-scientific-audio/blob/master/CONTRIBUTING.md — one link per PR entry format.
- https://github.com/rust-unofficial/awesome-rust — 61,530 stars; audio section is Rust crates.
- https://thinklymagazine.com/github-marketing-strategy-repo-traffic-stars — secondary commentary on Show HN/Reddit/awesome lists.
- https://launchranked.com/launch-guides/python-library — secondary commentary on PyPI page as the landing page.
- https://www.profitablefounder.xyz/blog/open-source-marketing — secondary commentary on Show HN/Reddit cadence.
- https://gingiris.github.io/growth-tools/blog/2026/03/25/how-to-get-more-github-stars-the-definitive-guide-33k-stars-case-study/ — secondary commentary on README/GIF/launch sequencing.

## Rerun Inputs

```
workflow: firecrawl-deep-research
topic: Growing sound_rs (Python audio library) — downloads and GitHub stars
depth: exhaustive
output: markdown
```
