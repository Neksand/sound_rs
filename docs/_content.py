"""Page content. Imported by _build.py, which renders the HTML."""

from _build import code, note, page, warn


page(
    "index.html",
    "Overview",
    "sound_rs plays, streams, records, edits and decodes audio in Python — MP3, FLAC, WAV, OGG, M4A/AAC, ALAC and Opus — with built-in decoders and no ffmpeg.",
    """
<p class="kicker">Python · Rust · macOS / Windows / Linux</p>
<h1>Audio for Python, without <span class="hl">ffmpeg</span>.</h1>
<p class="lead">sound_rs plays, streams, decodes, records, writes and edits the audio formats
people actually have — MP3, FLAC, WAV, OGG/Vorbis, M4A/AAC/ALAC, Opus in Ogg/WebM, AIFF and
CAF — from a single wheel. The decoders are compiled in: no ffmpeg binary, no PortAudio
install, no libsndfile. Linux wheels bundle the ALSA runtime, and array APIs need NumPy.</p>
<p class="formats"><span>MP3</span><span>FLAC</span><span>WAV</span><span>OGG</span><span>M4A/AAC</span><span>Opus</span><span>AIFF</span><span>CAF</span></p>

<div class="figures">
  <div><span>First sound</span><b>10 ms</b><i>on a 10-minute FLAC</i></div>
  <div><span>Memory</span><b>39 MB</b><i>while streaming that file</i></div>
  <div><span>Import</span><b>1.0 ms</b><i>versus 28 ms for soundfile</i></div>
  <div><span>Platforms</span><b>3</b><i>Linux, Windows, macOS</i></div>
</div>
<p>Figures above are local 2026-11-12 measurements on one Apple M5 Pro, not device
guarantees. The <a href="benchmarks.html">benchmark page</a> has the method, the full
tables and the rows where sound_rs loses.</p>

""" + code("""
pip install sound_rs
""", "bash") + code("""
import sound_rs

with sound_rs.Player() as player:
    player.play_file("music.flac")   # streams from disk, returns immediately
    player.seek(42.0)
    print(player.position, player.duration)
    player.wait()
""") + """
<h2 id="why">Why not just soundfile + sounddevice or pydub?</h2>
<table class="compare">
  <tr><th></th><th>sound_rs</th><th>soundfile + sounddevice</th><th>pydub</th></tr>
  <tr><td>External runtime</td><td>none — decoders in the wheel</td><td>libsndfile + PortAudio</td><td>ffmpeg on PATH</td></tr>
  <tr><td>Formats</td><td>WAV, MP3, FLAC, OGG, M4A/AAC/ALAC, Opus, AIFF, CAF</td><td>WAV, FLAC, MP3, OGG; no AAC</td><td>whatever ffmpeg reads</td></tr>
  <tr><td>Streaming playback, seek, pause</td><td>built in</td><td>custom OutputStream + queue</td><td>no seek; extra playback backend</td></tr>
  <tr><td>Recording</td><td>yes</td><td>yes</td><td>no</td></tr>
  <tr><td>Python 3.13 / 3.14</td><td>wheels</td><td>wheels</td><td>0.25.1 (2021) needs audioop-lts</td></tr>
  <tr><td>Editing / mixing</td><td>trim, join, gain, fade, normalize, peak/RMS</td><td>no</td><td>cut, mix, effects via ffmpeg</td></tr>
</table>
<p>If you need multitrack mixing, effects or MP3/FLAC export, pydub with ffmpeg is still the
right tool. For playback, datasets, recording, WAV writing and frame-first editing with level
analysis, sound_rs replaces a stack of libraries with one wheel.
<a href="migration.html">Migration recipes</a> show the exact code swaps.</p>

<h2 id="what-it-does">What it does</h2>
<ul>
  <li><strong>Playback</strong> of files and NumPy arrays, blocking or through a persistent
      player with pause, seek, volume, queue and position.</li>
  <li><strong>Streaming decode</strong>: file playback fills a bounded ring incrementally
      instead of retaining the whole decoded track.</li>
  <li><strong>Decoding to arrays</strong> for analysis, one file at a time or in parallel,
      with optional resampling and mono conversion.</li>
  <li><strong>Recording</strong> from an input device to float32 arrays or straight to WAV;
      <code>record_to(..., streaming=True)</code> streams a take to disk with bounded memory.</li>
  <li><strong>Writing</strong> WAV in PCM16, PCM24 or float32; save a recorded take in one call
      or append chunks with <code>WavWriter</code>.</li>
  <li><strong>Editing and levels</strong> on float32 arrays: <code>trim</code>, <code>join</code>,
      <code>gain</code> (dB), <code>fade</code>, <code>normalize</code>, <code>peak</code> and
      <code>rms</code> — frame counts, new arrays, finite-input validation.</li>
  <li><strong>Metadata</strong> from the container header when complete, with decoding as a fallback.</li>
  <li><strong>CLI and agents</strong>: <code>soundrs info --json</code>,
      <code>soundrs convert</code>, <code>soundrs edit</code> (trim/gain/fade/normalize) and
      an MCP stdio server with <code>audio_info</code>, <code>convert</code> and
      <code>edit_audio</code>.</li>
  <li><strong>Typed</strong>: ships <code>sound_rs.pyi</code> and <code>py.typed</code>, so
      editors autocomplete every call.</li>
</ul>

<h2 id="what-it-does-not">What it does not do</h2>
<p>No multitrack mixing graph, effects chain, plugin system or compressed-format encoding.
Editing covers trim, join, gain, fade, normalize and peak/RMS levels on float32 arrays; if you
need a DAW-style graph, convolution or MP3 export, this is the wrong tool. If you need to
play, stream, load, record, edit and save WAV reliably, it is the right one. The
<a href="benchmarks.html">benchmark page</a> also says where it is slower than the
alternatives.</p>

<h2 id="next">Where to go next</h2>
<ul>
  <li><a href="install.html">Installation</a> — platforms, wheels, Linux audio libraries.</li>
  <li><a href="quickstart.html">Quickstart</a> — the things most code does.</li>
  <li><a href="cli.html">Command line</a> — <code>soundrs --help</code> without writing Python.</li>
  <li><a href="player.html">The player</a> — controls, seeking, lifecycle.</li>
  <li><a href="recording.html">Recording</a>, <a href="writing.html">writing WAV files</a> and
      <a href="editing.html">editing and levels</a>.</li>
  <li><a href="migration.html">Migrating from sounddevice, soundfile, pydub or playsound</a>.</li>
  <li><a href="api.html">API reference</a> — every function and method.</li>
</ul>
""",
)

page(
    "install.html",
    "Installation",
    "How to install sound_rs: wheels for Linux, Windows and macOS, Python versions, from-source builds, and the bundled Linux audio runtime.",
    """
<p class="kicker">01 · Start</p>
<h1>Installation</h1>
<p class="lead">One command. Wheels carry the decoders, so no ffmpeg or development headers
are needed.</p>

""" + code("""
pip install sound_rs
""", "bash") + """
<h2 id="requirements">Requirements</h2>
<ul>
  <li>Python 3.10 or newer, CPython.</li>
  <li>Linux x86_64 or aarch64, Linux x86_64 musl, Windows amd64, macOS arm64 or Intel — all ship wheels.</li>
  <li>NumPy for array playback, loading, writing and recording arrays:
      install with <code>pip install 'sound_rs[numpy]'</code>.</li>
</ul>

<table>
  <tr><th>Platform</th><th>Wheel tag</th><th>Python</th></tr>
  <tr><td>Linux x86_64</td><td class="num">cp310-abi3-manylinux_2_17_x86_64</td><td class="num">3.10+</td></tr>
  <tr><td>Linux aarch64</td><td class="num">cp310-abi3-manylinux_2_17_aarch64</td><td class="num">3.10+</td></tr>
  <tr><td>Linux x86_64 musl</td><td class="num">cp310-abi3-musllinux_1_2_x86_64</td><td class="num">3.10+</td></tr>
  <tr><td>Windows amd64</td><td class="num">cp310-abi3-win_amd64</td><td class="num">3.10+</td></tr>
  <tr><td>macOS arm64</td><td class="num">cp310-abi3-macosx_11_0_arm64</td><td class="num">3.10+</td></tr>
  <tr><td>macOS Intel</td><td class="num">cp310-abi3-macosx_10_12_x86_64</td><td class="num">3.10+</td></tr>
</table>

<p>The wheels use the stable ABI, so one file covers every Python from 3.10 up — the same
wheel installs on 3.10 through 3.14. Other musl architectures, PyPy and other architectures
fall back to the source distribution, which needs a Rust toolchain.</p>

<h2 id="from-source">From source</h2>
""" + code("""
git clone https://github.com/Neksand/sound_rs
cd sound_rs
pip install maturin
maturin develop --release
""", "bash") + """
<h2 id="linux-audio">Linux audio</h2>
<p>Playback uses ALSA through <code>cpal</code>. The Linux wheels bundle the ALSA runtime
library, so <code>import sound_rs</code>, decoding, metadata and <code>soundrs info</code>
work in a slim container without installing system packages. Playback still needs an output
device; with none, it raises <code>SoundRsError(code="device")</code>.</p>
<p>Source builds need the ALSA development headers:</p>
""" + code("""
sudo apt install libasound2-dev      # Debian / Ubuntu
sudo dnf install alsa-lib-devel      # Fedora
""", "bash") + note(
        "Alpine and musl",
        "An x86_64 musllinux wheel is published. Other musl architectures fall back to the "
        "source distribution, which needs Rust plus <code>alsa-lib-dev</code>. The wheel does "
        "not require a separate ALSA runtime install.",
    ) + """
<h2 id="check">Check it works</h2>
""" + code("""
import sound_rs

print(sound_rs.__version__)
print(sound_rs.list_devices())        # [(0, 'MacBook Pro Speakers', True), ...]
print(sound_rs.get_audio_info("song.mp3"))
""") + """
<p>From a terminal, <code>soundrs --help</code> prints the same check as a command, with the
documentation link. See <a href="cli.html">Command line</a>.</p>
<p>No sound, or an empty device list? See <a href="faq.html">Troubleshooting</a>.</p>
""",
)

page(
    "quickstart.html",
    "Quickstart",
    "Playback, arrays, metadata, decoding and editing recipes with sound_rs. Each one runs as written.",
    """
<p class="kicker">02 · Start</p>
<h1>Quickstart</h1>
<p class="lead">Recipes. Each one runs as written.</p>

<h2 id="play">Play a file</h2>
""" + code("""
import sound_rs

sound_rs.play_audio("music.mp3")
""") + """
<p><code>play_audio</code> blocks until the track ends and releases the GIL while it does, so
other Python threads keep running. It opens the output device for that one call.</p>

<h2 id="player">Play with controls</h2>
""" + code("""
import sound_rs

with sound_rs.Player() as player:
    player.play_file("music.flac")   # returns immediately
    player.volume = 0.6
    player.seek(30.0)                # jump to 0:30
    player.pause()
    player.resume()
    player.wait()                    # block until it ends
""") + """
<p>The player keeps the stream open, so starting the next track costs milliseconds instead of
reopening the device. Details in <a href="player.html">The player</a>.</p>

<h2 id="arrays">Play a NumPy array</h2>
""" + code("""
import numpy as np
import sound_rs

rate = 44100
t = np.arange(rate * 2) / rate
mono = (0.2 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)

sound_rs.play_array(mono, rate)                       # 1D, mono
sound_rs.play_array(np.stack([mono, mono]), rate)     # 2D, (channels, frames)
""") + warn(
        "2D arrays are channels first",
        "The shape is <code>(channels, frames)</code>, not <code>(frames, channels)</code>. "
        "Passing <code>(frames, 2)</code> silently plays the wrong thing — check the shape.",
    ) + """
<h2 id="inspect">Inspect a file</h2>
""" + code("""
sample_rate, channels, duration = sound_rs.get_audio_info("music.m4a")
print(sample_rate, channels, duration)   # 44100 2 213.4
""") + """
<p>This reads the container header — about 1 ms regardless of file length. It decodes one
packet only for AAC, whose container does not record the channel count.</p>

<h2 id="decode">Decode to NumPy</h2>
""" + code("""
import sound_rs

audio, rate = sound_rs.load("music.flac")   # float32, (frames, channels)
print(audio.shape, rate)
""") + warn(
        "This puts the whole file in RAM",
        "A 10-minute stereo FLAC becomes 211 MB. For playback use "
        "<code>Player.play_file</code>, which streams and stays under a few megabytes.",
    ) + """
<h2 id="batch">Decode many files</h2>
""" + code("""
import sound_rs

clips = sound_rs.load_many(["a.flac", "b.flac", "c.flac"])   # all cores, GIL released
for audio, rate in clips:
    print(audio.shape, rate)
""") + """
<h2 id="devices">Choose a device</h2>
""" + code("""
import sound_rs

for index, name, is_default in sound_rs.list_devices():
    print(("*" if is_default else " "), index, name)

sound_rs.play_audio("music.mp3", device="MacBook Pro Speakers")
""") + """
<h2 id="edit">Trim, fade and normalize</h2>
""" + code("""
import sound_rs

audio, rate = sound_rs.load("music.flac")               # float32 (frames, channels)
clip = sound_rs.trim(audio, int(10 * rate), int(30 * rate))   # frames, not seconds
clip = sound_rs.fade(clip, int(0.5 * rate), int(2 * rate))    # fade in / out
clip = sound_rs.normalize(clip, 0.9)                     # peak to 0.9 full scale
print(sound_rs.peak(clip), sound_rs.rms(clip))           # level analysis
sound_rs.write("clip.wav", clip, rate, subtype="pcm24")
""") + """
<p>Editing helpers take and return float32 arrays, use frame counts, and never modify
their inputs. <a href="editing.html">Editing and levels</a> covers join, gain in dB, empty
inputs and validation.</p>
<p>Continue with <a href="player.html">The player</a>.</p>
""",
)

page(
    "player.html",
    "The player",
    "The sound_rs Player: one stream kept open, playback, pause, resume, stop, seeking, thread ownership and source lifecycle.",
    """
<p class="kicker">04 · Guides</p>
<h1>The player</h1>
<p class="lead"><code>Player</code> owns one output stream for its whole lifetime. Every
method below acts on that stream, so starting a track never reopens the device.</p>

""" + code("""
import sound_rs

player = sound_rs.Player()                 # opens the default device
player.play_file("first.flac")             # returns immediately
player.wait()

player.play_file("second.mp3")             # reuses the open device
player.stop()
del player                                 # closes the stream
""") + note(
        "Use it as a context manager",
        "<code>with sound_rs.Player() as player:</code> stops playback and joins the decoder "
        "on exit, including when an exception is raised. The output stream remains open "
        "until the player object is destroyed; a bound variable can keep it alive after the block.",
    ) + """
<h2 id="lifecycle">Lifecycle</h2>
<table>
  <tr><th>State</th><th>What it means</th><th>Leaves it</th></tr>
  <tr><td class="num">idle</td><td>Stream open, nothing loaded</td><td><code>play_file</code>, <code>play_array</code></td></tr>
  <tr><td class="num">playing</td><td>Callback writes audio</td><td><code>pause</code>, <code>stop</code>, end of source</td></tr>
  <tr><td class="num">paused</td><td>Callback writes silence, position frozen</td><td><code>resume</code>, <code>stop</code></td></tr>
  <tr><td class="num">finished</td><td>Source exhausted, stream still open</td><td>Start another source; a retained file/array can resume, a finished feed must restart</td></tr>
</table>

<h2 id="controls">Controls</h2>
<table>
  <tr><th>Call</th><th>Effect</th></tr>
  <tr><td class="num">play_file(path)</td><td>Streams a file from disk. Returns immediately.</td></tr>
  <tr><td class="num">play_array(arr, rate)</td><td>Plays an in-memory array; resampled to the device once, up front.</td></tr>
  <tr><td class="num">pause()</td><td>Stops producing sound and freezes <code>position</code>.</td></tr>
  <tr><td class="num">resume()</td><td>Continues an active source or replays a retained finished file/array. A stopped source or finished feed must restart.</td></tr>
  <tr><td class="num">stop()</td><td>Clears the source and queue, resets position, keeps the device stream open.</td></tr>
  <tr><td class="num">seek(seconds)</td><td>Jumps; works while paused.</td></tr>
  <tr><td class="num">wait()</td><td>Waits for completion/drain, or returns when paused/stopped (GIL released).</td></tr>
  <tr><td class="num">del player</td><td>Releases this reference; destroying the object stops the decoder and closes the stream.</td></tr>
</table>

<h2 id="seek">Seeking</h2>
<p>Seeking uses packet timestamps and drops decoded frames before the requested position.
The source must be a file or an array, and the time finite; paused seeks preserve pause intent.
Codec/container support determines positioning accuracy and seek cost.</p>
<p>Seeking preserves pause and queued files. Non-finite positions raise
<code>SoundRsError(code="usage")</code>; a fed stream or stopped player cannot seek.
After natural file completion, seek or resume restarts the current file, including the last
file reached through a queue.</p>
""" + code("""
player.play_file("track.flac")
player.seek(90.5)          # 1:30.5
player.wait()
print(player.position)     # ~ track length, not the seek offset
""") + note(
        "Seeking past the end",
        "Requests beyond the track are clamped to the last frame. <code>position</code> keeps "
        "counting from the seek target, so <code>duration</code> and <code>position</code> stay "
        "in the same units.",
    ) + """
<h2 id="volume">Volume</h2>
<p>Applied in the callback, so it changes instantly and does not touch the decoded data.
Range is 0 to 4; values outside are clamped. Volume 1.0 is unity.</p>
""" + code("""
player.volume = 0.25       # quiet
player.volume = 1.0        # unity
""") + """
<h2 id="position">Position and duration</h2>
<p>Both are seconds, read from the audio clock, not from wall time. For files the duration
comes from the container header and is available right after <code>play_file</code>. For
arrays it is the array length divided by the sample rate.</p>
""" + code("""
player.play_file("track.mp3")
print(player.duration)     # 213.4
print(player.position)     # 0.0
print(player.is_playing)   # True
""") + """
<h2 id="queue">Queue</h2>
<p><code>enqueue</code> requires an active file source started with <code>play_file</code>;
array/feed modes reject it. When the current file ends, the decoder opens the next and continues
on the same stream. Rate and channel count may differ between tracks. Pausing preserves the queue.</p>
""" + code("""
with sound_rs.Player() as player:
    player.play_file("first.flac")
    player.enqueue("second.mp3")
    player.enqueue("third.wav")
    print(player.queue)        # ['second.mp3', 'third.wav']
    player.wait()              # plays all three
""") + """
<h2 id="feed">Pushing audio from Python</h2>
<p>For synthesis or a network stream, feed samples instead of a file. <code>feed</code> blocks
while the buffer is full, so a fast producer cannot exhaust memory. If the buffer cannot drain
for five seconds — a paused player, for example — it raises
<code>SoundRsError</code> with <code>code="stalled"</code> instead of hanging.</p>
<p>The timeout measures consecutive time without ring progress, not the duration of a
<code>feed()</code> call. Long healthy feeds are supported. Closing an empty feed completes
cleanly; <code>wait()</code> includes the final output drain. <code>end_feed()</code> also waits
for ring space while it flushes the resampler tail, so resume a paused player first.
<code>end_feed()</code> requires a fed source; after a finished feed, call
<code>begin_feed()</code> to start another.</p>
""" + code("""
import numpy as np
import sound_rs

player = sound_rs.Player()
player.begin_feed(48000)
for _ in range(100):
    block = (0.2 * np.sin(np.arange(4800) * 0.057)).astype(np.float32)
    player.feed(block)         # returns when the buffer has room
player.end_feed()
player.wait()
""") + note(
        "Feed at the device rate to avoid conversion",
        "Non-device rates are resampled with retained filter state across blocks. Query "
        "<code>player.sample_rate</code> for the device rate.",
    ) + """
<h2 id="threading">Threading and the GIL</h2>
<p>File decoding runs on a Rust worker. Playback waits and feed backpressure release the GIL,
so other Python threads can run. Array conversion/resampling, metadata queries, player shutdown joins and device
setup/teardown can still hold it. Calling <code>wait()</code> on an event-loop thread still
blocks that loop until playback completes.</p>
<p>Create, use and destroy each <code>Player</code> or <code>Recorder</code> on the same
thread. Even sequential use from a different thread is invalid. Separate threads may own
separate instances; a worker may call <code>sound_rs.play_audio</code> because that function
creates and disposes its own player there.</p>

<h2 id="devices">Device selection</h2>
""" + code("""
import sound_rs

print(sound_rs.list_devices())
player = sound_rs.Player(device="MacBook Pro Speakers")
print(player.device, player.sample_rate, player.channels)
""") + """
<p>The device is opened once, at construction. A backend failure is signaled atomically and
reported as <code>SoundRsError(code="device")</code>; create a new Player to reopen it.
The two-second no-progress watchdog separately reports <code>stalled</code>. This is fault reporting,
not automatic reconnection. The output callback never waits for its state mutex: contention
produces silence for that callback, so hard real-time or zero-underrun behavior is not promised.
Physical disconnect behavior still needs device testing on each platform.</p>
""",
)

page(
    "streaming.html",
    "Streaming and memory",
    "How bounded playback buffers differ from whole-file decoding, what historical memory measurements show, and when to use load().",
    """
<p class="kicker">05 · Guides</p>
<h1>Streaming and memory</h1>
<p class="lead"><code>play_file</code> decodes incrementally. A decoder thread fills a one-second
ring buffer, and the audio callback drains it. The ring size is independent of file length;
container, decoder, resampler and process memory are additional.</p>

<h2 id="how">How it works</h2>
<p>When the sample rate changes, the resampler removes its filter delay and drains the
filter tail at EOF. The output contains exactly <code>ceil(input_frames * output_rate /
input_rate)</code> frames, including tracks shorter than a processing block. Seeking resets
the filter and frame counters. The same streaming resampler retains state across
<code>feed()</code> blocks, and <code>end_feed()</code> flushes the tail, so a non-device feed
rate stays continuous.</p>
<ol>
  <li>The decoder thread reads a packet, decodes it to float32, converts the channel count
      and resamples to the device rate.</li>
  <li>The result goes into a ring buffer sized for one second of device audio.</li>
  <li>The audio callback pops samples from that buffer. When it is empty, the callback
      writes silence and keeps the stream alive.</li>
  <li>Seeking replaces the ring buffer and repositions the decoder; the old audio that was
      still queued is discarded and does not count towards the new position.</li>
</ol>
<p>Playback can start before the full file is decoded. Startup still depends on device setup,
container probing and any resampler buffering.</p>

<h2 id="numbers">Numbers</h2>
<p>Historical 0.3.0 measurements: ten-minute stereo FLAC, 44.1 kHz, measured with
<code>bench/run.py</code> on an Apple M5 Pro. These are not current hardware guarantees:</p>
<table>
  <tr><th></th><th class="num">sound_rs</th><th class="num">soundfile + sounddevice</th></tr>
  <tr><td>Time to first sound</td><td class="num"><strong>11.3 ms</strong></td><td class="num">302 ms</td></tr>
  <tr><td>Peak RSS</td><td class="num"><strong>43 MB</strong></td><td class="num">256 MB</td></tr>
</table>
<p>The competitor number is not a flaw in those libraries: their API takes an array, so the
file has to be decoded before playback can start. Streaming is a different design.</p>

<h2 id="choose">play_file or load?</h2>
<table>
  <tr><th>You want</th><th>Use</th><th>Memory</th></tr>
  <tr><td>Play a file</td><td class="num">Player.play_file</td><td>~1 s ring plus decoder/filter overhead</td></tr>
  <tr><td>Analyse the samples</td><td class="num">load</td><td>whole file as float32</td></tr>
  <tr><td>Play an array you already have</td><td class="num">play_array</td><td>copied audio plus conversion temporaries</td></tr>
  <tr><td>Play a file, need the samples too</td><td class="num">load, then play_array</td><td>whole file</td></tr>
</table>
<p>Ten minutes of 44.1 kHz stereo float32 is about 212 MB of sample payload. Decoding and
resampling can need additional temporary buffers.</p>

""" + code("""
import sound_rs

# streaming: bounded playback ring, incremental decode
with sound_rs.Player() as player:
    player.play_file("lecture-2h.m4a")
    player.wait()

# analysis: everything in RAM, decoded in parallel with other files
clips = sound_rs.load_many(["a.flac", "b.flac"])
""") + """
<h2 id="caveats">Caveats</h2>
<ul>
  <li><code>duration</code> for a streamed file comes from the header; a VBR MP3 without a
      frame count reports <code>None</code> until the decoder reaches the end.</li>
  <li>Seeking uses container indexes and trims decoded packets to the requested position.
      Accuracy and cost depend on the codec/container; an unindexed stream may require walking forward.</li>
  <li><code>load</code> retains its decoded result (or requested window), and
      <code>load_many</code> retains every result in the batch.</li>
</ul>
""",
)

page(
    "formats.html",
    "Formats and gapless",
    "Which formats and bit depths sound_rs decodes, how encoder delay and padding are trimmed, and how MP3 alignment now compares with libsndfile.",
    """
<p class="kicker">06 · Guides</p>
<h1>Formats and gapless</h1>
<p class="lead">Built-in WAV, FLAC, MP3, Ogg/Vorbis, AAC-in-MP4, Opus, ALAC, AIFF and CAF
decoding, with encoder-delay trimming where metadata is available.</p>

<h2 id="supported">Supported formats</h2>
<table>
  <tr><th>Format</th><th>Extensions</th><th>Decoder</th><th>Notes</th></tr>
  <tr><td>WAV</td><td class="num">.wav</td><td>symphonia</td><td>PCM, including tested 24-bit and multichannel files</td></tr>
  <tr><td>FLAC</td><td class="num">.flac</td><td>symphonia</td><td>Lossless decode; supported codec layouts/rates</td></tr>
  <tr><td>MP3</td><td class="num">.mp3</td><td>symphonia</td><td>One decoder path for full-file, bytes, windows and streaming</td></tr>
  <tr><td>OGG Vorbis</td><td class="num">.ogg</td><td>symphonia</td><td>—</td></tr>
  <tr><td>AAC in MP4</td><td class="num">.m4a, .mp4</td><td>symphonia</td><td>priming read from the edit list</td></tr>
  <tr><td>ALAC in M4A</td><td class="num">.m4a, .mp4</td><td>symphonia</td><td>Lossless; gapless where the container declares it</td></tr>
  <tr><td>AIFF</td><td class="num">.aiff</td><td>symphonia</td><td>PCM</td></tr>
  <tr><td>CAF</td><td class="num">.caf</td><td>symphonia</td><td>PCM</td></tr>
  <tr><td>Opus in Ogg</td><td class="num">.opus, .ogg</td><td>symphonia-opus</td><td>48 kHz, 1–8 channels; Ogg pre-skip trimmed</td></tr>
  <tr><td>Opus in WebM</td><td class="num">.webm, .mkv</td><td>symphonia-opus</td><td>48 kHz, 1–8 channels; one packet of tail padding may remain</td></tr>
</table>
<p>There is no extension allowlist. Probing recognizes containers; a successful probe does
not prove that every codec or packet inside is supported. Raw AAC and other containers need
dedicated validation before relying on them.</p>

<h2 id="gapless">Gapless</h2>
<p>Lossy encoders add silence at both ends — a few thousand samples that are not part of the
recording. Left in, every track gains a click of silence and offsets by a millisecond or two.
sound_rs trims them:</p>
<ul>
  <li><strong>MP3 and OGG</strong> declare the delay and padding in the container.</li>
  <li><strong>AAC in MP4</strong> records the priming in an edit list that symphonia parses
      but does not expose, so the library reads the <code>elst</code> box itself.</li>
  <li><strong>Opus in Ogg</strong> trims the pre-skip from <code>OpusHead</code>. WebM/MKV
      does not expose the final packet padding, so the WebM path can retain up to one Opus
      packet (about 13.5 ms at 48 kHz) of tail audio.</li>
</ul>
<p>Historical comparison: a 60-second AAC file decoded to 2 646 016 frames and agreed with
ffmpeg to 8·10⁻⁸. AAC can retain less than one codec frame of tail padding; these measurements
do not guarantee exact alignment for every file.</p>

""" + code("""
import sound_rs, soundfile

ours, _ = sound_rs.load("track.flac")
theirs, _ = soundfile.read("track.flac", dtype="float32")
print(ours.shape == theirs.shape, abs(ours - theirs).max())   # (True, 0.0)
""") + note(
        "One MP3 decoder",
        "Full-file, bytes, windowed and streamed MP3 all use Symphonia. On the tested fixture "
        "the decoded PCM aligns with ffmpeg at lag 0; the old 47-sample offset from the "
        "minimp3 path is gone.",
    ) + """
<h2 id="depth">Bit depth</h2>
<p>Everything is converted to float32 on decode. 24-bit files keep their resolution; there is
no silent truncation to 16-bit anywhere in the path. On output the device decides the sample
format — f32, f64, i16, i32, u8 or u16 — and conversion happens in the callback.</p>

<h2 id="errors">When a file will not open</h2>
<p>Library failures raise <code>sound_rs.SoundRsError</code>, a <code>RuntimeError</code>
subclass. Python argument conversion can instead raise <code>TypeError</code> or
<code>OverflowError</code>.</p>
""" + code("""
import sound_rs

try:
    sound_rs.play_audio("broken.mp3")
except sound_rs.SoundRsError as error:
    print(error)   # Unsupported or corrupt audio file 'broken.mp3': ...
""") + """
<p>Decoder errors normally fail the call. Unexpected end-of-file can return a decodable
prefix, so a successful decode is not strict proof that the source file was complete.</p>

<h2 id="probe">Checking without decoding</h2>
""" + code("""
import sound_rs

sound_rs.is_supported_format("maybe.mp3")   # True / False, header only
sound_rs.get_audio_info("maybe.mp3")        # (rate, channels, seconds)
""") + """
<p><code>is_supported_format</code> probes without decoding. <code>get_audio_info</code>
uses complete header metadata when available, decodes a packet to discover missing format
details, or decodes the file to determine an unknown duration. Its cost can grow with file length.</p>
""",
)

page(
    "numpy.html",
    "NumPy and arrays",
    "Array shapes, dtype rules, playing and decoding arrays with sound_rs, batch decoding, and the mistakes that cost the most time.",
    """
<p class="kicker">07 · Guides</p>
<h1>NumPy and arrays</h1>
<p class="lead">Two directions: arrays in for playback, arrays out for analysis. Both use
float32 samples in the range −1.0 to 1.0.</p>

<h2 id="shape">Shapes</h2>
<table>
  <tr><th>Call</th><th>Shape</th><th>Meaning</th></tr>
  <tr><td class="num">play_array(mono, rate)</td><td class="num">(frames,)</td><td>1D, one channel</td></tr>
  <tr><td class="num">play_array(stereo, rate)</td><td class="num">(2, frames)</td><td>2D, channel first</td></tr>
  <tr><td class="num">load(path)</td><td class="num">(frames, channels)</td><td>2D, frames first</td></tr>
</table>
""" + warn(
        "The two directions have opposite layouts",
        "<code>play_array</code> takes <code>(channels, frames)</code> because that is how a "
        "matrix of channels is usually built; <code>load</code> returns "
        "<code>(frames, channels)</code> so <code>audio[i]</code> is one frame and "
        "<code>audio[:, 0]</code> is the left channel. Round-tripping needs a transpose: "
        "<code>sound_rs.play_array(audio.T, rate)</code>.",
    ) + """
<h2 id="play">Playing arrays</h2>
""" + code("""
import numpy as np
import sound_rs

rate = 48000
seconds = 3
t = np.arange(rate * seconds) / rate

left = (0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
right = (0.2 * np.sin(2 * np.pi * 330 * t)).astype(np.float32)

sound_rs.play_array(np.stack([left, right]), rate)
""") + """
<p>The array is converted to the device layout once, before playback starts: channel folding,
then one FFT resample if the rates differ. Playing a 48 kHz array on a 44.1 kHz device costs a
few milliseconds and sounds correct — a naive nearest-neighbour resampler would alias.</p>

<h2 id="load">Decoding to arrays</h2>
""" + code("""
import sound_rs

audio, rate = sound_rs.load("track.mp3")
print(audio.shape, audio.dtype, rate)        # (9437184, 2) float32 44100
print(audio[:, 0].max())                     # peak of the left channel
""") + """
<p><code>load</code> returns the whole file. Ten minutes of stereo float32 is 211 MB, so for
long files prefer streaming playback or decode one channel at a time from your own pipeline.</p>

<h2 id="batch">Batch decoding</h2>
""" + code("""
import glob
import sound_rs

paths = sorted(glob.glob("dataset/*.flac"))
clips = sound_rs.load_many(paths)             # uses every core
print(len(clips), clips[0][0].shape)
""") + note(
        "Threads",
        "<code>load_many(paths, threads=2)</code> limits the pool. The default is one worker "
        "per core. Ordering matches the input list, and the first failing file raises.",
    ) + """
<h2 id="pitfalls">Pitfalls</h2>
<ul>
  <li><strong>float64 arrays are rejected.</strong> NumPy's <code>np.sin</code> returns
      float64; cast with <code>.astype(np.float32)</code> or use <code>dtype=np.float32</code>.</li>
  <li><strong>Integer arrays are rejected.</strong> Convert to float32 and scale to −1…1
      yourself; the library will not guess whether your int16 is scaled.</li>
  <li><strong>Non-contiguous arrays are copied.</strong> A slice like <code>audio[::2]</code>
      still works, but you pay for the copy.</li>
  <li><strong><code>play_array</code> copies the data.</strong> The stream callback needs an
      owned buffer; that is one copy of the track, not two.</li>
</ul>
""",
)

page(
    "migration.html",
    "Migrating from sounddevice, soundfile, pydub or playsound",
    "sound_rs alternatives: equivalent code for sounddevice, soundfile, pydub and playsound, plus what changes when there is no ffmpeg and no array requirement.",
    """
<p class="kicker">08 · Guides</p>
<h1>Coming from another library</h1>
<p class="lead">Most Python audio code is three lines. Here is what those three lines become
when you move from sounddevice, soundfile, pydub or playsound to sound_rs.</p>

<h2 id="sounddevice">From sounddevice</h2>
""" + code("""
# before
import sounddevice as sd
import soundfile as sf

data, rate = sf.read("track.flac")
sd.play(data, rate)
sd.wait()

# after
import sound_rs

sound_rs.play_audio("track.flac")
""") + """
<p>You lose the array, which you did not need for playback, and gain no ffmpeg and no
per-call device setup. If you do need the samples, <code>sound_rs.load</code> returns them in
the same shape as <code>sf.read</code>.</p>
<p>For a persistent stream with pause and seek, <code>sounddevice</code> needs an
<code>OutputStream</code> plus a callback queue; <code>sound_rs.Player</code> is that in one
object.</p>

<h2 id="soundfile">From soundfile</h2>
""" + code("""
# before
import soundfile as sf
data, rate = sf.read("track.m4a", dtype="float32")

# after
import sound_rs
data, rate = sound_rs.load("track.m4a")
""") + note(
        "AAC and M4A",
        "libsndfile cannot read MP4/AAC. That is the case where this swap is not optional.",
    ) + """
<h2 id="pydub">From pydub</h2>
""" + code("""
# before — needs an ffmpeg binary on PATH
from pydub import AudioSegment
from pydub.playback import play

segment = AudioSegment.from_file("track.mp3")
play(segment)

# after
import sound_rs

sound_rs.play_audio("track.mp3")
""") + """
<p>No subprocess, no temporary WAV, no ffmpeg install step for your users. Note that pydub's
last release is 0.25.1 (March 2021), and it imports the removed <code>audioop</code> module
on Python 3.13 unless you also install <code>audioop-lts</code>. sound_rs covers frame-first
trim, join, gain in dB, fade, normalize and peak/RMS levels; the trade is no multitrack
mixing/effects chain and no compressed-format export. Converting to WAV is
<code>sound_rs.load()</code> followed by <code>sound_rs.write()</code>, or
<code>soundrs convert in out.wav</code>.</p>

<h2 id="playsound">From playsound / simpleaudio</h2>
""" + code("""
# before — one shot, no controls, format support varies by platform
from playsound import playsound

playsound("track.mp3")

# after
import sound_rs

sound_rs.play_audio("track.mp3")
""") + """
<p>The wheel includes the same decoder families on each supported platform. The playback
wait releases the GIL; device setup and teardown still depend on the backend.</p>

<h2 id="tradeoffs">What you gain, what you give up</h2>
<table class="compare">
  <tr><th></th><th>sound_rs</th><th>soundfile + sounddevice</th><th>pydub</th><th>playsound / playsound3</th></tr>
  <tr><td>Formats</td><td>WAV, FLAC, MP3, OGG, M4A/AAC/ALAC, Opus, AIFF, CAF</td><td>WAV, FLAC, MP3, OGG; no AAC</td><td>anything ffmpeg reads</td><td>varies by OS backend</td></tr>
  <tr><td>External tools</td><td>none</td><td>libsndfile + PortAudio</td><td>ffmpeg binary</td><td>OS backend</td></tr>
  <tr><td>Playback without loading</td><td>yes</td><td>no</td><td>no</td><td>yes (one-shot only)</td></tr>
  <tr><td>Seek, pause, position</td><td>yes</td><td>custom stream code</td><td>no</td><td>no</td></tr>
  <tr><td>Recording</td><td>yes</td><td>yes</td><td>no</td><td>no</td></tr>
  <tr><td>Editing (trim, join, gain, fade, normalize, levels)</td><td>yes</td><td>no</td><td>yes</td><td>no</td></tr>
  <tr><td>Mixing, effects, compressed export</td><td>no</td><td>no</td><td>yes (ffmpeg)</td><td>no</td></tr>
  <tr><td>Platforms</td><td>3, wheels</td><td>many, wheels</td><td>any with ffmpeg</td><td>varies</td></tr>
</table>
<p>Still using one of them? The <a href="faq.html#play-mp3">FAQ</a> covers the
"play MP3 without ffmpeg" and "pydub replacement" questions in one place.</p>
""",
)

page(
    "api.html",
    "API reference",
    "Every function and method in sound_rs: signatures, arguments, return values, exceptions and a runnable example.",
    """
<p class="kicker">09 · Reference</p>
<h1>API reference</h1>
<p class="lead">Functions for files and arrays, plus persistent <code>Player</code> and
<code>Recorder</code> classes. Library failures use <code>sound_rs.SoundRsError</code>;
Python argument conversion can raise <code>TypeError</code> or <code>OverflowError</code>.
Every file-path argument accepts <code>str</code> or <code>os.PathLike[str]</code>, such as
<code>pathlib.Path</code>; non-UTF-8 path bytes raise <code>SoundRsError(code="usage")</code>.</p>

<h2 id="module">Module</h2>
<p><code class="num">sound_rs.__version__</code> — the installed version as a string, for example
<code class="num">"0.2.1"</code>.</p>
<p><code>class sound_rs.SoundRsError(RuntimeError)</code> — library failures carry a stable
<code>.code</code>; see <a href="guarantees.html#errors">error codes</a>.</p>

<h2 id="play-audio">play_audio</h2>
""" + code("""
sound_rs.play_audio(file_path: str | os.PathLike[str], device: str | None = None) -> None
""") + """
<p>Plays a file and blocks until it ends, releasing the GIL while waiting for playback.
Opens the output device for this call; startup cost depends on the backend and device.
Use <a href="#player">Player</a> for repeated playback.</p>
<ul>
  <li><code>file_path</code> — a file with a supported container and codec.</li>
  <li><code>device</code> — exact device name from <code>list_devices()</code>; the default
      device when omitted.</li>
</ul>
<p>Raises <code>SoundRsError</code> for an unreadable file, a missing device, or a device that
disconnects mid-playback.</p>
""" + code("""
import sound_rs

sound_rs.play_audio("music.flac")
sound_rs.play_audio("music.flac", device="MacBook Pro Speakers")
""") + """
<h2 id="is-supported-format">is_supported_format</h2>
""" + code("""
sound_rs.is_supported_format(file_path: str | os.PathLike[str]) -> bool
""") + """
<p>Probes the container header. Does not decode or verify codec support and packet integrity.
A missing or unrecognized file returns <code>False</code>. Probe time depends on the container
and storage.</p>

<h2 id="get-audio-info">get_audio_info</h2>
""" + code("""
sound_rs.get_audio_info(file_path: str | os.PathLike[str]) -> tuple[int, int, float]
""") + """
<p>Returns <code>(sample_rate, channels, duration_seconds)</code>. Uses the header when complete;
missing rate or channel information can require decoding a packet.</p>
<p>If the header has no frame count, the file is decoded to measure duration. The returned
duration is a number; this function does not return <code>None</code>.</p>

<h2 id="probe">probe</h2>
""" + code("""
sound_rs.probe(file_path: str | os.PathLike[str]) -> dict[str, object]
""") + """
<p>Returns metadata without decoding the whole file: <code>file</code>,
<code>sample_rate</code>, <code>channels</code>, <code>duration_seconds</code>,
<code>frames</code>, <code>codec</code> and <code>bit_depth</code>. Fields the container does
not provide are <code>None</code>; missing rate/channel information can require one packet.
This is the agent-friendly alternative to the <code>get_audio_info</code> tuple.</p>
""" + code("""
info = sound_rs.probe("voice.m4a")
print(info["sample_rate"], info["channels"], info["codec"])
""") + """
<h2 id="load">load</h2>
""" + code("""
sound_rs.load(file_path: str | os.PathLike[str], sample_rate: int | None = None,
              mono: bool = False, offset: float = 0.0,
              duration: float | None = None) -> tuple[numpy.ndarray, int]
""") + """
<p>Decodes to float32 with shape <code>(frames, channels)</code>, returning the array and rate.
Optional <code>sample_rate</code> resamples, <code>mono</code> folds channels, and
<code>offset</code>/<code>duration</code> select a window in seconds. Times must be finite and
non-negative; a requested rate must be positive. Requires NumPy. Memory includes the returned
audio plus decoder and conversion/resampling temporaries.</p>
<p>Raises <code>SoundRsError</code> for an unreadable file or when the build has no NumPy
support.</p>
<p><code>offset</code> and <code>duration</code> are finite, non-negative seconds.
<code>duration=0</code> and an <code>offset</code> at or past the end both return an empty
<code>(0, channels)</code> array (after optional channel folding/resampling), not an error or a
stale frame. A valid zero-frame WAV written by <code>write</code> loads back as
<code>(0, channels)</code>. A requested <code>sample_rate</code> must be positive; invalid
options raise <code>SoundRsError(code="usage")</code> before file access.
<code>mono=True</code> averages channels before resampling.</p>

<h2 id="load-many">load_many</h2>
""" + code("""
sound_rs.load_many(paths: Sequence[str | os.PathLike[str]], threads: int | None = None,
                   sample_rate: int | None = None, mono: bool = False,
                   on_error: str = "raise")
    -> list[tuple[numpy.ndarray, int] | None]
""") + """
<p>Decodes in parallel with a Rayon pool, releasing the GIL. Order matches <code>paths</code>.
Pass a sequence of paths: a bare path string raises a clear <code>TypeError</code> instead of
being iterated into characters. <code>threads=None</code> or <code>threads=0</code> uses the
automatic worker count and the shared pool; a single path skips pool setup. With
<code>on_error="raise"</code> the first failure in input order raises; with
<code>on_error="skip"</code> that slot is <code>None</code> and the rest of the batch still
decodes. Any other value raises <code>SoundRsError(code="usage")</code> before decoding. A
requested sample rate must be positive, including for an empty batch. Optional rate and mono
conversion apply to every file; the whole batch is retained in memory.</p>
""" + code("""
clips = sound_rs.load_many(["a.flac", "b.flac"], threads=2, on_error="skip")
good = [clip for clip in clips if clip is not None]
""") + """
<h2 id="play-array">play_array</h2>
""" + code("""
sound_rs.play_array(array: numpy.ndarray, sample_rate: int, layout: str = "channels") -> None
""") + """
<p>Plays a float32 array: <code>(frames,)</code> for mono or, by default,
<code>(channels, frames)</code> for multichannel. Pass <code>layout="frames"</code> for
<code>(frames, channels)</code> — the layout <code>load</code> returns. Converts to the device
layout and resamples if the rate differs, then blocks until playback ends.</p>
<p>Raises <code>TypeError</code> for an unsupported dtype/dimensionality,
<code>SoundRsError(code="usage")</code> for invalid rates, channel counts or non-finite
samples, and <code>SoundRsError(code="device")</code> for device failures.</p>

<h2 id="play-sine-wave">play_sine_wave</h2>
""" + code("""
sound_rs.play_sine_wave(frequency: float, duration: float, sample_rate: int) -> None
""") + """
<p>Generates a mono sine tone at half scale and plays it. Useful for checking that audio
output works at all. Frequency and duration must be finite and non-negative, and the sample
rate positive; invalid values raise <code>SoundRsError(code="usage")</code> before a device opens.</p>
""" + code("""
sound_rs.play_sine_wave(440.0, 1.0, 44100)
""") + """
<h2 id="cli">cli</h2>
""" + code("""
sound_rs.cli() -> int
""") + """
<p>Entry point for the <code>soundrs</code> console script; reads <code>sys.argv</code> and
returns an exit code. You do not call it from Python — see
<a href="cli.html">Command line</a>.</p>

<h2 id="write">write</h2>
""" + code("""
sound_rs.write(file_path: str | os.PathLike[str], audio, sample_rate: int,
               subtype: str = "pcm16") -> None
""") + """
<p>Writes float32 audio to a WAV file. The array is <code>(frames,)</code> for mono or
<code>(frames, channels)</code> — the same layout <code>load</code> returns, so
<code>sound_rs.write(path, *sound_rs.load(src))</code> round-trips. Samples outside −1…1 are
clipped. Subtypes: <code>pcm16</code>, <code>pcm24</code>, <code>float32</code>. Samples must
be finite and the rate positive. See <a href="writing.html">Writing WAV files</a> for memory
and RIFF limits.</p>
<p>Writes <code>.wav</code>, <code>.flac</code> or <code>.aiff</code>/<code>.aif</code>/<code>.aifc</code>
(chosen by file extension; pure Rust, no ffmpeg or libsndfile). Subtypes: <code>pcm16</code>,
<code>pcm24</code>, <code>float32</code> (FLAC is integer lossless: <code>pcm16</code>/<code>pcm24</code>).
Any other extension raises <code>SoundRsError</code> with <code>code="usage"</code>. Returns nothing.</p>
<p>The sample rate and channel count must be positive and fit the container header. NaN and
infinity, incomplete frames, and files too large for the container are rejected with
<code>code="usage"</code> before opening the destination. A file-write failure has
<code>code="io"</code>. Encoding and disk I/O release the GIL after copying the array.
Read-only and strided float32 arrays are accepted; float64 remains a <code>TypeError</code>.</p>
""" + code("""
audio, rate = sound_rs.load("take.flac")
sound_rs.write("take.wav", audio, rate, subtype="pcm24")
sound_rs.write("archive.flac", audio, rate, subtype="pcm24")
sound_rs.write("master.aiff", audio, rate, subtype="float32")
""") + """
<h2 id="wavwriter">WavWriter</h2>
""" + code("""
sound_rs.WavWriter(path, sample_rate: int, channels: int, subtype: str = "pcm16")
""") + """
<p>Incremental WAV writer with bounded memory. It creates <code>path</code> (must end in
<code>.wav</code>), writes a placeholder header, appends complete chunks and rewrites the
final RIFF/data sizes on <code>close()</code>. Each <code>write(audio)</code> takes a 1D mono
array (only when the writer has 1 channel) or a 2D <code>(frames, channels)</code> float32
array matching the writer's channel count; shape, finite samples and the classic RIFF size
limit are validated before writing. <code>close()</code> is idempotent; writing after close
raises <code>usage</code>; I/O failures use <code>io</code>.</p>
<table>
  <tr><th>Member</th><th>Returns</th><th>Notes</th></tr>
  <tr><td class="num">path</td><td>str</td><td>Destination path</td></tr>
  <tr><td class="num">sample_rate / channels</td><td>int</td><td>Layout fixed at open</td></tr>
  <tr><td class="num">subtype</td><td>str</td><td><code>pcm16</code>, <code>pcm24</code> or <code>float32</code></td></tr>
  <tr><td class="num">frames</td><td>int</td><td>Frames appended so far</td></tr>
  <tr><td class="num">closed</td><td>bool</td><td>True after <code>close()</code> or context exit</td></tr>
  <tr><td class="num">write(audio)</td><td>None</td><td>Append complete frames</td></tr>
  <tr><td class="num">close()</td><td>None</td><td>Write padding and final header sizes</td></tr>
</table>
<p>Use <code>with sound_rs.WavWriter(...) as w:</code>; leaving the block finalizes the file
even if the body raises. A best-effort header finalization also runs when the object is
dropped without <code>close()</code>. A crash/kill before finalization leaves an incomplete
file; write to a temporary path and rename yourself if atomic replacement matters.
<code>WavWriter</code> does not encode compressed formats.</p>
""" + code("""
import numpy as np
import sound_rs

with sound_rs.WavWriter("long.wav", 48000, 2, "pcm24") as writer:
    for block in blocks:                    # (frames, 2) float32 each
        writer.write(block)
    print(writer.frames)
""") + """
<h2 id="write-bytes">write_bytes</h2>
""" + code("""
sound_rs.write_bytes(
    audio,
    sample_rate: int,
    subtype: str = "pcm16",
    format: str = "wav",
) -> bytes
""") + """
<p>Encodes the same <code>(frames,)</code> or <code>(frames, channels)</code> float32 input as
<a href="#write">write</a> and returns the complete file as <code>bytes</code> in
<code>wav</code>, <code>flac</code> or <code>aiff</code> format. Nothing is written to disk.
Validation and error codes match <code>write</code>; encoding releases the GIL.</p>
""" + code("""
raw_wav = sound_rs.write_bytes(audio, rate, subtype="pcm24")
raw_flac = sound_rs.write_bytes(audio, rate, subtype="pcm16", format="flac")
""") + """
<h2 id="load-bytes">load_bytes</h2>
""" + code("""
sound_rs.load_bytes(
    data: bytes,
    sample_rate: int | None = None,
    mono: bool = False,
    offset: float = 0.0,
    duration: float | None = None,
) -> tuple[numpy.ndarray, int]
""") + """
<p>Decodes bytes to a float32 <code>(frames, channels)</code> array and its sample rate, with
the same optional resampling, mono folding and windowing (<code>offset</code>,
<code>duration</code>) as <a href="#load">load</a>. AAC-in-MP4 priming is read from the
buffer's edit list. MP3 uses the same Symphonia path as a full-file <code>load</code>.
Malformed data can raise <code>SoundRsError(code="format")</code>; an unexpected EOF may yield
a decodable prefix.</p>

<h2 id="trim">trim</h2>
""" + code("""
sound_rs.trim(audio, start: int = 0, end: int | None = None) -> numpy.ndarray
""") + """
<p>Keeps the half-open frame range <code>[start, end)</code> of a float32 array.
<code>start</code> and <code>end</code> are frame indices, not seconds, and <code>end</code>
defaults to the frame count. Returns a new array with the same shape layout as the input:
1D stays 1D, 2D <code>(frames, channels)</code> stays 2D. The input is never modified.</p>
<p>The range must satisfy <code>0 &lt;= start &lt;= end &lt;= frames</code>; an empty range is
valid and keeps the channel count. Negative or out-of-range indices and non-finite samples
raise <code>SoundRsError(code="usage")</code>; float64 input raises <code>TypeError</code>.
For timed cuts, convert with <code>int(seconds * rate)</code>.</p>
""" + code("""
audio, rate = sound_rs.load("music.flac")
clip = sound_rs.trim(audio, int(10 * rate), int(30 * rate))
print(clip.shape)                          # (frame count, channels)
""") + """
<h2 id="join">join</h2>
""" + code("""
sound_rs.join(arrays: Sequence[numpy.ndarray]) -> numpy.ndarray
""") + """
<p>Concatenates float32 arrays in order. Each input is 1D mono or 2D
<code>(frames, channels)</code>; every input must have the same channel count, which is what
lets a 1D mono clip join a <code>(frames, 1)</code> array. The result is 1D only when every
input is 1D, otherwise 2D <code>(sum of frames, channels)</code>. It is a new array; inputs
are never modified.</p>
<p>Pass a sequence such as a list or tuple: passing a single NumPy array (any shape) raises
<code>SoundRsError(code="usage")</code> instead of iterating its rows. An empty sequence or
mismatched channel counts also raise <code>usage</code>, as do non-finite samples. Empty clips
are allowed and contribute zero frames.</p>
""" + code("""
intro = sound_rs.fade(sound_rs.trim(audio, 0, rate), 0, rate // 4)
outro = sound_rs.fade(sound_rs.trim(audio, 2 * rate, 3 * rate), rate // 4, rate)
clip = sound_rs.join([intro, outro])
""") + """
<h2 id="gain">gain</h2>
""" + code("""
sound_rs.gain(audio, db: float) -> numpy.ndarray
""") + """
<p>Applies a gain change in decibels — amplitude dB, so every sample is multiplied by
<code>10 ** (db / 20)</code>. <code>db = 0</code> returns a copy, <code>+6.02</code> is about
2× and <code>-6.02</code> about 0.5×. The value does not change the shape or mutate the input,
and there is no clamping here; <code>write</code> clips to −1…1 when saving.</p>
<p><code>db</code> and input samples must be finite, and the result must stay finite in
float32; otherwise <code>SoundRsError(code="usage")</code>.</p>
""" + code("""
quieter = sound_rs.gain(audio, -3.0)       # −3 dB
assert sound_rs.peak(quieter) < sound_rs.peak(audio)
""") + """
<h2 id="fade">fade</h2>
""" + code("""
sound_rs.fade(audio, fade_in: int = 0, fade_out: int = 0) -> numpy.ndarray
""") + """
<p>Applies a linear fade over the first <code>fade_in</code> frames and the last
<code>fade_out</code> frames. Both lengths are frame counts; <code>fade_in + fade_out</code>
must not exceed the frame count. The curve reaches exactly 0 and 1: for a fade of
<code>N &gt; 1</code> frames the factors are <code>i / (N − 1)</code> for fade-in and
<code>(N − 1 − k) / (N − 1)</code> for fade-out, so the first fade-in sample is 0 and the last
faded sample is 0. A one-frame fade mutes that frame (<code>N = 1</code> gives factor 0).</p>
<p>All channels of a frame use the same factor. Returns a new array preserving the input
shape; negative lengths, overlapping fades and non-finite input raise
<code>SoundRsError(code="usage")</code>.</p>
""" + code("""
clip = sound_rs.fade(audio, int(0.5 * rate), int(2 * rate))
""") + """
<h2 id="normalize">normalize</h2>
""" + code("""
sound_rs.normalize(audio, target_peak: float = 1.0) -> numpy.ndarray
""") + """
<p>Scales the whole array by one factor so its largest absolute sample equals
<code>target_peak</code> within float32 rounding (linear amplitude, default <code>1.0</code>;
values above 1 exceed full scale). Returns a new array with the same shape. Silent input
(peak 0) and empty input are returned unchanged as a copy — normalization never divides by
zero.</p>
<p><code>target_peak</code> must be finite and positive in the float32 range; invalid targets
and non-finite input raise <code>SoundRsError(code="usage")</code>. Typical practice is a
target just below full scale, such as <code>0.9</code> or roughly
<code>10 ** (-1 / 20)</code> for −1 dBFS.</p>
""" + code("""
normalized = sound_rs.normalize(audio, 0.9)
assert abs(sound_rs.peak(normalized) - 0.9) < 1e-6
""") + """
<h2 id="peak">peak</h2>
""" + code("""
sound_rs.peak(audio) -> float
""") + """
<p>Returns the maximum absolute sample across every frame and channel as a Python float
(<code>0.0</code> for empty audio), preserving the exact float32 sample value. Finite input
is required; NaN or infinity raises <code>SoundRsError(code="usage")</code>. This is a peak
sample magnitude, not dBFS: convert with <code>20 * log10(peak)</code> if needed.</p>
""" + code("""
import math
import sound_rs

level = sound_rs.peak(audio)
print(level, 20 * math.log10(level) if level else "-inf")
""") + """
<h2 id="rms">rms</h2>
""" + code("""
sound_rs.rms(audio) -> float
""") + """
<p>Returns the root mean square of all samples across every frame and channel,
<code>sqrt(mean(sample²))</code>, accumulated in f64 for stability and returned as a Python
float with f64 precision (not rounded back through float32). Empty audio and silence return
<code>0.0</code>. Non-finite input raises <code>SoundRsError(code="usage")</code>. RMS is an
aggregate across channels; for broadcast loudness use <a href="#lufs">lufs</a>.</p>
""" + code("""
print(sound_rs.rms(audio))
""") + """
<h2 id="mixing-and-silence">Mixing, channel tools &amp; silence</h2>
""" + code("""
sound_rs.mix(arrays, gains_db=None, normalize: bool = False) -> numpy.ndarray
sound_rs.overlay(base, overlay, offset: int = 0, gain_db: float = 0.0) -> numpy.ndarray
sound_rs.crossfade(a, b, frames: int, curve: str = "equal_power") -> numpy.ndarray
sound_rs.reverse(audio) -> numpy.ndarray
sound_rs.to_mono(audio) -> numpy.ndarray
sound_rs.to_stereo(audio) -> numpy.ndarray
sound_rs.pan(audio, position: float) -> numpy.ndarray
sound_rs.resample(audio, sample_rate: int, target_rate: int) -> numpy.ndarray
sound_rs.change_speed(audio, speed: float) -> numpy.ndarray
sound_rs.detect_silence(audio, sample_rate: int, threshold_db: float = -40.0, min_silence: float = 0.3) -> list[tuple[int, int]]
sound_rs.trim_silence(audio, sample_rate: int, threshold_db: float = -40.0, pad_frames: int = 0) -> numpy.ndarray
sound_rs.split_on_silence(audio, sample_rate: int, threshold_db: float = -40.0, min_silence: float = 0.3, keep_silence: float = 0.1) -> list[numpy.ndarray]
""") + """
<p>Frame-first multitrack mixing, channel conversion, resampling and silence utilities.
<code>mix</code> sums clips (upmixing mono to match stereo/multichannel tracks and zero-padding
shorter clips) with optional per-track <code>gains_db</code> and peak normalization;
<code>overlay</code> places a clip at frame <code>offset</code>; <code>crossfade</code> joins
clips with <code>equal_power</code> or <code>linear</code> overlap. <code>reverse</code>,
<code>to_mono</code>, <code>to_stereo</code>, <code>pan</code> (constant-power stereo
<code>-1..1</code>), <code>resample</code> (rubato FFT) and <code>change_speed</code>
(<code>0.0625..16.0</code>) return new float32 arrays and release the GIL.
<code>detect_silence</code>, <code>trim_silence</code> and <code>split_on_silence</code>
locate, trim or split audio around silent spans below <code>threshold_db</code>.</p>

<h2 id="lufs">Loudness, DSP filters, dynamics &amp; synthesis</h2>
""" + code("""
sound_rs.lufs(audio, sample_rate: int) -> float
sound_rs.normalize_lufs(audio, sample_rate: int, target_lufs: float = -14.0) -> numpy.ndarray
sound_rs.lowpass(audio, sample_rate: int, cutoff_hz: float, q: float = 0.7071) -> numpy.ndarray
sound_rs.highpass(audio, sample_rate: int, cutoff_hz: float, q: float = 0.7071) -> numpy.ndarray
sound_rs.bandpass(audio, sample_rate: int, center_hz: float, q: float = 0.7071) -> numpy.ndarray
sound_rs.notch(audio, sample_rate: int, center_hz: float, q: float = 10.0) -> numpy.ndarray
sound_rs.eq_band(audio, sample_rate: int, freq_hz: float, gain_db: float, q: float = 1.0) -> numpy.ndarray
sound_rs.low_shelf(audio, sample_rate: int, freq_hz: float, gain_db: float, q: float = 0.7071) -> numpy.ndarray
sound_rs.high_shelf(audio, sample_rate: int, freq_hz: float, gain_db: float, q: float = 0.7071) -> numpy.ndarray
sound_rs.dc_remove(audio, sample_rate: int) -> numpy.ndarray
sound_rs.compress(audio, sample_rate: int, threshold_db: float = -20.0, ratio: float = 4.0, attack_ms: float = 10.0, release_ms: float = 100.0, makeup_db: float = 0.0) -> numpy.ndarray
sound_rs.limit(audio, sample_rate: int, ceiling_db: float = -1.0, release_ms: float = 50.0) -> numpy.ndarray
sound_rs.delay(audio, sample_rate: int, delay_ms: float = 250.0, feedback: float = 0.35, mix: float = 0.3) -> numpy.ndarray
sound_rs.sine(frequency: float, duration: float, sample_rate: int = 44100, amplitude: float = 0.5) -> numpy.ndarray
sound_rs.noise(duration: float, sample_rate: int = 44100, color: str = "white", amplitude: float = 0.1, seed: int | None = None) -> numpy.ndarray
sound_rs.silence(duration: float, sample_rate: int = 44100, channels: int = 1) -> numpy.ndarray
sound_rs.chirp(start_freq: float, end_freq: float, duration: float, sample_rate: int = 44100, amplitude: float = 0.5, logarithmic: bool = False) -> numpy.ndarray
""") + """
<p><code>lufs</code> and <code>normalize_lufs</code> implement ITU-R BS.1770-4 K-weighted
gated integrated loudness (returning <code>-inf</code> for silence). <code>lowpass</code>,
<code>highpass</code>, <code>bandpass</code>, <code>notch</code>, <code>eq_band</code>,
<code>low_shelf</code>, <code>high_shelf</code> and <code>dc_remove</code> use f64 filter
state per channel. <code>compress</code>, lookahead <code>limit</code> and feedback
<code>delay</code> process dynamics and time effects in Rust with the GIL released.
<code>sine</code>, <code>noise</code> (<code>white</code> or <code>pink</code>, deterministic
with <code>seed</code>), <code>silence</code> and <code>chirp</code> synthesize float32
signals directly.</p>

<h2 id="spectral">Spectral analysis (STFT, ISTFT, Mel, MFCC)</h2>
""" + code("""
sound_rs.stft(audio, n_fft: int = 2048, hop_length=None, window: str = "hann", center: bool = True) -> numpy.ndarray
sound_rs.istft(spec, hop_length=None, window: str = "hann", center: bool = True, length=None, n_fft=None) -> numpy.ndarray
sound_rs.spectrogram(audio, n_fft: int = 2048, hop_length=None, power: float = 2.0, window: str = "hann", center: bool = True) -> numpy.ndarray
sound_rs.mel_spectrogram(audio, sample_rate: int, n_fft: int = 2048, hop_length=None, n_mels: int = 128, fmin: float = 0.0, fmax=None, power: float = 2.0, window: str = "hann", center: bool = True, db: bool = False) -> numpy.ndarray
sound_rs.mfcc(audio, sample_rate: int, n_mfcc: int = 20, n_fft: int = 2048, hop_length=None, n_mels: int = 128, fmin: float = 0.0, fmax=None, window: str = "hann", center: bool = True) -> numpy.ndarray
""") + """
<p>Real-to-complex FFT analysis via <code>realfft</code> with periodic windows
(<code>hann</code>, <code>hamming</code>, <code>blackman</code>, <code>rect</code>) and
reflect padding when <code>center=True</code>, matching librosa conventions. <code>stft</code>
returns <code>complex64</code> of shape <code>(freq_bins, frames)</code> for 1D or
<code>(channels, freq_bins, frames)</code> for 2D; <code>istft</code> reconstructs float32
audio with COLA window-squared normalization. Pass <code>n_fft</code> to
<code>istft</code> for odd FFT sizes (otherwise it is inferred as
<code>2 * (freq_bins - 1)</code>). <code>spectrogram</code>,
<code>mel_spectrogram</code> (sparse Slaney-normalized Mel filterbank, optional
<code>db=True</code>) and <code>mfcc</code> (orthonormal Type-II DCT) release the GIL.</p>
<h2 id="list-devices">list_devices</h2>
""" + code("""
sound_rs.list_devices() -> list[tuple[int, str, bool]]
""") + """
<p>Output devices as <code>(index, name, is_default)</code>. The index is only for display —
pass the name to <code>play_audio</code> or <code>Player</code>.</p>

<h2 id="recorder">Recorder</h2>
""" + code("""
sound_rs.Recorder(device: str | None = None)
""") + """
<p>Opens an input device. Raises <code>SoundRsError</code> with <code>code="device"</code> when
there is no microphone or the OS denies access.</p>
<table>
  <tr><th>Member</th><th>Returns</th><th>Notes</th></tr>
  <tr><td class="num">start()</td><td>None</td><td>Starts capturing</td></tr>
  <tr><td class="num">stop()</td><td>(ndarray, rate)</td><td>Stops and returns what was captured</td></tr>
  <tr><td class="num">record(seconds)</td><td>(ndarray, rate)</td><td>start + wait + stop</td></tr>
  <tr><td class="num">record_to(path, seconds, subtype="pcm16", streaming=False)</td><td>None</td><td>Capture and write a WAV; path accepts <code>str</code> or <code>os.PathLike</code>, validated with the subtype before capture; limited to 0…3600 seconds. <code>streaming=True</code> encodes chunks to a temporary file during capture (bounded memory), finalizes and renames on success, and removes the temp on failure</td></tr>
  <tr><td class="num">device / sample_rate / channels</td><td>str / int / int</td><td>Device properties</td></tr>
</table>

<h2 id="list-input-devices">list_input_devices</h2>
""" + code("""
sound_rs.list_input_devices() -> list[tuple[int, str, bool]]
""") + """
<p>Input devices as <code>(index, name, is_default)</code>. The name is what
<code>Recorder(device=...)</code> accepts.</p>

<h2 id="decoder">Decoder</h2>
""" + code("""
sound_rs.Decoder(file_path, block_frames: int = 48000,
                 sample_rate: int | None = None, mono: bool = False)
""") + """
<p>Incremental decoder for files larger than memory. Returns float32
<code>(frames, channels)</code> blocks, with the same channel/delay handling as
<code>load</code>. <code>sample_rate</code> resamples with retained filter state and
<code>mono</code> folds channels. Paths accept <code>str</code> or <code>os.PathLike</code>.</p>
<table>
  <tr><th>Member</th><th>Returns</th><th>Notes</th></tr>
  <tr><td class="num">sample_rate</td><td>int</td><td>Output rate after optional resampling</td></tr>
  <tr><td class="num">channels</td><td>int</td><td>Output channel count; AAC is primed so this is known before the first read</td></tr>
  <tr><td class="num">duration</td><td>float | None</td><td>Container duration when available</td></tr>
  <tr><td class="num">position</td><td>float</td><td>Current output read position in seconds</td></tr>
  <tr><td class="num">block_frames</td><td>int</td><td>Default block size used by iteration and <code>read()</code></td></tr>
  <tr><td class="num">read(frames=None)</td><td>ndarray</td><td>Up to <code>frames</code>; empty <code>(0, channels)</code> at EOF; releases the GIL; an oversized request that overflows the sample count raises <code>usage</code> and leaves the decoder usable</td></tr>
  <tr><td class="num">seek(seconds)</td><td>None</td><td>Seeks to <code>seconds</code> (finite, non-negative), resets resampler state and clears buffered audio; releases the GIL</td></tr>
  <tr><td class="num">close()</td><td>None</td><td>Releases the decoder; later reads or seeks raise <code>usage</code></td></tr>
</table>
<p>Iteration returns blocks until EOF. The object is a context manager. A valid zero-frame
file yields no blocks. For AAC-in-MP4, the streaming path can trim tail padding that a
whole-file <code>load</code> may retain.</p>
""" + code("""
with sound_rs.Decoder("long.flac", block_frames=4800, sample_rate=16000, mono=True) as d:
    for block in d:
        process(block)          # (4800, 1) float32 until the final partial block
""") + """
<h2 id="player">Player</h2>
""" + code("""
sound_rs.Player(device: str | None = None)
""") + """
<p>Opens one output stream and keeps it open. Device name matching is exact; the default device
is used when omitted. Create, use and destroy it on the same thread. A <code>with</code> block
stops playback on exit; the device stream closes when the object is destroyed.</p>

<h3 id="methods">Methods</h3>
<table>
  <tr><th>Signature</th><th>Returns</th><th>Notes</th></tr>
  <tr><td class="num">play_file(path)</td><td>None</td><td>Probes the header, then streams from disk and returns before playback finishes; path accepts <code>str</code> or <code>os.PathLike</code></td></tr>
  <tr><td class="num">play_array(array, rate, layout="channels")</td><td>None</td><td>1D or 2D float32; <code>layout="frames"</code> for <code>(frames, channels)</code></td></tr>
  <tr><td class="num">play_samples(samples, src_channels, sample_rate)</td><td>None</td><td>Interleaved Python sequence, converted to float32; no NumPy required</td></tr>
  <tr><td class="num">pause()</td><td>None</td><td>Position freezes</td></tr>
  <tr><td class="num">resume()</td><td>None</td><td>Continues an active source; a finished feed requires begin_feed again</td></tr>
  <tr><td class="num">stop()</td><td>None</td><td>Clears source/queue and resets position; keeps device open</td></tr>
  <tr><td class="num">seek(seconds)</td><td>None</td><td>Finite file/array target, clamped to known duration; preserves pause</td></tr>
  <tr><td class="num">wait()</td><td>None</td><td>Waits for completion/drain or returns while paused/stopped; GIL released</td></tr>
  <tr><td class="num">enqueue(path)</td><td>None</td><td>Requires active file source; up to 128 waiting entries; path accepts <code>str</code> or <code>os.PathLike</code></td></tr>
  <tr><td class="num">clear_queue()</td><td>None</td><td>Drops everything queued</td></tr>
  <tr><td class="num">begin_feed(rate)</td><td>None</td><td>Switches to samples pushed from Python</td></tr>
  <tr><td class="num">feed(array)</td><td>None</td><td>Requires begin_feed; blocks on full ring, times out after five seconds without progress</td></tr>
  <tr><td class="num">end_feed()</td><td>None</td><td>No more samples; finishes when the ring drains</td></tr>
</table>

<p><code>play_samples</code> is an existing Python-exposed method. Supply complete interleaved
frames: <code>[left0, right0, left1, right1]</code> with <code>src_channels=2</code>. It copies
the input and prepares it for the device, then returns while playback continues. Prefer
<code>play_array</code> for NumPy arrays.</p>
<h3 id="properties">Properties</h3>
<table>
  <tr><th>Name</th><th>Type</th><th>Notes</th></tr>
  <tr><td class="num">device</td><td>str</td><td>Name the player opened</td></tr>
  <tr><td class="num">sample_rate</td><td>int</td><td>Device rate</td></tr>
  <tr><td class="num">channels</td><td>int</td><td>Device channel count</td></tr>
  <tr><td class="num">volume</td><td>float</td><td>Read/write, clamped to 0…4</td></tr>
  <tr><td class="num">position</td><td>float</td><td>Seconds played</td></tr>
  <tr><td class="num">duration</td><td>float | None</td><td>Seconds; <code>None</code> until known</td></tr>
  <tr><td class="num">is_playing</td><td>bool</td><td><code>True</code> while a source is active and not paused; <code>False</code> once stopped or finished</td></tr>
  <tr><td class="num">paused</td><td>bool</td><td>Read-only; <code>True</code> after <code>pause()</code> until <code>resume()</code>, and <code>False</code> after <code>stop()</code></td></tr>
  <tr><td class="num">queue</td><td>list[str]</td><td>Paths waiting behind the current track</td></tr>
  <tr><td class="num">underruns</td><td>int</td><td>Ring-starvation callbacks after audio started; excludes silence from lock contention</td></tr>
  <tr><td class="num">latency</td><td>float | None</td><td>Last device latency in milliseconds</td></tr>
</table>

""" + code("""
import sound_rs

with sound_rs.Player() as player:
    player.play_file("track.flac")
    while player.position < 10:
        pass                      # do work while it plays
    player.seek(120.0)
    player.wait()
""") + """
<h2 id="exceptions">Exceptions</h2>
<table>
  <tr><th>Raised by</th><th>When</th></tr>
  <tr><td class="num">SoundRsError</td><td>Unreadable file, no output device, device disconnected, stalled stream, no NumPy support</td></tr>
  <tr><td class="num">TypeError</td><td>An array that is not a 1D/2D float32 ndarray</td></tr>
  <tr><td class="num">OverflowError</td><td>Python integer outside a Rust argument's representable range</td></tr>
</table>
<p><code>SoundRsError</code> subclasses <code>RuntimeError</code>, so existing
<code>except RuntimeError</code> handlers keep working.</p>
""",
)

page(
    "benchmarks.html",
    "Benchmarks",
    "How sound_rs compares with soundfile, sounddevice, miniaudio, librosa and pydub: methodology, full tables, and the cases where it loses.",
    """
<p class="kicker">10 · Reference</p>
<h1>Benchmarks</h1>
<p class="lead">Measured against soundfile, sounddevice, miniaudio, librosa and pydub —
including the rows where sound_rs is slower. Numbers are one machine on one date, not
performance guarantees.</p>

<h2 id="method">Method</h2>
<ul>
  <li>Every measurement runs in a <strong>separate process</strong>: peak RSS is process-wide,
      so timing and memory cannot share one.</li>
  <li>Median and p95 over repeated runs; the corpus is generated by the harness so it is
      reproducible.</li>
  <li>Correctness is checked in the same run: decoded PCM is compared with libsndfile.</li>
  <li>Hardware: Apple M5 Pro, 24 GB, macOS 26.6.2, Python 3.14.7, release build with
      <code>lto = "fat"</code> and <code>opt-level = 3</code>.</li>
  <li>Current run (2026-11-12, reps=10): <a href="https://github.com/Neksand/sound_rs/blob/master/bench/REPORT-2026-11-12.md">full report</a>.
      Competitors: soundfile 0.14 (libsndfile 1.2.2), sounddevice 0.5.6 (PortAudio),
      miniaudio 1.73, librosa 0.11, pydub 0.25.1 with ffmpeg.</li>
</ul>

<h2 id="scoreboard">Scoreboard (2026-11-12)</h2>
<table class="compare">
  <tr><th>Scenario</th><th class="num">sound_rs</th><th class="num">Closest competitor</th><th>Note</th></tr>
  <tr><td>Import, cold process</td><td class="num"><strong>1.0 ms</strong></td><td class="num">28.3 ms (soundfile)</td><td>sounddevice 57.2 ms, miniaudio 36.8 ms</td></tr>
  <tr><td>Metadata, 10 min MP3</td><td class="num"><strong>1.1 ms</strong></td><td class="num">~32 ms (soundfile)</td><td>header/probe path</td></tr>
  <tr><td>Decode 10 min WAV</td><td class="num">120 ms</td><td class="num"><strong>113 ms (miniaudio)</strong></td><td>soundfile 148 ms, pydub 116 ms</td></tr>
  <tr><td>Decode 10 min FLAC</td><td class="num"><strong>260 ms</strong></td><td class="num">278 ms (pydub)</td><td>soundfile 458 ms, librosa 608 ms</td></tr>
  <tr><td>Decode 10 min AAC/M4A</td><td class="num"><strong>353 ms</strong></td><td class="num">577 ms (pydub)</td><td>soundfile/miniaudio/librosa cannot read M4A</td></tr>
  <tr><td>Decode 10 min MP3</td><td class="num">311 ms</td><td class="num"><strong>266 ms (soundfile)</strong></td><td>miniaudio 296 ms, pydub 598 ms</td></tr>
  <tr><td>First sound, 10 min FLAC</td><td class="num"><strong>10.2 ms</strong></td><td class="num">475 ms (soundfile + sounddevice)</td><td>streaming, 39 MB RSS</td></tr>
  <tr><td>Playback overhead, 3 s tone</td><td class="num"><strong>+26 ms</strong></td><td class="num">+216 ms (sounddevice)</td><td>Player keeps the device open</td></tr>
  <tr><td>Batch decode, 2 FLAC files</td><td class="num"><strong>260 ms</strong></td><td class="num">462 ms (soundfile)</td><td><code>load_many</code> parallel</td></tr>
  <tr><td>Batch scaling, 8 short FLAC</td><td class="num"><strong>36 → 2 ms</strong></td><td class="num">—</td><td>1 → 8 threads</td></tr>
  <tr><td>Peak RSS, streaming</td><td class="num"><strong>39 MB</strong></td><td class="num">252 MB (soundfile + sounddevice)</td><td>process-wide</td></tr>
  <tr><td>Soak, 200 plays</td><td class="num"><strong>+2.0 MB</strong></td><td class="num">—</td><td>RSS 47 → 49 MB</td></tr>
</table>
<p>MP3 decode is ~17% slower than libsndfile on this file (311 vs 266 ms) because minimp3
was removed for a single, gapless-correct Symphonia decoder; both are far faster than
realtime. WAV decode is a memcpy race with libsndfile/miniaudio, and AAC is slower than
FLAC/MP3 — though libsndfile cannot decode AAC at all.</p>

<h2 id="historical">Historical 0.3.0 scoreboard</h2>
<p>Kept for comparison with the original <a href="https://github.com/Neksand/sound_rs/blob/master/docs/reports/0.3.0-report.md">0.3.0 report</a>.
These are not current numbers.</p>
<table class="compare">
  <tr><th>Axis</th><th class="num">sound_rs</th><th class="num">Competitor</th><th class="num">Ratio</th></tr>
  <tr><td>Import, cold process</td><td class="num"><strong>1.1 ms</strong></td><td class="num">31.8 ms (soundfile)</td><td class="num">29×</td></tr>
  <tr><td>Metadata, 60 s file</td><td class="num"><strong>1.2 ms</strong></td><td class="num">31.7 ms</td><td class="num">26×</td></tr>
  <tr><td>Decode WAV</td><td class="num"><strong>130 ms</strong></td><td class="num">157 ms</td><td class="num">1.2×</td></tr>
  <tr><td>Decode FLAC</td><td class="num"><strong>265 ms</strong></td><td class="num">455 ms</td><td class="num">1.7×</td></tr>
  <tr><td>Decode MP3</td><td class="num"><strong>241 ms</strong></td><td class="num">268 ms</td><td class="num">1.1×</td></tr>
  <tr><td>Decode AAC</td><td class="num">349 ms</td><td class="num">not supported</td><td class="num">—</td></tr>
  <tr><td>Time to first sound, 10 min</td><td class="num"><strong>11.3 ms</strong></td><td class="num">302 ms</td><td class="num">27×</td></tr>
  <tr><td>Peak RSS, 10 min file</td><td class="num"><strong>43 MB</strong></td><td class="num">256 MB</td><td class="num">6×</td></tr>
  <tr><td>Playback overhead, 3 s tone</td><td class="num"><strong>30 ms</strong></td><td class="num">241 ms</td><td class="num">8×</td></tr>
  <tr><td>Batch decode, 2 FLAC files</td><td class="num"><strong>177 ms</strong></td><td class="num">299 ms</td><td class="num">1.7×</td></tr>
</table>

<h2 id="decode">Historical decode detail</h2>
<p>60 seconds of stereo 44.1 kHz, median and p95 over seven runs.</p>
<table class="compare">
  <tr><th>Format</th><th class="num">sound_rs</th><th class="num">libsndfile</th><th>PCM check</th></tr>
  <tr><td>WAV 16-bit</td><td class="num">131 / 160 ms</td><td class="num">155 ms</td><td>identical</td></tr>
  <tr><td>FLAC</td><td class="num">265 / 267 ms</td><td class="num">465 ms</td><td>identical</td></tr>
  <tr><td>MP3</td><td class="num">241 / 249 ms</td><td class="num">268 ms</td><td>1.6·10⁻⁵; the historical run had a 47-sample offset</td></tr>
  <tr><td>M4A (AAC)</td><td class="num">361 / 365 ms</td><td class="num">unsupported</td><td>8·10⁻⁸ vs ffmpeg</td></tr>
</table>

<h2 id="memory">Playback and memory</h2>
<table>
  <tr><th></th><th class="num">First sound</th><th class="num">Peak RSS</th><th class="num">Overhead</th></tr>
  <tr><td>sound_rs Player, 10 min stream</td><td class="num">11.3 ms</td><td class="num">43 MB</td><td class="num">+30 ms</td></tr>
  <tr><td>soundfile + sounddevice</td><td class="num">302 ms</td><td class="num">256 MB</td><td class="num">+241 ms</td></tr>
</table>
<p>The playback overhead row is a 3-second tone: wall clock minus the track duration. The
player number uses a stream that is already open; the one-shot <code>play_array</code> pays
the device setup and lands around +180 ms.</p>

<h2 id="reproduce">Reproduce it</h2>
""" + code("""
python bench/run.py                 # sound_rs only
python bench/run.py --compare       # + soundfile / sounddevice / miniaudio / librosa / pydub when installed
python bench/run.py --reps 9
""", "bash") + """
<p>The harness generates its corpus (3 s and 10 min, WAV plus MP3/FLAC/M4A when ffmpeg is
available), runs each measurement in a subprocess, and prints median, p95 and peak RSS. A full
run takes about three minutes on the machine above.</p>

<h2 id="caveats">Where it loses</h2>
<ul>
  <li><strong>MP3 alignment</strong>: the historical run had a 47-sample offset. All MP3 paths
      now use Symphonia, and the committed fixture aligns with ffmpeg at lag 0; the timings
      above remain the 0.3.0 minimp3 measurements.</li>
  <li><strong>WAV decode</strong>: a memcpy race with libsndfile, 1.2× is all there is.</li>
  <li><strong>AAC decode</strong> is slower than the other formats — a newer decoder with less
      tuning — though libsndfile cannot decode it at all.</li>
  <li><strong>Very small files</strong>: for a 3-second tone the fixed device setup dominates
      everything, and all libraries land within a few tens of milliseconds of each other.</li>
</ul>
""",
)

page(
    "faq.html",
    "Troubleshooting and FAQ",
    "Common sound_rs problems and questions: play an MP3 in Python without ffmpeg, pydub migration, no sound, busy device, ALSA and PipeWire on Linux, Jupyter and asyncio.",
    """
<p class="kicker">11 · Reference</p>
<h1>Troubleshooting and FAQ</h1>
<p class="lead">Common questions — including playing MP3 without ffmpeg and moving from
pydub — plus what to check when there is no sound, no device, or a call that blocks longer
than expected.</p>

<h2 id="no-sound">No sound</h2>
<ol>
  <li><code>sound_rs.list_devices()</code> — if the list is empty, the OS sees no output device.</li>
  <li><code>sound_rs.play_sine_wave(440.0, 1.0, 44100)</code> — if this is silent, the problem
      is the device, not the file.</li>
  <li>Check the system volume and the default output device; the player follows the OS default.</li>
  <li>On macOS, the terminal or IDE may need microphone/audio permission for output routing in
      some sandboxed setups.</li>
</ol>

<h2 id="busy">The device is busy</h2>
<p><code>SoundRsError: Cannot open output stream</code> usually means another application holds
the device in exclusive mode — a DAW, a call, or another Python process with an open player.
Close one player before opening another, or use a different device:</p>
""" + code("""
import sound_rs

print(sound_rs.list_devices())
sound_rs.play_audio("track.mp3", device="Built-in Audio Analog Stereo")
""") + """
<h2 id="linux">Linux: ALSA and PipeWire</h2>
<p>Playback goes through ALSA. On PipeWire systems install <code>pipewire-alsa</code>; on
PulseAudio systems install <code>pulseaudio-alsa</code>, so ALSA has a bridge to the sound
server.</p>
<p>In a container there is no sound server and no device: that is expected. Use
<code>load</code> for decoding — it needs no audio device.</p>

<h2 id="slow-start">Why the first play is slow</h2>
<p><code>play_audio</code> and <code>play_array</code> open the output device on every call:
roughly 0.1–0.2 s before the first sample. <code>Player</code> opens it once, which brings the
overhead down to about 30 ms.</p>
""" + code("""
with sound_rs.Player() as player:
    player.play_file("a.flac"); player.wait()
    player.play_file("b.flac"); player.wait()   # no device setup
""") + """
<h2 id="blocking">The call blocks forever</h2>
<p>It should not. Playback without progress for two seconds raises
<code>SoundRsError: Playback stalled</code> instead of hanging. If you see it, the device
probably disappeared — reopen the player and retry.</p>
<p>If you need playback in the background, use a thread or <code>Player.play_file</code>,
which already returns immediately.</p>

<h2 id="jupyter">Jupyter and notebooks</h2>
<p>Blocking calls work, but a long track freezes the cell. Use the player:</p>
""" + code("""
player = sound_rs.Player()
player.play_file("lecture.mp3")
# the cell returns; more code runs while it plays
player.position
""") + """
<h2 id="asyncio">asyncio</h2>
<p><code>play_audio</code> and <code>wait</code> release the GIL but they are still blocking
calls. Off-load them:</p>
""" + code("""
import asyncio
import sound_rs

await asyncio.to_thread(sound_rs.play_audio, "track.flac")
""") + """
<h2 id="mp3-offset">MP3 samples do not line up with another library</h2>
<p>All MP3 paths now use Symphonia, and the tested fixture aligns with ffmpeg at lag 0. The old
minimp3 path had a 47-sample offset; that decoder is gone. Remaining differences depend on the
other library's gapless handling. See <a href="formats.html#gapless">Formats and gapless</a>.</p>

<h2 id="numpy">"Input must be a 1D or 2D numpy array of float32"</h2>
<p>NumPy's maths returns float64 by default:</p>
""" + code("""
samples = (0.2 * np.sin(2 * np.pi * 440 * np.arange(48000) / 48000))
samples = samples.astype(np.float32)          # required
sound_rs.play_array(samples, 48000)
""") + """
<h2 id="m1">Intel Macs, ARM Linux and other platforms</h2>
<p>Wheels cover Linux x86_64 and aarch64 (glibc), Linux x86_64 (musl), Windows amd64,
macOS arm64 and macOS Intel. Other platforms build from source, which needs Rust and the
ALSA development headers on Linux. <code>pip install sound_rs --no-binary sound_rs</code>
forces that path if a stale wheel is being picked up.</p>

<h2 id="play-mp3">How do I play an MP3 in Python without ffmpeg?</h2>
""" + code("""
pip install sound_rs
""", "bash") + code("""
import sound_rs

sound_rs.play_audio("track.mp3")
""") + """
<p>MP3, FLAC, WAV, OGG/Vorbis, M4A/AAC/ALAC, Opus, AIFF and CAF decoders are compiled into
the wheel. Nothing is spawned as a subprocess and no ffmpeg binary is needed. Use
<code>sound_rs.Player</code> for pause, seek and volume, or <code>sound_rs.load</code> to
get a float32 NumPy array.</p>

<h2 id="pydub">Is sound_rs a pydub replacement?</h2>
<p>For playback, decoding, recording, WAV output and single-clip editing, yes — and it does
not need ffmpeg. <code>trim</code>, <code>join</code>, <code>gain</code>, <code>fade</code>,
<code>normalize</code>, <code>peak</code> and <code>rms</code> cover the common cut and level
jobs. The trade is no multitrack mixing/effects chain and no MP3/FLAC export; it writes WAV
(PCM16, PCM24, float32). For those workflows pydub or a DAW with ffmpeg remains the right
tool. For the common cases see the
<a href="migration.html#pydub">pydub migration recipe</a> and
<a href="editing.html">Editing and levels</a>.</p>

<h2 id="edit">How do I trim, fade or normalize audio in Python?</h2>
""" + code("""
import sound_rs

audio, rate = sound_rs.load("track.flac")
clip = sound_rs.trim(audio, int(5 * rate), int(20 * rate))   # frames
clip = sound_rs.fade(clip, int(0.25 * rate), int(1 * rate))  # linear, frame counts
clip = sound_rs.normalize(clip, 0.9)                         # peak to 0.9
sound_rs.write("clip.wav", clip, rate, subtype="pcm24")
""") + """
<p>All editing helpers work in frames, return new float32 arrays with the same shape layout
and reject non-finite samples with <code>SoundRsError(code="usage")</code>. See
<a href="editing.html">Editing and levels</a>.</p>

<h2 id="convert">How do I convert an audio file to WAV?</h2>
""" + code("""
soundrs convert track.m4a track.wav --subtype pcm24
""", "bash") + code("""
import sound_rs

audio, rate = sound_rs.load("track.m4a")
sound_rs.write("track.wav", audio, rate, subtype="pcm24")
""") + """
<h2 id="numpy-required">Do I need NumPy?</h2>
<p>Array APIs (<code>load</code>, <code>write</code>, <code>play_array</code>,
<code>Recorder.record</code>) need NumPy; install it with
<code>pip install 'sound_rs[numpy]'</code>. <code>play_audio</code>,
<code>Player.play_file</code>, <code>probe</code>, the CLI and the MCP server are usable
without writing any array code.</p>
""",
)

page(
    "changelog.html",
    "Changelog",
    "sound_rs release history: what changed in each version and where to find the full release notes.",
    """
<p class="kicker">12 · Reference</p>
<h1>Changelog</h1>
<h2 id="v0101">0.10.1</h2>
<p class="kicker">Odd-length STFT/ISTFT round-trip fix</p>
<ul>
  <li><strong>Spectral fix:</strong> <code>istft</code> accepts an optional
      <code>n_fft</code> so STFT/ISTFT round-trips reconstruct odd FFT sizes exactly,
      preserving the last bin's imaginary part when <code>n_fft</code> is odd.
      Without <code>n_fft</code>, it still infers <code>2 * (freq_bins - 1)</code>.</li>
</ul>
<h2 id="v0100">0.10.0</h2>
<p class="kicker">Pure-Rust FLAC/AIFF encoding, multitrack mixing, BS.1770 LUFS, DSP effects, synthesis &amp; spectral analysis</p>
<ul>
  <li><strong>Multi-format lossless writing (zero new deps):</strong> <code>write()</code> and
      <code>write_bytes(..., format=)</code> now encode pure-Rust RFC 9639 <strong>FLAC</strong>
      (16/24-bit, 1–8 ch, fixed predictors 0..4, mid-side stereo, Rice/Rice2, CRC-8/16) and
      <strong>AIFF / AIFF-C</strong> (PCM16, PCM24, float32) alongside WAV.</li>
  <li><strong>Mixing, channel tools &amp; silence:</strong> added <code>mix</code>,
      <code>overlay</code>, <code>crossfade</code>, <code>reverse</code>, <code>to_mono</code>,
      <code>to_stereo</code>, <code>pan</code>, <code>resample</code>, <code>change_speed</code>,
      <code>detect_silence</code>, <code>trim_silence</code> and <code>split_on_silence</code>.</li>
  <li><strong>Broadcast loudness, DSP filters, dynamics &amp; synthesis:</strong> added ITU-R
      BS.1770-4 <code>lufs</code> &amp; <code>normalize_lufs</code>, RBJ biquad filters
      (<code>lowpass</code>, <code>highpass</code>, <code>bandpass</code>, <code>notch</code>,
      <code>eq_band</code>, <code>low_shelf</code>, <code>high_shelf</code>,
      <code>dc_remove</code>), <code>compress</code>, lookahead <code>limit</code>,
      <code>delay</code>, and pure-Rust generators (<code>sine</code>, <code>noise</code>,
      <code>silence</code>, <code>chirp</code>).</li>
  <li><strong>High-speed spectral analysis:</strong> added <code>stft</code>
      (<code>complex64</code>), <code>istft</code>, <code>spectrogram</code>, Slaney
      <code>mel_spectrogram</code> and Type-II DCT <code>mfcc</code> using the existing
      <code>realfft</code> dependency (zero new crates in <code>Cargo.lock</code>).</li>
  <li><strong>CLI &amp; MCP:</strong> <code>soundrs convert</code>, <code>soundrs edit</code>
      (plus <code>--normalize-lufs</code>) and MCP tools now write <code>.wav</code>,
      <code>.flac</code> and <code>.aiff</code>; <code>soundrs levels</code> / MCP
      <code>audio_levels</code> report <code>lufs</code>; added <code>soundrs mix</code> and
      MCP <code>mix_audio</code>.</li>
</ul>
<h2 id="v097">0.9.7</h2>
<p class="kicker">Reliability, security and performance pass</p>
<ul>
  <li><strong>Decoder hardening &amp; speed:</strong> filter packets by selected audio
      <code>track_id</code> (fixes containers with video/cover/extra tracks), reject
      mid-stream rate/channel changes and invalid zero-rate/zero-channel headers in
      <code>probe()</code>/<code>get_audio_info()</code>, enforce an explicit decoded sample
      cap with <code>try_reserve</code>, preallocate directly from source-size bounds, decode
      directly into the output buffer via <code>copy_to_slice_interleaved</code> (eliminating
      intermediate packet copies), skip redundant MP4 priming opens on non-MP4 formats, and
      reuse scratch buffers in <code>Resampler</code> with SIMD stereo/mono fast paths in
      <code>convert_channels</code>.</li>
  <li><strong>Decoder &amp; load_bytes parity:</strong> release the GIL in
      <code>Decoder</code> (<code>new</code>/<code>read</code>/<code>__next__</code>/<code>seek</code>),
      add <code>Decoder.seek(seconds)</code> and <code>Decoder.position</code>, and support
      <code>sample_rate</code>, <code>mono</code>, <code>offset</code> and <code>duration</code>
      in <code>load_bytes()</code>.</li>
  <li><strong>Zero-copy NumPy, SIMD editing &amp; streaming WAV writes:</strong> zero-copy
      <code>peak()</code>/<code>rms()</code>, <code>O(output)</code> <code>trim()</code>,
      single-pass <code>join()</code>, L1-chunked <code>gain</code>/<code>normalize</code>,
      4-lane <code>max_abs</code>, checked strided allocations, reusable encode buffers in
      <code>WavStream</code>, specialized PCM16/PCM24/float32 batch encoders, and streaming
      low-memory <code>write()</code>.</li>
  <li><strong>Player lifecycle &amp; GIL:</strong> validate <code>Resampler::is_active()</code>
      in file playback (classifying failures as <code>unsupported</code>), batch
      <code>rtrb</code> ring reads/writes, fix underrun <code>latency_ms</code> overwrite,
      and release the GIL in <code>play_file</code>/<code>play_array</code>/<code>feed</code>/<code>end_feed</code>/<code>stop</code>.</li>
  <li><strong>Temp-file security, streaming CLI &amp; MCP:</strong> symlink-safe exclusive
      <code>create_new(true)</code> temp WAV creation with drop-guard cleanup in
      <code>Recorder.record_to(streaming=True)</code> and <code>soundrs convert</code>;
      bounded-memory streaming <code>convert</code> with <code>--sample-rate</code>/<code>--mono</code>;
      streaming <code>soundrs levels</code> and MCP <code>audio_levels</code>; strict MCP
      schema/type validation; updated yanked lockfile crates for a warning-free
      <code>cargo audit</code>.</li>
</ul>
<h2 id="v096">0.9.6</h2>
<p class="kicker">MCP registry namespace fix</p>
<ul>
  <li>Corrected the <code>mcp-name</code> ownership marker in the README to
      <code>io.github.Neksand/soundrs</code> (the GitHub namespace is case-sensitive) so the
      MCP server can be listed in the official MCP Registry. No code changes.</li>
</ul>
<h2 id="v095">0.9.5</h2>
<p class="kicker">MCP registry entry and script alias</p>
<ul>
  <li>Added a <code>sound_rs</code> console-script alias so <code>uvx sound_rs mcp</code>
      starts the MCP stdio server; <code>soundrs</code> and <code>sound-rs</code> are unchanged.</li>
  <li>Added the <code>mcp-name</code> ownership marker so the MCP server is listed in the
      official MCP Registry as <code>io.github.neksand/soundrs</code>.</li>
</ul>
<h2 id="v094">0.9.4</h2>
<p class="kicker">Windows rename safety</p>
<ul>
  <li>The streaming-recording temp-file rename fallback on Windows now removes an existing
      destination only when the rename failed because the destination exists and the temp
      file is present. A missing temp file or unrelated failure leaves the destination
      untouched; Unix keeps atomic rename. Fixes the Windows CI test failure introduced in
      0.9.3; no API changes.</li>
</ul>
<h2 id="v093">0.9.3</h2>
<p class="kicker">Streaming WAV writer and incremental recording</p>
<ul>
  <li>New <code>sound_rs.WavWriter(path, sample_rate, channels, subtype="pcm16")</code>:
      writes a placeholder header, appends complete 1D/2D float32 chunks with one small
      encode buffer, validates shape/finite samples/RIFF limits before writing, and rewrites
      the final RIFF/data sizes (plus padding) on <code>close()</code> or context exit.
      Exposes <code>path</code>, <code>sample_rate</code>, <code>channels</code>,
      <code>subtype</code>, <code>frames</code>, <code>closed</code>; writes after close are
      <code>usage</code>, file failures are <code>io</code>; <code>close()</code> is
      idempotent and drop does a best-effort finalize.</li>
  <li><code>Recorder.record_to(path, seconds, subtype="pcm16", streaming=True)</code>:
      the capture collector encodes chunks to a temporary WAV in the destination directory
      with bounded memory and trims to the exact requested frame budget. On success the temp
      is finalized and renamed into place; on overflow/device/write errors the temp is
      removed and an existing destination is left untouched. Destination/subtype/RIFF size
      are validated before the microphone opens; the 0…3600 seconds limit still applies.</li>
  <li>Writer internals share one header builder; <code>WavStream</code> works over any
      <code>Write + Seek</code>. Tests compare chunked output byte-for-byte with
      <code>write_bytes</code> for all subtypes/channel counts, and inject failing writers to
      cover header/append/finalize I/O errors and the missing-temp rename path.</li>
  <li>Docs and tests cover streaming writing and recording; the 230 M sample in-memory limit
      stays for <code>record()</code>/<code>stop()</code>/<code>record_to(streaming=False)</code>,
      while streaming is bounded by the classic RIFF WAV size limit. Tests: 122 Rust, 83
      Python. Details:
      <a href="https://github.com/Neksand/sound_rs/blob/master/docs/reports/0.9.3-report.md">0.9.3 report</a>.</li>
</ul>
<h2 id="v092">0.9.2</h2>
<p class="kicker">Editing from the CLI and MCP</p>
<ul>
  <li><code>soundrs edit IN OUT.wav</code> decodes any supported input, applies trim
      (<code>--start</code>/<code>--end</code> seconds), gain (<code>--gain</code> dB),
      linear fades (<code>--fade-in</code>/<code>--fade-out</code> seconds) and normalize
      (<code>--normalize</code> linear peak) in that fixed order, then writes WAV;
      <code>--json</code> prints one summary line with frames, duration, peak, RMS and
      bytes.</li>
  <li>MCP server gains the <code>edit_audio</code> tool with the same seconds/dB/linear
      options and JSON summary, alongside <code>audio_info</code> and <code>convert</code>.
      No NumPy or audio device is needed for CLI/MCP editing.</li>
  <li>Shared file-edit pipeline in <code>src/edit.rs</code>: seconds are rounded to frames
      once, then the existing validated trim/gain/fade/normalize core runs in place; empty
      results and invalid times/targets use the same usage errors.</li>
  <li>Docs: CLI help/examples, MCP tools, README and <code>llms.txt</code> updated; tests:
      115 Rust (5 new file-edit/CLI/MCP tests) and 78 Python (4 new end-to-end CLI/MCP
      editing tests). Details:
      <a href="https://github.com/Neksand/sound_rs/blob/master/docs/reports/0.9.2-report.md">0.9.2 report</a>.</li>
</ul>
<h2 id="v091">0.9.1</h2>
<p class="kicker">Edge cases, precision and speed</p>
<ul>
  <li>Fixed <code>load(offset=...)</code> at or past the end returning one stale frame; it now
      returns an empty <code>(0, channels)</code> array, preserving optional mono/resampling
      and channel count. Valid zero-frame WAVs written by <code>write</code> now load and
      <code>load_bytes</code> back as empty instead of failing with <code>format</code>;
      <code>Decoder</code> yields no blocks for them.</li>
  <li><code>join</code> rejects a single NumPy array (any dtype/ndim) with <code>usage</code>
      instead of iterating its rows; <code>load_many("file")</code> raises a clear
      <code>TypeError</code> telling callers to wrap the path in a list. An oversized
      <code>Decoder.read()</code> request now reports <code>usage</code> (was
      <code>format</code>) and leaves the decoder usable.</li>
  <li>MCP <code>audio_info</code> now returns <code>codec</code>, <code>bit_depth</code>,
      <code>frames</code> and nullable <code>duration_seconds</code>, matching
      <code>probe()</code> and <code>soundrs info --json</code>.</li>
  <li>Precision: <code>peak</code> and <code>rms</code> return f64 Python floats (RMS is no
      longer rounded through float32); fade frame factors are computed in f64.</li>
  <li>Speed and memory: contiguous NumPy inputs copy with a single memcpy; unary edits
      operate in the owned buffer (one fewer allocation/copy), trimming shrinks
      oversized backing buffers; <code>load_many</code> reuses Rayon's global pool and skips
      pool setup for one file.</li>
  <li>Agent/developer comfort: module docstring and <code>__all__</code> are exposed at
      runtime; API docs, stubs and the
      <a href="https://github.com/Neksand/sound_rs/blob/master/docs/reports/0.9.1-report.md">0.9.1 report</a>
      document the edge contracts. Tests: 110 Rust, 74 Python.</li>
</ul>
<h2 id="v090">0.9.0</h2>
<p class="kicker">Editing and level analysis</p>
<ul>
  <li>New frame-first editing and level helpers on float32 arrays: <code>trim</code>,
      <code>join</code>, <code>gain</code> (amplitude dB, <code>10 ** (db / 20)</code>),
      <code>fade</code> (linear, exact endpoints), <code>normalize</code> (linear target peak),
      <code>peak</code> and <code>rms</code> (f64 accumulation).</li>
  <li>Explicit contract: frame counts, new arrays (inputs never mutated), 1D/2D shape
      preservation, <code>join</code> channel-count checks, finite-sample validation with
      <code>SoundRsError(code="usage")</code>, empty/silent handling and float64
      <code>TypeError</code>. Bulk work releases the GIL after the input copy.</li>
  <li>Docs: new <a href="editing.html">Editing and levels</a> guide, API reference entries,
      guarantees, quickstart and FAQ editing recipes; updated comparison, migration,
      README and roadmap. Still no mixing/effects chain and no MP3/FLAC export.</li>
  <li>Tests: 7 Rust unit tests for editing math/boundaries and 9 Python boundary/integration
      tests (shape, ownership, non-contiguous arrays, validation, WAV round-trip).</li>
  <li>Status and evidence for the earlier review points:
      <a href="https://github.com/Neksand/sound_rs/blob/master/docs/reports/0.9.0-report.md">0.9.0 report</a>.</li>
</ul>
<h2 id="v082">0.8.2</h2>
<p class="kicker">Dependency security update</p>
<ul>
  <li>Updated <code>serde_json</code> from 1.0.154 to 1.0.157 for the December 2026
      RustSec advisories (RUSTSEC-2026-0649, RUSTSEC-2026-0650, RUSTSEC-2026-0659).
      No public API or behavior changes.</li>
</ul>
<h2 id="v081">0.8.1</h2>
<p class="kicker">Documentation and metadata</p>
<ul>
  <li>Rewritten README / PyPI page: quickstart, comparison with soundfile+sounddevice,
      pydub and playsound, current 2026-11-12 benchmark headline with the rows where
      sound_rs loses, and migration links.</li>
  <li>Docs site: colour accents and Python/bash syntax highlighting, current benchmark
      tables, retitled migration page, FAQ entries for playing MP3 without ffmpeg, the
      pydub trade-offs, WAV conversion and NumPy, plus social cards, JSON-LD and favicon.</li>
  <li>Repository: contributing and security guides, issue/PR templates, and a runnable
      no-device <code>examples/demo.py</code>. No runtime code changes.</li>
</ul>
<h2 id="v080">0.8.0</h2>
<p class="kicker">Opus and WebM</p>
<ul>
  <li>Decode Opus in Ogg (<code>.opus</code>, <code>.ogg</code>) and WebM/Matroska
      (<code>.webm</code>, <code>.mkv</code>) through pure-Rust <code>symphonia-opus</code>;
      no system libopus and no C build dependency.</li>
  <li>Opus supports 1–8 channels and 48 kHz; Ogg pre-skip is trimmed. WebM can retain up to
      one Opus packet (~13.5 ms) of tail audio because Matroska does not expose it.</li>
  <li>Upgrade to Symphonia 0.6.1. All nine existing decode fixtures remain byte-identical;
      MP3 and Vorbis keep their decoder-side trimming.</li>
</ul>
<h2 id="v070">0.7.0</h2>
<p class="kicker">agent metadata</p>
<ul>
  <li><code>sound_rs.probe(path)</code> returns a metadata dictionary with codec, bit depth,
      frames and duration, without decoding the whole file. Missing fields are <code>None</code>.</li>
  <li><code>play_array(..., layout="frames")</code> accepts the same <code>(frames, channels)</code>
      layout as <code>load</code>; the default remains channels-first for compatibility.</li>
</ul>
<h2 id="v060">0.6.0</h2>
<p class="kicker">agent MCP</p>
<ul>
  <li><code>soundrs mcp</code> starts a Model Context Protocol stdio server with
      <code>audio_info</code> and <code>convert</code> tools. It never opens an audio device
      and works in headless containers.</li>
  <li>The MCP server has no extra runtime dependency and is covered by a stdio integration
      test.</li>
</ul>
<h2 id="v051">0.5.1</h2>
<p class="kicker">packaging</p>
<ul>
  <li>Publish an x86_64 <code>musllinux_1_2</code> wheel and smoke-test it in Alpine; the
      wheel bundles libasound, so <code>import sound_rs</code> and decoding need no system
      packages.</li>
  <li>Release validation checks the bundled ALSA runtime instead of installing a host copy.</li>
</ul>

<h2 id="v050">0.5.0</h2>
<p class="kicker">streaming, formats, agent CLI</p>
<ul>
  <li><code>sound_rs.Decoder</code>: bounded-memory incremental reads with optional
      resampling and mono folding, iteration, <code>read()</code> and context management.</li>
  <li><code>write_bytes()</code> encodes WAV without touching disk; <code>load_many(
      on_error="skip")</code> keeps batches going past corrupt files.</li>
  <li>CLI: <code>soundrs info --json</code> and <code>soundrs convert</code>, with typed
      exit codes and no new dependencies.</li>
  <li>AIFF, CAF and ALAC-in-M4A decoding with lossless fixtures; <code>pathlib.Path</code>
      is accepted wherever a file path is taken.</li>
  <li>One MP3 decoder: Symphonia replaces minimp3 for full-file, bytes, windows and
      streaming. The 47-sample LAME/Xing offset is gone; MP3 regression uses a sample hash.
      Full-file MP3 decode is about 26% slower on the 60-second benchmark (~2,000× realtime).</li>
  <li>Continuous fed resampling with retained filter state; <code>end_feed()</code> flushes
      the tail. <code>Player.paused</code> reports pause state.</li>
  <li>Fail <code>play_file()</code> before replacing playback on an unreadable path; raise
      an error when a whole-buffer resampler cannot run; validate <code>record_to()</code>
      destinations before capture; reject <code>record()</code> outside 0…3600 seconds.</li>
  <li>Linux wheels bundle the ALSA runtime; source builds need ALSA development headers.
      Release validation checks the bundled library instead of installing one.</li>
  <li>CI runs Python 3.13, tests without the default <code>numpy</code> feature, and runs
      <code>cargo audit</code> without ignores (192 packages, no advisories).</li>
</ul>
<p class="lead">Short history. Full notes with diffs live on
<a href="https://github.com/Neksand/sound_rs/releases">GitHub Releases</a>.</p>

<h2 id="v042">0.4.2</h2>
<p class="kicker">documentation</p>
<ul>
  <li>PyPI carries the corrected README: the release line points at the current version,
      and every link is absolute so it resolves on the package page.</li>
</ul>

<h2 id="v041">0.4.1</h2>
<p class="kicker">reliability</p>
<ul>
  <li>Python inputs and container boundaries are validated before arithmetic: invalid times,
      rates, dimensions and truncated WAV headers raise <code>usage</code> or <code>io</code>
      instead of overflowing or producing a broken file.</li>
  <li>Playback lifecycle: the final written prefix is drained, a user pause survives queue
      handover, and backend faults are signalled instead of swallowed.</li>
  <li>Recording captures through a bounded ring into a collector thread; overflow and device
      faults raise instead of returning an incomplete take.</li>
  <li>Streaming resampling keeps an exact converted frame count, including the filter tail.</li>
  <li>PyO3 0.29.3 and numpy 0.29 (past the RustSec advisory range); blocking paths moved to
      <code>py.detach</code>.</li>
  <li>New checks: 31 Python tests, generated-site validation, headless benchmark mode.</li>
</ul>

<h2 id="v040">0.4.0</h2>
<p class="kicker">recording era — writing files</p>
<ul>
  <li><code>sound_rs.write(path, audio, rate, subtype=)</code> writes WAV in PCM16,
      PCM24 or float32. Arrays are <code>(frames, channels)</code>, matching
      <code>load</code>, so a load/write round-trip needs no transpose.</li>
  <li><code>Recorder.record_to(path, seconds, subtype=)</code> records and saves in one call.</li>
  <li>Non-contiguous arrays (<code>audio[:, 0]</code>) are accepted by <code>write</code> and
      <code>play_array</code> instead of raising.</li>
</ul>

<h2 id="v032">0.3.2</h2>
<p class="kicker">accuracy</p>
<ul>
  <li><code>load_bytes</code> trims AAC priming too: the MP4 edit list is read from the
      buffer, so bytes decode to the same frame count as a file.</li>
  <li><code>record(seconds)</code> never returns more than the requested frames; the extra
      device buffer at the end is cut.</li>
</ul>

<h2 id="v031">0.3.1</h2>
<p class="kicker">documentation</p>
<ul>
  <li>PyPI carries the corrected README: roadmap, and one figure for time-to-first-sound.</li>
</ul>

<h2 id="v030">0.3.0</h2>
<p class="kicker">reliability, datasets, recording</p>
<ul>
  <li>Stable error codes, mutation fuzzing, deterministic decode hashes, underrun and
      latency reporting.</li>
  <li><code>load(..., sample_rate, mono, offset, duration)</code>, <code>load_bytes</code>,
      <code>Recorder</code>, <code>Player.enqueue</code>, <code>begin_feed/feed</code>.</li>
  <li>Benchmark harness v2 and abi3 wheels for five platforms.</li>
</ul>

<h2 id="v022">0.2.2</h2>
<p class="kicker">command line</p>
<ul>
  <li><code>soundrs</code> console command: <code>play</code>, <code>info</code>,
      <code>devices</code>, <code>docs</code>, <code>--version</code>, <code>--help</code>.</li>
  <li>Documentation link in the package metadata.</li>
</ul>

<h2 id="v021">0.2.1</h2>
<p class="kicker">packaging and metadata</p>
<ul>
  <li><code>sound_rs.__version__</code>.</li>
  <li>Metadata for discovery: keywords, classifiers, documentation links; wheels and
      <code>requires-python</code> now agree on Python 3.10+.</li>
  <li>Small internal cleanups; no behaviour change.</li>
</ul>

<h2 id="v020">0.2.0</h2>
<p class="kicker">streaming player</p>
<ul>
  <li><code>Player</code> with play, pause, resume, stop, seek, volume, position, duration.</li>
  <li>Streaming decode: constant memory, ~11 ms to first sound on a 10-minute file.</li>
  <li>rubato resampler replaces linear interpolation; downsampling no longer aliases.</li>
  <li>MP3 decoded with minimp3 (1.1× faster than libsndfile, previously slower).</li>
  <li><code>load_many</code>, <code>list_devices</code>, device selection, typed stubs,
      <code>SoundRsError</code>.</li>
</ul>

<h2 id="v018">0.1.8</h2>
<p class="kicker">correctness</p>
<ul>
  <li>Gapless trimming for MP3 and OGG; AAC priming read from the MP4 edit list.</li>
  <li>Metadata without decoding; header-only duration.</li>
  <li>Playback waits for the exact device drain time instead of a fixed 100 ms.</li>
</ul>

<h2 id="v017">0.1.7</h2>
<p class="kicker">builds</p>
<ul>
  <li>Wheels for Linux, Windows and macOS across Python 3.10–3.14, published from CI.</li>
</ul>
""",
)


page(
    "404.html",
    "Page not found",
    "That page does not exist in the sound_rs documentation.",
    """
<p class="kicker">404</p>
<h1>That page does not exist.</h1>
<p class="lead">The link is broken or the page moved. Everything the docs cover is reachable
from the list on the left.</p>
<ul>
  <li><a href="index.html">Overview</a></li>
  <li><a href="quickstart.html">Quickstart</a></li>
  <li><a href="api.html">API reference</a></li>
</ul>
""",
    hidden=True,
)


page(
    "cli.html",
    "Command line",
    "The soundrs command: play a file, inspect JSON metadata, convert to WAV, edit with trim/gain/fade/normalize, run an MCP server for agents, list devices and find the docs.",
    """
<p class="kicker">03 · Start</p>
<h1>Command line</h1>
<p class="lead">Installing the package also installs <code>soundrs</code>. It exists so that a
minute after <code>pip install</code> you can check that audio works and find the docs, without
writing Python.</p>

""" + code("""
soundrs --help
""", "bash") + code("""
sound_rs — audio for Python

Usage
  soundrs <command> [options]
  soundrs play <file> [--device <name>] [--volume <0-4>]
  soundrs info <file> [--json]
  soundrs levels <file> [--json]
  soundrs convert <input> <output> [--subtype pcm16|pcm24|float32] [--sample-rate <hz>] [--mono]
  soundrs edit <input> <output> [edit options]
  soundrs mix <output> <input1> <input2> [more inputs...] [--normalize] [--subtype pcm16|pcm24|float32] [--json]
  soundrs devices
  soundrs docs
  soundrs mcp
  soundrs --version
  soundrs --help

Commands
  play     Play a file and wait until it ends.
           --device <name>   output device, see `soundrs devices`
           --volume <number> 0 to 4, default 1
  info     Sample rate, channels and duration.
           Reads the header when complete; decodes only when duration/format info is missing.
           --json            one line of JSON instead of the human output
  levels   Measure peak, RMS, decibel and ITU-R BS.1770 LUFS levels.
           --json            one line of JSON instead of the human output
  convert  Decode any supported file and write WAV, FLAC or AIFF (by extension).
           --subtype pcm16|pcm24|float32   sample format, default pcm16 (FLAC: pcm16/pcm24)
           --sample-rate <hz>              resample to this rate
           --mono                          downmix to mono
  edit     Trim, gain, fade and normalize, then write WAV, FLAC or AIFF.
           --start <s> --end <s>            trim window in seconds (end defaults to file end)
           --gain <db>                      amplitude gain in dB (10 ** (db / 20))
           --fade-in <s> --fade-out <s>     linear fades in seconds
           --normalize <peak>               scale absolute peak to this linear amplitude
           --normalize-lufs <lufs>          scale to integrated loudness in LUFS (-100..0)
           --subtype pcm16|pcm24|float32    sample format, default pcm16 (FLAC: pcm16/pcm24)
           --json                           print one JSON summary line
           Order: trim, gain, fade, normalize, normalize-lufs.
  mix      Mix two or more files and write WAV, FLAC or AIFF (by extension).
           Resamples mismatched rates to the first input's sample rate.
           --normalize                      scale the mixed peak to 1.0
           --subtype pcm16|pcm24|float32    sample format, default pcm16 (FLAC: pcm16/pcm24)
           --json                           print one JSON summary line
  devices  Output devices, one per line.
  docs     Print the documentation link.
  mcp      Run the Model Context Protocol stdio server (audio_info, audio_levels, convert, edit_audio, mix_audio).

Links
  Documentation  https://neksand.github.io/sound_rs/
  Source         https://github.com/Neksand/sound_rs
""", "text") + """
<h2 id="commands">Commands</h2>
<table>
  <tr><th>Command</th><th>What it does</th></tr>
  <tr><td class="num">soundrs play FILE</td><td>Plays a file and waits. <code>--device</code> picks an output device, <code>--volume</code> takes 0…4.</td></tr>
  <tr><td class="num">soundrs info FILE [--json]</td><td>Sample rate, channel count and duration; reads the header when complete and decodes only when duration or format information is missing. <code>--json</code> prints one machine-readable line with frames, codec and bit depth.</td></tr>
  <tr><td class="num">soundrs levels FILE [--json]</td><td>Measures peak, RMS, dBFS and ITU-R BS.1770 LUFS loudness.</td></tr>
  <tr><td class="num">soundrs convert IN OUT</td><td>Converts any supported input to WAV (streaming), FLAC or AIFF via <code>--subtype</code>, with optional <code>--sample-rate</code> and <code>--mono</code>.</td></tr>
  <tr><td class="num">soundrs edit IN OUT [options]</td><td>Decodes any supported input, applies trim, gain, fades, peak normalize and/or <code>--normalize-lufs</code>, then writes WAV, FLAC or AIFF. <code>--json</code> prints a summary.</td></tr>
  <tr><td class="num">soundrs mix OUT IN1 IN2 ...</td><td>Mixes two or more audio files (resampling mismatched rates) and writes WAV, FLAC or AIFF.</td></tr>
  <tr><td class="num">soundrs devices</td><td>Output devices, the default marked with <code>*</code>.</td></tr>
  <tr><td class="num">soundrs mcp</td><td>Starts the MCP stdio server with <code>audio_info</code>, <code>audio_levels</code>, <code>convert</code>, <code>edit_audio</code> and <code>mix_audio</code> tools.</td></tr>
  <tr><td class="num">soundrs docs</td><td>Prints the documentation URL, for scripts and <code>open $(soundrs docs)</code>.</td></tr>
  <tr><td class="num">soundrs --version</td><td>Version on one line, safe to parse.</td></tr>
</table>
<p><code>sound-rs</code> is installed as an alias of the same command.</p>

<h2 id="examples">Examples</h2>
""" + code("""
# does audio work at all?
soundrs play ~/Music/test.flac

# which device names can I pass to Player(device=...)?
soundrs devices

# what is this file before writing any code?
soundrs info podcast.m4a

# machine-readable metadata for scripts and agents
soundrs info podcast.m4a --json

# convert any supported input to WAV
soundrs convert voice.mp3 take.wav --subtype pcm24

# trim to 5-20 s, fade 0.3 s in / 1 s out, gain -3 dB, normalize to 0.9 peak
soundrs edit podcast.m4a clip.wav --start 5 --end 20 \
  --fade-in 0.3 --fade-out 1 --gain -3 --normalize 0.9 --subtype pcm24 --json
""", "bash") + code("""
$ soundrs info podcast.m4a
file         podcast.m4a
sample rate  44100 Hz
channels     2
duration     42:13.6 (2533.612 s)

$ soundrs info podcast.m4a --json
{"file":"podcast.m4a","sample_rate":44100,"channels":2,"duration_seconds":2533.612,"frames":111732289,"codec":"aac","bit_depth":null}
""", "text") + note(
        "Exit codes",
        "<code>0</code> success, <code>1</code> runtime failure (unreadable file, no device), "
        "<code>2</code> bad usage. Errors go to stderr, so the commands compose in shell "
        "pipelines.",
    ) + """
<h2 id="mcp">MCP server for AI agents</h2>
<p><code>soundrs mcp</code> speaks the Model Context Protocol over stdio. It does not open
an audio device. Tools:</p>
<ul>
  <li><code>audio_info(path)</code> — sample rate, channels, duration, frames, codec and bit depth as JSON text.</li>
  <li><code>audio_levels(path)</code> — peak, RMS, dBFS, ITU-R BS.1770 LUFS, frames and duration.</li>
  <li><code>convert(input, output, subtype=, sample_rate=, mono=)</code> — convert any supported file to WAV (streaming), FLAC or AIFF with optional resampling and mono downmix.</li>
  <li><code>edit_audio(input, output, subtype=, start_seconds=, end_seconds=, gain_db=, fade_in_seconds=, fade_out_seconds=, normalize_peak=, normalize_lufs=)</code> — decode, apply trim → gain → fade → normalize → LUFS normalize, write WAV/FLAC/AIFF and return a JSON summary.</li>
  <li><code>mix_audio(inputs, output, gains_db=, normalize=, subtype=)</code> — mix two or more audio files and write WAV, FLAC or AIFF.</li>
</ul>
""" + code("""
{
  "mcpServers": {
    "sound_rs": {
      "command": "soundrs",
      "args": ["mcp"]
    }
  }
}
""", "json") + """
<p>This works without an audio device, so it is suitable for containers and coding agents.
The MCP client launches the server; paths are local to that process.</p>

<h2 id="install-check">Checking an install</h2>
<p>After <code>pip install sound_rs</code>:</p>
""" + code("""
soundrs --version      # e.g. soundrs 0.9.2
soundrs devices        # a device list means the audio backend loaded
soundrs play test.wav  # actual output
""", "bash") + """
<p>If any of these fail with an import or library error, the audio backend did not load — see
<a href="faq.html">Troubleshooting</a>. Decoding and <code>soundrs info</code> do not need an
output device at all.</p>
""",
)


page(
    "datasets.html",
    "Datasets and ML",
    "Load audio for machine learning: one call to resample to 16 kHz mono, parallel decoding across cores, and honest memory numbers.",
    """
<p class="kicker">08 · Guides</p>
<h1>Datasets and ML</h1>
<p class="lead">Most dataset code wants the same thing: 16 kHz, mono, one array per
file, as fast as the machine allows. That is one call.</p>

<h2 id="one-call">One call</h2>
""" + code("""
import glob
import sound_rs

paths = sorted(glob.glob("dataset/**/*.flac", recursive=True))
clips = sound_rs.load_many(paths, sample_rate=16000, mono=True)

for audio, rate in clips[:3]:
    print(audio.shape, rate)        # (frames, 1), 16000
""") + """
<p><code>load_many</code> decodes in parallel with the GIL released. On two FLAC files the
harness measures 168 ms against 301 ms for a <code>soundfile</code> loop; the gap grows with
file count until the cores are saturated.</p>

<h2 id="single">One file, converted</h2>
""" + code("""
import sound_rs

audio, rate = sound_rs.load(
    "clip.m4a",
    sample_rate=16000,   # resampled with an anti-aliasing filter
    mono=True,           # channels averaged
)
assert audio.dtype == "float32" and audio.ndim == 2
""") + """
<p>The order is fixed: fold channels first, then resample. Resampling before folding would do
the same work twice on stereo.</p>

<h2 id="window">A window, not the whole file</h2>
""" + code("""
# first 10 seconds at 16 kHz, without decoding the rest
audio, rate = sound_rs.load("lecture.m4a", duration=10.0, sample_rate=16000)

# 30 s starting at 5 minutes
audio, rate = sound_rs.load("lecture.m4a", offset=300.0, duration=30.0)
""") + note(
        "Windows come from the streaming reader",
        "<code>offset</code> uses packet timestamps and trims leading decoded frames. "
        "A bounded duration stops decoding after the requested window; seek accuracy and "
        "the work needed to reach it depend on the codec/container.",
    ) + """
<h2 id="streaming">A file larger than memory</h2>
""" + code("""
import sound_rs

with sound_rs.Decoder("lecture.m4a", block_frames=4800,
                       sample_rate=16000, mono=True) as decoder:
    for block in decoder:
        feed(block)          # (4800, 1) float32, bounded memory
""") + """
<p><code>Decoder</code> keeps one container reader and resampler alive and returns
<code>(frames, channels)</code> blocks. <code>read(n)</code> asks for an explicit size;
iteration uses <code>block_frames</code>. The final block is shorter, and EOF returns an
empty array.</p>

<h2 id="memory">Memory</h2>
<table>
  <tr><th>Task</th><th>Sample payload / observation</th></tr>
  <tr><td>Decode 10 min 44.1 kHz stereo to float32</td><td class="num">About 212 MB of audio</td></tr>
  <tr><td>Return 10 min as 16 kHz mono</td><td class="num">38.4 MB of returned samples</td></tr>
  <tr><td>Stream the same file for playback</td><td>Bounded one-second ring plus overhead; historical 43 MB RSS</td></tr>
</table>
<p>Returned sample size is not peak RAM: decoding, channel conversion and resampling can
temporarily retain larger source and destination buffers together.</p>
<p>Resampling to 16 kHz mono is not just faster downstream — it is 5× less memory than
keeping 44.1 kHz stereo.</p>

<h2 id="threads">Choosing the thread count</h2>
""" + code("""
clips = sound_rs.load_many(paths, threads=4)   # explicit
clips = sound_rs.load_many(paths)              # one worker per core
""") + """
<p>Decoding is CPU-bound, so the ceiling is the core count. Feeding more threads than cores
does not help; the benchmark's scaling scenario measures 1, 2, 4 and 8 workers.</p>

<h2 id="not">When not to use this</h2>
<ul>
  <li><strong>Training on the fly</strong> — decode once and store the arrays; repeated
      decoding of the same file is wasted CPU.</li>
  <li><strong>Huge corpora</strong> — <code>load_many</code> returns everything at once. For a
      corpus larger than RAM, use <code>Decoder</code> or call <code>load</code> per file
      inside your own batching.</li>
  <li><strong>Augmentation and feature extraction</strong> — not implemented. This library
      gets you clean float32 audio; the DSP belongs to your framework.</li>
</ul>
""",
)

page(
    "recording.html",
    "Recording",
    "Record from a microphone with sound_rs: input devices, start/stop, fixed-length captures, macOS permissions, and writing a WAV.",
    """
<p class="kicker">09 · Guides</p>
<h1>Recording</h1>
<p class="lead">The mirror of playback: one input stream, float32 samples, and the same error
contract.</p>

""" + code("""
import sound_rs

print(sound_rs.list_input_devices())     # [(0, 'MacBook Pro Microphone', True)]

with sound_rs.Recorder() as recorder:
    audio, rate = recorder.record(5.0)   # five seconds
print(audio.shape, rate)                 # (240000, 1) 48000
""") + """
<h2 id="devices">Devices</h2>
<p><code>list_input_devices()</code> returns <code>(index, name, is_default)</code>. Pass the
name to the constructor:</p>
""" + code("""
recorder = sound_rs.Recorder(device="MacBook Pro Microphone")
print(recorder.device, recorder.sample_rate, recorder.channels)
""") + """
<p>The rate and channel count are whatever the device reports; the library does not resample
on input. Folding to mono does not change the rate:</p>
""" + code("""
import sound_rs

mono = audio.mean(axis=1, keepdims=True)     # still at the captured sample rate
""") + """
<h2 id="start-stop">start and stop</h2>
<p><code>record(seconds)</code> is the convenient form. For an open-ended take, use
<code>start()</code> and <code>stop()</code>:</p>
""" + code("""
recorder = sound_rs.Recorder()
recorder.start()
input("press enter to stop")
audio, rate = recorder.stop()
""") + """
<h2 id="wav">Writing a WAV</h2>
<p>Use the same frames-first float32 layout as <code>load</code>:</p>
""" + code("""
import sound_rs

with sound_rs.Recorder() as recorder:
    audio, rate = recorder.record(3.0)
sound_rs.write("take.wav", audio, rate, subtype="pcm16")
""") + warn(
        "Microphone permission",
        "macOS and Windows ask for microphone access the first time. A denied permission "
        "raises <code>SoundRsError</code> with <code>code == 'device'</code>; there is no "
        "silent fallback.",
    ) + """
<h2 id="save">Saving a take</h2>
""" + code("""
import sound_rs

with sound_rs.Recorder() as recorder:
    recorder.record_to("take.wav", 5.0, subtype="pcm24")
""") + """
<p>By default <code>record_to</code> captures the take in memory, then writes it. Pass
<code>streaming=True</code> to encode chunks to a temporary file while recording, so memory
stays bounded; the header is finalized and the temp file renamed into place only on success.
On overflow, device faults or write errors the temp file is removed and an existing
destination is left untouched. For preprocessing or another destination, record to an array
and use <code>sound_rs.write</code>, which writes the same
<code>(frames, channels)</code> layout that <code>load</code> returns.</p>
""" + code("""
with sound_rs.Recorder() as recorder:
    recorder.record_to("long-take.wav", 300.0, subtype="pcm24", streaming=True)
""") + """
<p>The input ring is still one second; a fault still raises and never returns a successful
partial take.</p>
""" + code("""
import sound_rs

audio, rate = sound_rs.Recorder().record(5.0)
sound_rs.write("take.wav", audio, rate, subtype="float32")
""") + """
<h2 id="limits">Limits</h2>
<ul>
  <li>Create, use and destroy the recorder on its original thread.</li>
  <li><code>record(seconds)</code> accepts a finite value in 0…3600 seconds. Anything outside
      raises <code>SoundRsError(code="usage")</code> instead of clamping; use
      <code>start()</code>/<code>stop()</code> for longer takes.</li>
  <li>Capture starts when the device delivers its first buffer. Startup latency can make a
      timed take shorter than requested; the recorder does not add frames to hide it.</li>
  <li>The callback writes to a bounded input ring (normally one second, at most 4 MiB).
      A collector thread stores the take outside the audio callback. The in-memory path
      (<code>record()</code>, <code>stop()</code>, <code>record_to(streaming=False)</code>)
      is limited to 230 M float32 samples (920 MB of payload, roughly 40 minutes at 48 kHz
      stereo); <code>streaming=True</code> writes chunks to disk instead and is bounded by the
      classic RIFF WAV size limit. This is not a cap on total process memory or a hard
      real-time guarantee.</li>
  <li>Input overflow invalidates the take with <code>code="stalled"</code>, the storage limit
      or allocation failure uses <code>unsupported</code>, and a backend failure uses
      <code>device</code>. The library does not return a successful partial take after these
      faults. <code>stop()</code> drains the final callback and joins the collector with the
      GIL released.</li>
  <li><code>record_to()</code> validates the destination path, subtype and RIFF size before
      capture starts, so a bad argument does not cost a failed take. With
      <code>streaming=True</code> it writes to a temp file and renames on success; failures
      remove the temp and leave an existing destination untouched.</li>
  <li>No resampling, mixing or effects on input — capture is raw device audio.</li>
  <li>Playback and recording use independent streams. Simultaneous access depends on backend
      and device support; there is no shared clock or synchronization guarantee.</li>
</ul>
""",
)

page(
    "writing.html",
    "Writing WAV files",
    "Write frames-first float32 arrays as PCM16, PCM24 or float32 WAV; understand clipping, validation, errors and memory limits.",
    """
<p class="kicker">10 · Guides</p>
<h1>Writing WAV files</h1>
<p class="lead"><code>write</code> saves a float32 array as a WAV file. It accepts the
<code>(frames, channels)</code> layout returned by <code>load</code>, or a one-dimensional
mono array. It requires NumPy.</p>

""" + code("""
import sound_rs

audio, rate = sound_rs.load("source.flac")
sound_rs.write("copy.wav", audio, rate, subtype="pcm24")
""") + """
<h2 id="subtypes">Subtypes and sample values</h2>
<table>
  <tr><th>Subtype</th><th>Encoding</th><th>Bytes per sample</th></tr>
  <tr><td class="num">pcm16</td><td>Signed 16-bit PCM (default)</td><td class="num">2</td></tr>
  <tr><td class="num">pcm24</td><td>Signed 24-bit PCM</td><td class="num">3</td></tr>
  <tr><td class="num">float32</td><td>32-bit IEEE float</td><td class="num">4</td></tr>
</table>
<p>All three accept finite float32 samples and clip values outside −1…1. Integer PCM
quantizes the samples; no dither is added. Strided and read-only arrays are accepted through
a checked copy. Float64 input is rejected rather than converted silently.</p>

<h2 id="errors">Validation and errors</h2>
<p>The destination must have a <code>.wav</code> extension, the rate must be positive, and
the channel count and byte rate must fit the WAV header. Invalid values or unsupported
subtypes raise <code>SoundRsError(code="usage")</code> before opening the destination.
File creation/write failures use <code>code="io"</code>; Python dtype or integer conversion
can raise <code>TypeError</code> or <code>OverflowError</code>.</p>
<p>An existing destination is overwritten. Writes are not atomic: an I/O failure can leave
an incomplete file. The format is classic RIFF WAV, not RF64; files beyond its size limits
are rejected.</p>

<h2 id="recording">Saving a recording</h2>
""" + code("""
import sound_rs

with sound_rs.Recorder() as recorder:
    recorder.record_to("take.wav", 5.0, subtype="pcm16")
""") + """
<p><code>record_to</code> captures into memory and then calls the WAV writer; pass
<code>streaming=True</code> to encode chunks to a temporary file during capture, with bounded
memory. See <a href="recording.html#limits">capture limits</a>.</p>

<h2 id="streaming">Incremental writing: WavWriter</h2>
<p>For output built in chunks, <code>sound_rs.WavWriter</code> writes a placeholder header,
appends encoded frames with one small buffer and rewrites the final RIFF/data sizes on
<code>close()</code>. Use it as a context manager; leaving the block finalizes the file (it
also best-effort finalizes when dropped). Each <code>write(audio)</code> validates channel
count, complete frames, finite samples and the classic RIFF size limit before writing.
I/O failures raise <code>SoundRsError(code="io")</code>. A crash before
<code>close()</code> leaves an incomplete file; write to a temp path and rename yourself if
you need crash-atomic replacement.</p>
""" + code("""
import sound_rs

with sound_rs.WavWriter("long.wav", 48000, 2, "pcm24") as writer:
    for block in blocks:                  # (frames, 2) float32
        writer.write(block)
print(writer.frames, writer.closed)
""") + """
<h2 id="memory">Memory and concurrency</h2>
<p><code>write</code> copies the input and builds the complete encoded WAV buffer before
writing it; budget for the array, copied samples and encoded bytes together. Use
<code>WavWriter</code> or <code>record_to(streaming=True)</code> for bounded-memory writing.
Encoding and file I/O release the GIL after Python array preparation. Compressed output is
not implemented.</p>
""",
)

page(
    "editing.html",
    "Editing and levels",
    "Frame-first audio editing in Python with sound_rs: trim, join, gain in dB, linear fade, normalize, peak and RMS — shape preservation, validation and worked examples.",
    """
<p class="kicker">10 · Guides</p>
<h1>Editing and levels</h1>
<p class="lead">Seven frame-first helpers for float32 arrays: trim, join, gain, fade,
normalize, peak and rms. Explicit units, new arrays, no hidden mutation, finite-input
validation.</p>

<h2 id="model">The model</h2>
<ul>
  <li><strong>Inputs</strong> are float32 arrays in the layout <code>load</code> returns:
      1D mono <code>(frames,)</code> or 2D <code>(frames, channels)</code>. A 3D array, an
      integer/float64 array or a non-array raises <code>TypeError</code>.</li>
  <li><strong>Units are frames.</strong> Lengths and indices are frame counts, not seconds.
      Convert with <code>int(seconds * rate)</code> when you have a rate.</li>
  <li><strong>Ownership:</strong> every helper returns a new array and never modifies its
      inputs. 1D input stays 1D; 2D input stays 2D. <code>join</code> returns 1D only when
      every input is 1D.</li>
  <li><strong>Validation:</strong> non-finite samples (NaN or ±Inf) anywhere in the input,
      invalid ranges, invalid gains or invalid targets raise
      <code>SoundRsError(code="usage")</code>. Float64 arrays remain a <code>TypeError</code>.</li>
  <li><strong>Empty audio is valid</strong> for trim, fade, gain and normalize (they return
      an empty array with the right shape); <code>peak</code> and <code>rms</code> return
      <code>0.0</code>. <code>join([])</code> is a usage error.</li>
  <li><strong>Bulk work releases the GIL</strong> after the array is copied into Rust.</li>
</ul>
<table>
  <tr><th>Function</th><th>Result</th><th>Changes input?</th></tr>
  <tr><td class="num">trim(audio, start=0, end=None)</td><td>new array, same layout</td><td>no</td></tr>
  <tr><td class="num">join(arrays)</td><td>new array, 1D or 2D by inputs</td><td>no</td></tr>
  <tr><td class="num">gain(audio, db)</td><td>new array, same layout</td><td>no</td></tr>
  <tr><td class="num">fade(audio, fade_in=0, fade_out=0)</td><td>new array, same layout</td><td>no</td></tr>
  <tr><td class="num">normalize(audio, target_peak=1.0)</td><td>new array, same layout</td><td>no</td></tr>
  <tr><td class="num">peak(audio)</td><td>float, max |sample|</td><td>no</td></tr>
  <tr><td class="num">rms(audio)</td><td>float, root mean square</td><td>no</td></tr>
</table>

<h2 id="trim">trim</h2>
<p><code>trim(audio, start=0, end=None)</code> keeps the half-open frame range
<code>[start, end)</code>; <code>end</code> defaults to the frame count. The range must satisfy
<code>0 &lt;= start &lt;= end &lt;= frames</code>. Empty ranges are valid and preserve the
channel count.</p>
""" + code("""
import sound_rs

audio, rate = sound_rs.load("interview.flac")
intro = sound_rs.trim(audio, 0, int(5 * rate))            # first 5 s
answer = sound_rs.trim(audio, int(12.5 * rate), int(30 * rate))
print(intro.shape, answer.shape)
""") + """
<h2 id="join">join</h2>
<p><code>join([clip_a, clip_b, ...])</code> concatenates clips in order. All inputs must have
the same channel count; a 1D mono clip and a <code>(frames, 1)</code> array share channel
count 1. The result is 1D only when every input is 1D, otherwise 2D
<code>(total_frames, channels)</code>. Pass a sequence (list or tuple); a bare NumPy array
raises <code>usage</code> rather than flattening its rows.</p>
""" + code("""
intro = sound_rs.fade(intro, int(0.3 * rate), int(0.5 * rate))
answer = sound_rs.fade(answer, int(0.2 * rate), int(0.5 * rate))
episode = sound_rs.join([intro, answer])
print(episode.shape, len(episode) == len(intro) + len(answer))
""") + warn(
        "Channel counts must match",
        "Joining a 2-channel array with a 3-channel array, or an empty list, raises "
        "<code>SoundRsError(code=\"usage\")</code>.",
    ) + """
<h2 id="gain">gain</h2>
<p><code>gain(audio, db)</code> multiplies every sample by <code>10 ** (db / 20)</code>,
i.e. amplitude decibels. <code>+6.02 dB</code> doubles, <code>−6.02 dB</code> halves and
<code>0 dB</code> returns a copy. There is no clipping in the helper; samples outside −1…1
are clipped only when <code>write()</code> encodes integer WAV. Non-finite <code>db</code> or
a result that would overflow float32 raises <code>usage</code>.</p>
""" + code("""
quieter = sound_rs.gain(episode, -3.0)      # −3 dB
""") + """
<h2 id="fade">fade</h2>
<p><code>fade(audio, fade_in=0, fade_out=0)</code> applies a linear fade over the first
<code>fade_in</code> and last <code>fade_out</code> frames. The two lengths must not overlap:
<code>fade_in + fade_out &lt;= frames</code>. For <code>N &gt; 1</code> frames the factors are
<code>i / (N − 1)</code> for fade-in and <code>(N − 1 − k) / (N − 1)</code> for fade-out, so
both curves hit exactly <code>0</code> and <code>1</code>. A one-frame fade mutes that frame.
All channels share the same frame factor.</p>
""" + code("""
faded = sound_rs.fade(episode, int(0.25 * rate), int(1.0 * rate))
""") + """
<h2 id="normalize">normalize</h2>
<p><code>normalize(audio, target_peak=1.0)</code> scales by one factor so the largest absolute
sample equals <code>target_peak</code> within float32 rounding (linear amplitude). Silent
audio has peak 0 and is returned unchanged as a copy; no division by zero occurs. The default
target is full scale 1.0; <code>0.9</code> leaves headroom and
<code>10 ** (-1 / 20)</code> is −1 dBFS. <code>target_peak</code> must be finite and positive
in the float32 range.</p>
""" + code("""
balanced = sound_rs.normalize(episode, 0.9)
""") + """
<h2 id="levels">peak and rms</h2>
<p><code>peak(audio)</code> returns the maximum absolute sample across every frame and
channel, preserving the exact float32 sample value; <code>rms(audio)</code> returns
<code>sqrt(mean(sample²))</code> over all samples, accumulated in f64 and returned with f64
precision (not rounded back to float32). Both return a Python float, <code>0.0</code> for
empty audio, and raise <code>usage</code> for non-finite input. They are sample level
measurements, not a loudness standard (LUFS) and not per-channel arrays.</p>
""" + code("""
import math
import sound_rs

peak = sound_rs.peak(balanced)
rms = sound_rs.rms(balanced)
print(peak, rms, 20 * math.log10(peak) if peak else float("-inf"))
""") + note(
        "dBFS conversion",
        "<code>peak</code> and <code>rms</code> are linear amplitudes. Convert to dBFS with "
        "<code>20 * log10(value)</code> in your own code when needed.",
    ) + """
<h2 id="workflow">A complete edit</h2>
""" + code("""
import sound_rs

audio, rate = sound_rs.load("raw.flac")                       # (frames, channels)
a = sound_rs.trim(audio, int(2 * rate), int(9 * rate))
b = sound_rs.trim(audio, int(15 * rate), int(20 * rate))
clip = sound_rs.join([a, b])
clip = sound_rs.fade(clip, int(0.3 * rate), int(0.8 * rate))
clip = sound_rs.gain(clip, -1.5)
clip = sound_rs.normalize(clip, 0.9)
print(clip.dtype, clip.shape, sound_rs.peak(clip), sound_rs.rms(clip))
sound_rs.write("edit.wav", clip, rate, subtype="pcm24")
""") + """
<h2 id="limits">What editing does not cover</h2>
<ul>
  <li><strong>Whole array in memory.</strong> These helpers operate on decoded float32 arrays;
      there is no streaming editor and no incremental WAV writer yet.</li>
  <li><strong>No mixing, effects, time-stretch/pitch or filtering.</strong> Only linear
      fade, gain, trim, join, normalize and level measurement.</li>
  <li><strong>WAV output only.</strong> Compression to MP3/FLAC is not included; see
      <a href="writing.html">Writing WAV files</a> and <a href="formats.html">Formats</a>.</li>
  <li><strong>No atomic file writes.</strong> Editing returns arrays; writing them follows the
      <a href="writing.html#errors">write validation and failure rules</a>.</li>
</ul>
<p>API signatures are in the <a href="api.html#trim">API reference</a>. For migration from
other libraries see <a href="migration.html#pydub">Coming from pydub</a>.</p>
""",
)

page(
    "guarantees.html",
    "Guarantees",
    "sound_rs error contracts, thread ownership, regression checks, memory limits and the boundaries of device and security validation.",
    """
<p class="kicker">11 · Reference</p>
<h1>Guarantees</h1>
<p class="lead">A library is trustworthy when its promises are written down and tested. This is
the list, and the ones that are deliberately not on it.</p>

<h2 id="errors">Errors</h2>
<p>Library failures use <code>sound_rs.SoundRsError</code> (a <code>RuntimeError</code>) with a
stable <code>.code</code>. Python argument conversion can raise <code>TypeError</code> or
<code>OverflowError</code>; float64 arrays are rejected rather than silently converted.</p>
<table>
  <tr><th>Code</th><th>Meaning</th></tr>
  <tr><td class="num">io</td><td>The file could not be opened, read or written.</td></tr>
  <tr><td class="num">format</td><td>The container or codec was not understood, or no audio was decodable.</td></tr>
  <tr><td class="num">device</td><td>No output/input device, open failure or reported backend fault.</td></tr>
  <tr><td class="num">stalled</td><td>Playback/feed made no progress, or the recording collector could not keep up.</td></tr>
  <tr><td class="num">unsupported</td><td>The build lacks a feature (NumPy) or hit a documented limit.</td></tr>
  <tr><td class="num">usage</td><td>Invalid values, WAV dimensions or call order, for example <code>feed()</code> before <code>begin_feed()</code>.</td></tr>
</table>
<p>Codes are part of the API: renaming one is a breaking change.</p>

<h2 id="panics">No panics on bad input</h2>
<p>The contract is to report malformed input without a panic crossing the Python boundary.
Regression coverage in
<code>cargo test</code> includes mutating every committed fixture ~200 times per file (bit flips,
truncation, appended noise) and by feeding random bytes; every case must return <code>Ok</code>
with finite samples or a non-empty error. This bounded test corpus is not exhaustive fuzzing
or proof that arbitrary untrusted media is safe.</p>

<h2 id="threads">Threads and the GIL</h2>
<ul>
  <li>Bulk decoding/writing, playback waits, feed backpressure and timed capture waits release
      the GIL. Python array preparation, player joins and device teardown can still hold it.</li>
  <li>Create, use and destroy each <code>Player</code> or <code>Recorder</code> on the same
      thread. Sequential cross-thread use is also invalid.</li>
  <li>Separate threads can own separate instances, subject to backend/device sharing limits.</li>
</ul>

<h2 id="determinism">Determinism</h2>
<p><code>tests/decode_regression.py</code> checks exact dimensions/rates for fifteen fixtures,
SHA-256 hashes of rounded samples for the lossless and MP3 fixtures, and an RMS tolerance for
Opus (decoder output can move by a few LSB between CPU architectures). Missing fixtures fail.
fixtures fail the check. These are regression bounds, not a guarantee that every sample change
is detected or that decoder output is bit-identical across CPUs and dependency versions.</p>

<h2 id="memory">Memory</h2>
<ul>
  <li>Streaming playback uses a one-second ring; container, decoder, filter and process
      memory are additional. This bounds playback buffering, not total process RSS.</li>
  <li><code>load</code> retains its result plus decoding/conversion temporaries;
      <code>load_many</code> retains the whole batch. The initial reservation ceiling is not
      a total decode-memory limit.</li>
  <li>Recording limits the in-memory path to 230 M samples (920 MB), with ring/process
      overhead additional. <code>record_to(streaming=True)</code> and <code>WavWriter</code>
      hold only small buffers but must fit the classic RIFF WAV size limit.
      <code>write</code> and non-streaming <code>record_to</code> also build an encoded WAV buffer.</li>
  <li>Historical streaming and soak RSS measurements are observations on one system;
      <a href="benchmarks.html">benchmark results</a> are not memory guarantees.</li>
</ul>

<h2 id="quality">Audio quality</h2>
<ul>
  <li>Resampling uses rubato's FFT resampler: a 20 kHz tone downsampled to 24 kHz is filtered
      below 10% of its level instead of folding back as an alias.</li>
  <li>Encoder-delay/padding metadata is used when available; all MP3 paths use one Symphonia
      decoder, and AAC can retain tail padding. See <a href="formats.html#gapless">format limits</a>.</li>
  <li>The committed MP3 fixture aligns with ffmpeg at lag 0; the historical minimp3 run had a
      47-sample offset. WAV/FLAC PCM is identical, and AAC agrees within 8·10⁻⁸ on the fixture.
      These are fixture results, not universal codec guarantees.</li>
</ul>

<h2 id="editing">Editing and levels</h2>
<ul>
  <li><strong>Units:</strong> lengths and indices are frames. <code>trim</code> uses the
      half-open range <code>[start, end)</code> with
      <code>0 &lt;= start &lt;= end &lt;= frames</code>; <code>fade</code> lengths must be
      non-negative and sum to at most the frame count.</li>
  <li><strong>Ownership and shape:</strong> every helper returns a new float32 array and never
      mutates its inputs. 1D mono stays 1D and 2D <code>(frames, channels)</code> stays 2D;
      <code>join</code> returns 1D only when all inputs are 1D, and requires a matching
      channel count across inputs.</li>
  <li><strong>Empty and silent input:</strong> empty arrays are valid for trim, join members,
      gain, fade and normalize; <code>peak</code> and <code>rms</code> return <code>0.0</code>.
      <code>normalize</code> returns silent input unchanged as a copy and never divides by
      zero. <code>join([])</code> is a <code>usage</code> error.</li>
  <li><strong>Finite samples:</strong> NaN and ±Infinity anywhere in an editing input raise
      <code>SoundRsError(code="usage")</code>. Float64 and other non-float32 arrays raise
      <code>TypeError</code>. <code>gain</code> uses amplitude decibels
      (<code>10 ** (db / 20)</code>); <code>normalize</code> takes a finite positive linear
      <code>target_peak</code> representable in float32; <code>rms</code> accumulates in f64.</li>
  <li><strong>Memory:</strong> editing works on whole decoded arrays and returns new arrays;
      it is not a streaming editor and adds no constant-memory claim. Bulk arithmetic releases
      the GIL after copying the input. There are no effects, mixing graph or compressed-format
      export.</li>
</ul>

<h2 id="not">What is not promised</h2>
<ul>
  <li><strong>A latency figure.</strong> Latency depends on the OS, the device and its buffer;
      <code>Player.latency</code> reports what the backend measured, nothing more.</li>
  <li><strong>Zero glitches or a complete glitch counter.</strong> <code>Player.underruns</code>
      counts ring starvation after playback starts. Callback lock contention produces silence
      without updating this counter; backend/device glitches are not fully observable.</li>
  <li><strong>Real-time safety of the Python API.</strong> Calling <code>feed()</code> from
      Python is fine, but Python's scheduler is not a real-time scheduler.</li>
  <li><strong>Bit-identical output across decoders.</strong> Different MP3 decoders trim delay
      differently; fixture comparisons do not establish equivalence for every file.</li>
</ul>
""",
)
