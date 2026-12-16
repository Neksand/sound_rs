# Contributing

Bug reports, format fixtures, docs fixes and focused pull requests are welcome.

## Before you start

- For a bug: open an issue with the smallest file or code that reproduces it
  (see the issue templates). If the file is not sensitive, attach it.
- For a new feature or API change: open an issue first so the scope and
  invariants can be agreed before code is written. `sound_rs` deliberately
  stays small — see [AGENTS.md](AGENTS.md) for the project invariants.

## Development setup

Requirements: Rust stable, Python 3.10+, and on Linux the ALSA development headers.

```bash
python -m venv .venv
source .venv/bin/activate
pip install maturin numpy
maturin develop --release
```

## Checks to run

```bash
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test
maturin develop --release
python tests/smoke.py
python tests/decode_regression.py
python -m unittest discover -s tests -p 'test_*.py'
python docs/check_api.py
python docs/check_site.py
```

Hardware playback/recording tests are opt-in: `SOUND_RS_PLAY=1 python tests/smoke.py`.
Do not report them as passed unless you ran them on a machine with an audio device.

## Changing the public API

Every registered function, class and member must stay in sync across three places:

1. the Rust implementation and registration in `src/`,
2. the type stub `sound_rs.pyi`,
3. the documentation page in `docs/_content.py`.

Then rebuild and commit the generated docs:

```bash
python3 docs/_build.py
python docs/check_api.py
python docs/check_site.py
```

CI checks that `docs/` is unchanged after a rebuild, so generated HTML, Markdown,
`llms.txt`, `search.json` and `sitemap.xml` belong in the same commit.

## Benchmarks

```bash
python bench/run.py --compare --no-audio   # reproducible device-free subset
```

Report the machine, Python version and date with any number you share, and keep
rows where `sound_rs` is slower.

## Pull requests

- Keep the change focused; one concern per PR.
- Add the smallest test that fails without your change.
- Update `sound_rs.pyi`, `docs/_content.py` and the [changelog page](https://neksand.github.io/sound_rs/changelog.html)
  when behavior or the public surface changes.
- Describe what you ran and what you did not run (especially device tests).

Be kind and specific in reviews and issues.
