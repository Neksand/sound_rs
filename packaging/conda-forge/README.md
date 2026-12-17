# conda-forge recipe

`recipe.yaml` is the v1 conda-forge recipe for `sound-rs`, submitted to
[conda-forge/staged-recipes](https://github.com/conda-forge/staged-recipes).
It builds from the PyPI sdist with maturin, bundles third-party license metadata with
`cargo-bundle-licenses`, and depends on `numpy` (arrays) and, on Linux, `alsa-lib`
(playback/recording through cpal).

When releasing a new version, update `context.version` and `source.sha256` from the
new PyPI sdist (`pip download --no-binary sound_rs` or the PyPI JSON API) before
opening the staged-recipes PR; after the feedstock exists, conda-forge bots handle
updates.
