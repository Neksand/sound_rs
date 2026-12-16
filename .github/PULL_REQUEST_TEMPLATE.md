## Summary

<!-- What changes, and why? Link the issue if there is one. -->

## Checks

- [ ] `cargo fmt --all -- --check`
- [ ] `cargo clippy --all-targets -- -D warnings`
- [ ] `cargo test`
- [ ] `python tests/smoke.py`
- [ ] `python tests/decode_regression.py`
- [ ] `python -m unittest discover -s tests -p 'test_*.py'`
- [ ] `python docs/check_api.py` and `python docs/check_site.py`

Public API changed?

- [ ] `sound_rs.pyi` updated
- [ ] `docs/_content.py` updated and `python3 docs/_build.py` rerun
- [ ] Device tests run, or noted as not run
