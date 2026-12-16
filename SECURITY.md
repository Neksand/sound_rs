# Security policy

`sound_rs` parses audio files in native code, so malformed or hostile files are
treated as a trust boundary: parsing errors raise `SoundRsError` instead of
panicking across the FFI boundary.

## Reporting a vulnerability

Please report security issues privately through GitHub:

<https://github.com/Neksand/sound_rs/security/advisories/new>

Include the affected version, platform, a minimal file or input if possible, and
the steps to reproduce. Do not open a public issue for a crash or out-of-bounds
read before a fix is available.

The latest release is the supported version. After a fix is released, the report
can be disclosed through the advisory.
