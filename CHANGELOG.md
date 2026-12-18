# Changelog

All notable changes to this project are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.1.0] - 2026-12-18

### Added

- `pyproject.toml` with project metadata, project URLs, runtime and
  development dependencies, `requires-python = ">=3.10"`, and a
  `video-dithering` console entry point registered to `video_dithering:main`.
- GitHub Actions CI workflow that runs the test suite and `mypy` on Python
  3.10–3.14 for every push and pull request.
- Sierra (Sierra-3) error-diffusion dithering, available as `sierra` in
  `apply_dithering` and through the `--method` CLI option.
- `video_dithering.__version__`, read from installed package metadata so the
  version declared in `pyproject.toml` is the single source of truth.
- Tests covering `process_video`, GIF output naming, numeric option
  validation, and the missing-input and zero-frame exit paths.
- Expanded tests to 100% statement and branch coverage of `video_dithering.py`,
  with `coverage` added to the `dev` extra and a 100% threshold enforced in CI.

### Changed

- `process_video` returns the number of exported frames and reports errors on
  stderr. Argument validation errors also go to stderr.
- The minimum supported Python version is now 3.10 in `pyproject.toml` and
  the README installation step.
- `requirements.txt` no longer lists the standard-library `argparse` package.

### Fixed

- The CLI exits with status 1 when the input cannot be opened, no frames are
  processed, or a PNG frame cannot be written, instead of printing `Done!` and
  exiting 0.
- Negative `--threshold-variance` and `--gif-loop` values are rejected during
  argument validation.
- PNG export removes stale `frame_*.png` files after the new frames are
  written, so shorter re-runs do not leave old frames behind.

## [1.0.1] - 2026-07-01

### Fixed

- Fixed `ordered_dither` ignoring the Bayer threshold for palettes with more
  than two colors. The threshold is now applied as a Bayer-derived offset
  before nearest-color matching, following the generalized ordered dithering
  method in Ulichney (1987).
- Fixed `ordered_dither` computing tile-repeat counts from the requested
  `matrix_size` instead of the actual Bayer matrix dimensions. Any
  `matrix_size` outside `{2, 4}` falls back to an 8x8 matrix, and using the
  requested size to size the tiling produced thresholds smaller than the
  image, breaking the `img > thresholds` broadcast.

### Changed

- Added type hints and Google-style docstrings throughout `video_dithering.py`.
- Vectorized `ordered_dither` and `random_dither` for performance.
- Wrapped video capture release in a `try`/`finally` block for resource safety.
- Added input validation for width, height, and frame count in `main`.

## [1.0.0] - 2025-10-20

### Added

- Initial release: a command-line tool implementing five dithering
  algorithms (Floyd-Steinberg, Atkinson, Jarvis-Judice-Ninke, ordered,
  random) with PNG-frame and GIF video export.
