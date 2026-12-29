# Changelog

All notable changes to this project are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.2.1] - 2026-12-29

### Added

- `cross-platform-smoke` CI jobs test macOS and Windows on Python 3.12.
  Each job installs FFmpeg through Homebrew or Chocolatey, runs
  `python -m pytest`, and checks the `video-dithering --help` entry point.

### Changed

- Minimum dependency versions in `pyproject.toml` are now
  `opencv-python>=5.1.0.95`, `numpy>=2.2.6`, `Pillow>=12.3.0`,
  `pytest>=9.2.0`, and `mypy>=2.5.0`.
- GitHub Actions workflows use `actions/checkout@v7`,
  `actions/setup-python@v7`, `actions/upload-artifact@v7`, and
  `actions/download-artifact@v8`.
- The README documents the Ubuntu Python 3.10–3.14 test matrix and the
  Python 3.12 smoke jobs on macOS and Windows, and notes that other OS and
  Python combinations are untested.

### Fixed

- Fixed a strict `mypy` assignment error in `random_dither` under NumPy 2.6
  type stubs. The dithered output is unchanged.

## [1.2.0] - 2026-12-22

### Added

- Sierra Lite error-diffusion dithering is available as `sierra_lite` in
  `apply_dithering` and through the `--method` CLI option, bringing the tool to
  seven algorithms.
- Method comparison images in the README show a still from COCO val2017
  image 000000292908 (CC BY 2.0) rendered with each of the seven algorithms at
  a fixed resolution and palette, in grayscale and color. Random dithering uses
  seed 42, and `scripts/generate_showcase.py` regenerates both images.
- Passing a `.mp4` path to `-o/--output` without `--gif` encodes an H.264 MP4
  directly through FFmpeg, copying the source audio track through when present
  and trimming it to the exported video duration. Output width and height after
  `--scale` must be even for `yuv420p`; PNG and GIF exports accept odd sizes
  and do not call FFmpeg. When FFmpeg is not on `PATH`, the error names
  `ffmpeg`.
- `--start` and `--duration` select a section of the input, given in seconds
  or `MM:SS` format.
- `--scale N` enlarges dithered frames by an integer factor with
  nearest-neighbor interpolation after dithering. PNG, GIF, and MP4 exports
  apply it.
- When `--frames` stops before the end of the input, the tool prints a notice
  reporting how many frames were left unprocessed.
- Random dithering is reproducible with the `--seed` CLI option or the
  `seed` argument of `random_dither`. Runs without a seed keep drawing fresh
  randomness.
- The package ships a `py.typed` marker so type checkers use the inline
  annotations in `video_dithering.py`.
- `REFERENCES.md` lists the algorithm papers, attribution notes, software
  documentation, and format specifications behind the tool in IEEE numbered
  citation format.

### Changed

- Installation instructions now install the package with `pip install .`
  (or `pip install -e ".[dev]"` for development). The separate
  `requirements.txt` file is removed, and `pyproject.toml` is the only
  dependency source.
- `--fps` now defaults to the source video’s frame rate for GIF timing, MP4
  output, and the printed PNG assembly command. Pass `--fps` to override it;
  sources without a readable frame rate fall back to 30 fps.
- GIF export writes frames one at a time instead of keeping every frame in
  memory, so memory use no longer scales with the frame count. Frames still
  map exactly onto the dithering palette without `palettegen` re-quantization.
- README now explains that input decoding follows the installed OpenCV build,
  lists MP4, AVI, MOV, MKV, WMV, and FLV as common examples, and documents
  FFmpeg 7.1.1 as the tested version for direct MP4 export.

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
  before nearest-color matching.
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
