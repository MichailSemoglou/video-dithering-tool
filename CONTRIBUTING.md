# Contributing to the video dithering tool

The maintainer develops and maintains this project and welcomes bug reports and feature suggestions from anyone.

## Report an issue

- Use the [issue templates](https://github.com/MichailSemoglou/video-dithering-tool/issues/new/choose) to report a bug or suggest a feature. For a bug report, include the package version, your environment (operating system, Python version, and FFmpeg version when MP4 export is involved), the exact command, and a minimal reproducer.
- Report security vulnerabilities privately as described in [SECURITY.md](SECURITY.md). Do not open a public issue for a vulnerability.
- Follow the [Code of Conduct](CODE_OF_CONDUCT.md) in every project space.

## Development setup

You need Python 3.10 or higher, Git, and FFmpeg on `PATH` for direct MP4 export and the clean installation check. On Linux, OpenCV may also need `libgl1`.

Clone the repository to run the tests locally, for example to reproduce a bug, or to work on the project as the maintainer.

```bash
git clone https://github.com/MichailSemoglou/video-dithering-tool.git
cd video-dithering-tool
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

On Windows, activate the environment with `.venv\Scripts\activate`. The `dev` extra installs pytest, coverage, mypy, types-tqdm, ruff, build, and twine. `pyproject.toml` is the only dependency source; there is no `requirements.txt`.

To run the installed tool without development tools, use `python -m pip install .` and run `video-dithering --help`.

## Local checks

The full local gate, which the maintainer runs before merging a change, is:

```bash
make check
```

`make check` runs the same checks as CI in the same order. It detects `python3` or `python`; pass `PYTHON=...` to choose a specific interpreter, for example `make check PYTHON=python3.12`. The individual commands are:

```bash
python -m coverage run -m pytest
python -m coverage report --fail-under=100
python -m ruff check .
python -m ruff format --check .
python -m pytest video_dithering.py README.md tests/test_readme_examples.py
python -m mypy video_dithering.py scripts/check_install.py scripts/generate_showcase.py
python scripts/check_install.py
```

The last command builds the sdist and wheel, runs `twine check`, installs the wheel in a fresh virtual environment, runs `video-dithering --help`, exports a short generated clip to PNG, GIF, and MP4, and runs the test suite against the installed package. It needs FFmpeg, ffprobe, and network access to install runtime dependencies. Pass `--dist-dir dist` to reuse artifacts that have already been built.

The FFmpeg integration test in `tests/test_video_dithering.py` runs when `ffmpeg` and `ffprobe` are on `PATH` and is skipped otherwise. CI installs FFmpeg in the test matrix and the clean installation job. The pytest configuration treats warnings as errors, collects module and README doctests, and reports the slowest tests.

## Project standards

- New behavior and every bug fix include tests. The test suite covers `video_dithering.py` with branch coverage, and `coverage report` stays at 100%.
- Public API and CLI behavior stay compatible unless the change is explicitly breaking and documented in the changelog. Random behavior remains reproducible through `seed` or `--seed`.
- Public modules, classes, functions, and methods have Google-style docstrings, including `Args`, `Returns`, `Raises`, and complexity `Notes` where relevant. Ruff `D` rules enforce the convention.
- Algorithms, specifications, and software documentation are cited with IEEE numbered citations from `REFERENCES.md`, adding a new IEEE reference entry when a source is not listed.
- Type hints are complete and strict `mypy` clean. `video_dithering.py` is a flat module shipped with `typing_marker/video_dithering/py.typed`; the marker stays in sync with the `pyproject.toml` package-data mapping.
- Formatting uses `python -m ruff format .`. Ruff checks rule families E, W, F, I, B, SIM, C90 (maximum complexity 15), and D with line length 100 and single quotes.
- `README.md` is updated when commands, options, or the Python API change, and `CHANGELOG.md` for user-visible changes. Changelog entries describe behavior relative to the previous release and omit internal process details.
- Sample videos, generated `frames/`, `dist/`, `build/`, caches, virtual environments, credentials, and personal data are not committed.

## Pull requests

Only the maintainer opens pull requests, commits, and merges changes into `main`. Pull requests with code from anyone else are not accepted. If you want to suggest a fix or a feature, open an issue first; the maintainer decides whether and how to implement it.

Changes made by the maintainer are released under the [MIT License](LICENSE).
