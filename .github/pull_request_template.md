> Only the maintainer opens pull requests in this repository. Pull requests with code from anyone else are not accepted; open an issue to report a bug or suggest a feature instead.

## What changed

Describe the change and the user-visible behavior.

## Why

Explain the problem or motivation. Link related issues.

## How tested

List the commands you ran and their results. Include the platforms or FFmpeg versions that matter.

## Checklist

- [ ] `make check` passes locally.
- [ ] Tests cover new behavior and error paths, and coverage stays at 100% for `video_dithering.py`.
- [ ] Public docstrings use Google style with Args, Returns, Raises, and complexity Notes where relevant.
- [ ] Ruff lint and format checks pass, and strict mypy passes.
- [ ] README and CHANGELOG are updated for user-visible changes.
- [ ] The build, twine check, and clean-environment install check pass (`python scripts/check_install.py`).
- [ ] No videos, generated frames, build artifacts, secrets, or personal data are included.
