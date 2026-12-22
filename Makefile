PYTHON ?= $(shell command -v python3 2>/dev/null || command -v python)

.PHONY: check

check:
	$(PYTHON) -m coverage run -m pytest
	$(PYTHON) -m coverage report --fail-under=100
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check .
	$(PYTHON) -m pytest video_dithering.py README.md tests/test_readme_examples.py
	$(PYTHON) -m mypy video_dithering.py scripts/check_install.py scripts/generate_showcase.py
	$(PYTHON) scripts/check_install.py
