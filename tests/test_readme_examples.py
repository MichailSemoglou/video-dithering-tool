"""Validate the command-line examples shown in README.md."""

import os
import re
import shlex
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from video_dithering import (  # noqa: E402
    _parse_cli_times,
    _validate_cli_values,
    parse_arguments,
)

README_PATH = Path(__file__).resolve().parent.parent / 'README.md'
COMMAND_PATTERN = re.compile(r'^python video_dithering\.py\s+(.+)$', re.MULTILINE)


class TestReadmeExamples(unittest.TestCase):
    """Validate the CLI commands shown in README.md."""

    def test_cli_examples_parse_and_validate(self):
        """Validate that every README CLI example parses and passes validation."""
        readme = README_PATH.read_text(encoding='utf-8')
        matches = list(COMMAND_PATTERN.finditer(readme))
        self.assertGreaterEqual(len(matches), 20)
        for match in matches:
            arguments = shlex.split(match.group(1), comments=True)
            line_number = readme.count('\n', 0, match.start()) + 1
            with (
                self.subTest(line=line_number, command=match.group(0)),
                patch.object(sys, 'argv', ['video_dithering.py', *arguments]),
            ):
                args = parse_arguments()
                _validate_cli_values(args)
                _parse_cli_times(args)
