#!/usr/bin/env python3
"""Render the README method comparison figures from a still image.

The generator resizes the source image to 216 × 384 with the same resize,
grayscale conversion, and dithering functions the CLI uses, fixes the random
seed for reproducibility, and writes one grayscale and one color sheet to
`docs/images/`.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from video_dithering import apply_dithering  # noqa: E402

DEFAULT_SOURCE = REPO_ROOT / 'docs' / 'source' / 'coco_val2017_000000292908.jpg'
DEFAULT_OUTPUT_DIR = REPO_ROOT / 'docs' / 'images'
DEFAULT_SEED = 42
GRID_COLUMNS = 4
GRID_ROWS = 2
TILE_WIDTH = 216
TILE_HEIGHT = 384
GRID_GAP = 8
LEFT_MARGIN = 16
RIGHT_MARGIN = 16
TOP_MARGIN = 46
BOTTOM_MARGIN = 16
CANVAS_WIDTH = (
    LEFT_MARGIN + GRID_COLUMNS * TILE_WIDTH + (GRID_COLUMNS - 1) * GRID_GAP + RIGHT_MARGIN
)
CANVAS_HEIGHT = TOP_MARGIN + GRID_ROWS * TILE_HEIGHT + (GRID_ROWS - 1) * GRID_GAP + BOTTOM_MARGIN
TITLE_POSITION = (LEFT_MARGIN, 14)
TITLE_FONT_SIZE = 16
INFO_FONT_SIZE = TITLE_FONT_SIZE
LABEL_FONT_SIZE = 12
LABEL_INSET = 8
LABEL_PAD_X = 7
LABEL_PAD_Y = 4
LABEL_RADIUS = 4

BACKGROUND_COLOR = (13, 17, 23)
TILE_BORDER_COLOR = (48, 54, 61)
LABEL_FILL_COLOR = (22, 27, 34)
LABEL_BORDER_COLOR = (48, 54, 61)
TEXT_COLOR = (230, 237, 243)
MUTED_TEXT_COLOR = (110, 118, 129)

Font = ImageFont.FreeTypeFont | ImageFont.ImageFont


def _method_specs(seed: int) -> tuple[tuple[str, str, dict[str, Any]], ...]:
    """Return the label, method name, and keyword arguments for each tile."""
    return (
        ('Floyd-Steinberg', 'floyd_steinberg', {}),
        ('Atkinson', 'atkinson', {}),
        ('Jarvis-Judice-Ninke', 'jarvis_judice_ninke', {}),
        ('Sierra', 'sierra', {}),
        ('Sierra Lite', 'sierra_lite', {}),
        ('Ordered (Bayer 4x4)', 'ordered', {'matrix_size': 4}),
        ('Random', 'random', {'seed': seed}),
    )


def _load_font(size: int) -> Font:
    """Load the scalable default font, falling back on older Pillow releases."""
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _to_rgb(image: np.ndarray, is_color: bool) -> Image.Image:
    """Convert a grayscale or BGR dithering result to a PIL RGB image."""
    if is_color:
        return Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    return Image.fromarray(image).convert('RGB')


def _render_tiles(
    image: np.ndarray,
    is_color: bool,
    seed: int,
) -> list[tuple[str, np.ndarray]]:
    """Return the original tile and the seven dithered tiles for one mode."""
    resized = cv2.resize(image, (TILE_WIDTH, TILE_HEIGHT))
    source = resized if is_color else cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    tiles: list[tuple[str, np.ndarray]] = [('Original', source)]
    for label, method, kwargs in _method_specs(seed):
        dithered = apply_dithering(source, method, is_color=is_color, **kwargs)
        tiles.append((label, dithered))
    return tiles


def _draw_label(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    label: str,
    font: Font,
) -> None:
    """Draw a rounded label pill with its text at the given tile coordinates."""
    left, top, right, bottom = draw.textbbox((0, 0), label, font=font)
    text_width = int(round(right - left))
    text_height = int(round(bottom - top))
    pill_width = text_width + 2 * LABEL_PAD_X
    pill_height = text_height + 2 * LABEL_PAD_Y
    draw.rounded_rectangle(
        (x, y, x + pill_width - 1, y + pill_height - 1),
        radius=LABEL_RADIUS,
        fill=LABEL_FILL_COLOR,
        outline=LABEL_BORDER_COLOR,
        width=1,
    )
    draw.text(
        (x + LABEL_PAD_X - left, y + LABEL_PAD_Y - top),
        label,
        font=font,
        fill=TEXT_COLOR,
    )


def _draw_info(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: Font,
    ink_top: int,
) -> None:
    """Draw right-aligned metadata text with its ink top on `ink_top`."""
    left, top, right, _bottom = draw.textbbox((0, 0), text, font=font)
    text_width = right - left
    x = CANVAS_WIDTH - RIGHT_MARGIN - text_width - left
    y = ink_top - top
    draw.text((x, y), text, font=font, fill=MUTED_TEXT_COLOR)


def _draw_panel(
    tiles: Sequence[tuple[str, np.ndarray]],
    *,
    is_color: bool,
    source_name: str,
    seed: int,
) -> Image.Image:
    """Compose one comparison sheet from eight tiles."""
    canvas = Image.new('RGB', (CANVAS_WIDTH, CANVAS_HEIGHT), BACKGROUND_COLOR)
    draw = ImageDraw.Draw(canvas)
    title_font = _load_font(TITLE_FONT_SIZE)
    info_font = _load_font(INFO_FONT_SIZE)
    label_font = _load_font(LABEL_FONT_SIZE)

    heading = 'Color' if is_color else 'Grayscale'
    palette_note = '8-color palette' if is_color else 'black and white'
    info = f'{source_name} · {TILE_WIDTH} x {TILE_HEIGHT} · {palette_note} · random seed {seed}'
    _left, title_top, _right, _bottom = draw.textbbox(TITLE_POSITION, heading, font=title_font)
    draw.text(TITLE_POSITION, heading, font=title_font, fill=TEXT_COLOR)
    _draw_info(draw, info, info_font, int(title_top))

    for index, (label, tile) in enumerate(tiles):
        column = index % GRID_COLUMNS
        row = index // GRID_COLUMNS
        x = LEFT_MARGIN + column * (TILE_WIDTH + GRID_GAP)
        y = TOP_MARGIN + row * (TILE_HEIGHT + GRID_GAP)
        draw.rectangle(
            (x - 1, y - 1, x + TILE_WIDTH, y + TILE_HEIGHT),
            outline=TILE_BORDER_COLOR,
            width=1,
        )
        canvas.paste(_to_rgb(tile, is_color), (x, y))
        _draw_label(draw, x + LABEL_INSET, y + LABEL_INSET, label, label_font)

    return canvas


def generate_showcase(
    source: Path = DEFAULT_SOURCE,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    seed: int = DEFAULT_SEED,
) -> tuple[Path, Path]:
    """Render the grayscale and color comparison sheets.

    Args:
        source: Path to the still image to dither.
        output_dir: Directory that receives the two PNG sheets.
        seed: Non-negative seed passed to random dithering.

    Returns:
        The paths of the written grayscale and color PNG files.

    Raises:
        SystemExit: If the source image cannot be read.
        ValueError: If `seed` is not a non-negative integer.
    """
    image = cv2.imread(str(source))
    if image is None:
        raise SystemExit(f'Error: could not read source image: {source}')
    output_dir.mkdir(parents=True, exist_ok=True)

    grayscale_path = output_dir / 'method-comparison-grayscale.png'
    color_path = output_dir / 'method-comparison-color.png'
    for is_color, path in ((False, grayscale_path), (True, color_path)):
        tiles = _render_tiles(image, is_color, seed)
        panel = _draw_panel(
            tiles,
            is_color=is_color,
            source_name=source.name,
            seed=seed,
        )
        panel.save(path, optimize=True)
    return grayscale_path, color_path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line options for the showcase generator."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--source',
        type=Path,
        default=DEFAULT_SOURCE,
        help='still image to dither (default: the bundled COCO val2017 image)',
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help='directory for the generated PNG sheets (default: docs/images)',
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=DEFAULT_SEED,
        help='seed for random dithering (default: 42)',
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Generate the showcase sheets from the command line."""
    args = parse_args(argv)
    try:
        grayscale_path, color_path = generate_showcase(
            args.source,
            args.output_dir,
            args.seed,
        )
    except ValueError as exc:
        raise SystemExit(f'Error: {exc}') from exc
    print(f'Wrote {grayscale_path}')
    print(f'Wrote {color_path}')


if __name__ == '__main__':
    main()
