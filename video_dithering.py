#!/usr/bin/env python3
"""Video Dithering Tool.

A command-line tool for applying dithering effects to video files, supporting
both grayscale and color processing with seven dithering algorithms:
Floyd-Steinberg [1], Atkinson, Jarvis-Judice-Ninke [2], Sierra (Sierra-3),
Sierra Lite, ordered (Bayer) [3], and random dithering.
Output is a sequence of PNG frames, a palette-exact animated GIF, or an
H.264 MP4 video with audio copied through when FFmpeg is available.

Citations use the numbered IEEE reference list in REFERENCES.md.

Author: Michail Semoglou
License: MIT
"""

from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys
import tempfile
from contextlib import suppress
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as package_version
from typing import Any, BinaryIO, Dict, List, Optional, Protocol, Tuple, cast

import cv2
import numpy as np
from PIL import GifImagePlugin, Image
from tqdm import tqdm


def _resolve_version() -> str:
    """Resolve the installed package version with a source-checkout fallback."""
    try:
        return package_version('video-dithering-tool')
    except PackageNotFoundError:
        return '0+unknown'


__version__ = _resolve_version()

Color = Tuple[int, int, int]

DEFAULT_COLOR_PALETTE: List[Color] = [
    (0, 0, 0),
    (255, 255, 255),
    (255, 0, 0),
    (0, 255, 0),
    (0, 0, 255),
    (255, 255, 0),
    (255, 0, 255),
    (0, 255, 255),
]


def _validate_image(image: np.ndarray, is_color: bool) -> None:
    """Validate an image array for dithering or GIF conversion.

    Args:
        image: Image array to validate.
        is_color: Whether the image is expected to be color BGR.

    Raises:
        TypeError: If `image` is not a NumPy array.
        ValueError: If `image` is empty, has the wrong shape for
            `is_color`, or does not have dtype uint8.
    """
    if not isinstance(image, np.ndarray):
        raise TypeError('image must be a numpy.ndarray')
    if image.dtype != np.uint8:
        raise ValueError(f'image must have dtype uint8, got {image.dtype}')
    if image.size == 0:
        raise ValueError('image must contain at least one pixel')
    if is_color:
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError('color image must have shape (height, width, 3)')
    elif image.ndim != 2:
        raise ValueError('grayscale image must have shape (height, width)')


def _validate_dither_strength(dither_strength: float) -> None:
    """Validate that the error-diffusion strength lies in [0.0, 1.0]."""
    if not 0.0 <= dither_strength <= 1.0:
        raise ValueError('dither_strength must be between 0.0 and 1.0')


def _palette_array(palette: List[Color]) -> np.ndarray:
    """Validate a BGR palette and return it as a float32 array."""
    if not palette:
        raise ValueError('palette must contain at least one color')
    try:
        palette_array = np.asarray(palette, dtype=np.float32)
    except (TypeError, ValueError):
        raise ValueError('palette must be a sequence of (B, G, R) triples') from None
    if palette_array.ndim != 2 or palette_array.shape[1] != 3:
        raise ValueError('palette must be a sequence of (B, G, R) triples')
    if not np.all(np.isfinite(palette_array)):
        raise ValueError('palette colors must be finite numbers')
    if np.any(palette_array < 0) or np.any(palette_array > 255):
        raise ValueError('palette colors must be between 0 and 255')
    return palette_array


def _nearest_palette_color(
    pixel: np.ndarray,
    palette_array: np.ndarray,
) -> np.ndarray:
    """Return the palette color closest to `pixel` by squared BGR distance."""
    differences = palette_array - pixel
    distances = np.sum(differences * differences, axis=1)
    nearest_index = int(np.argmin(distances))
    return np.array(palette_array[nearest_index], dtype=np.float32)


def floyd_steinberg_dither(
    image: np.ndarray,
    dither_strength: float = 1.0,
    is_color: bool = False,
    palette: Optional[List[Color]] = None,
) -> np.ndarray:
    """Apply Floyd-Steinberg error-diffusion dithering [1].

    Error diffusion propagates each pixel's quantization error to its
    unvisited neighbors, so pixels are processed in raster order; this
    sequential dependency is why the loop below is not vectorized.

    Args:
        image: Grayscale (height, width) or color BGR (height, width, 3)
            array of dtype uint8.
        dither_strength: Fraction of the quantization error diffused to
            neighboring pixels, in the range 0.0 to 1.0.
        is_color: Whether `image` is a color (BGR) image rather than
            grayscale.
        palette: Candidate BGR colors to quantize to when `is_color` is
            True. Defaults to `DEFAULT_COLOR_PALETTE` when not provided.

    Returns:
        The dithered image as a uint8 array with the same shape as `image`.

    Raises:
        TypeError: If `image` is not a NumPy array.
        ValueError: If `image` is empty, has the wrong shape for
            `is_color`, or does not have dtype uint8, or if
            `dither_strength` is outside 0.0 to 1.0, or if `palette` is
            empty or contains invalid colors.

    Notes:
        Complexity is O(H * W * P) time for a color image of height H and
        width W with P palette colors, and O(H * W) time for grayscale.
        Working memory is O(H * W) for the float32 image copy.
    """
    _validate_image(image, is_color)
    _validate_dither_strength(dither_strength)
    if palette is None:
        palette = DEFAULT_COLOR_PALETTE

    img = image.astype(np.float32)
    if is_color:
        _floyd_steinberg_color(img, dither_strength, _palette_array(palette))
    else:
        _floyd_steinberg_grayscale(img, dither_strength)
    return np.clip(img, 0, 255).astype(np.uint8)


def _floyd_steinberg_color(
    img: np.ndarray,
    dither_strength: float,
    palette_array: np.ndarray,
) -> None:
    """Diffuse Floyd-Steinberg error across a float32 BGR image in place."""
    h, w, _ = img.shape
    for y in range(h):
        for x in range(w):
            old_pixel = img[y, x].copy()
            new_pixel = _nearest_palette_color(old_pixel, palette_array)
            img[y, x] = new_pixel
            error = (old_pixel - new_pixel) * dither_strength

            if x + 1 < w:
                img[y, x + 1] += error * 7 / 16
            if y + 1 < h:
                if x > 0:
                    img[y + 1, x - 1] += error * 3 / 16
                img[y + 1, x] += error * 5 / 16
                if x + 1 < w:
                    img[y + 1, x + 1] += error * 1 / 16


def _floyd_steinberg_grayscale(img: np.ndarray, dither_strength: float) -> None:
    """Diffuse Floyd-Steinberg error across a float32 grayscale image in place."""
    h, w = img.shape
    for y in range(h):
        for x in range(w):
            old_pixel = img[y, x]
            new_value = 255 if old_pixel > 128 else 0
            img[y, x] = new_value
            error = (old_pixel - new_value) * dither_strength

            if x + 1 < w:
                img[y, x + 1] += error * 7 / 16
            if y + 1 < h:
                if x > 0:
                    img[y + 1, x - 1] += error * 3 / 16
                img[y + 1, x] += error * 5 / 16
                if x + 1 < w:
                    img[y + 1, x + 1] += error * 1 / 16


def atkinson_dither(
    image: np.ndarray,
    dither_strength: float = 1.0,
    is_color: bool = False,
    palette: Optional[List[Color]] = None,
) -> np.ndarray:
    """Apply Atkinson error-diffusion dithering.

    Atkinson dithering is attributed to Bill Atkinson; the kernel follows
    the description in [4]. Like Floyd-Steinberg, this diffuses only a
    fraction (6/8) of each pixel's error to a fixed neighborhood, which
    produces less smearing at the cost of more contrast loss. The sequential
    error propagation is why the loop below is not vectorized.

    Args:
        image: Grayscale (height, width) or color BGR (height, width, 3)
            array of dtype uint8.
        dither_strength: Fraction of the quantization error diffused to
            neighboring pixels, in the range 0.0 to 1.0.
        is_color: Whether `image` is a color (BGR) image rather than
            grayscale.
        palette: Candidate BGR colors to quantize to when `is_color` is
            True. Defaults to `DEFAULT_COLOR_PALETTE` when not provided.

    Returns:
        The dithered image as a uint8 array with the same shape as `image`.

    Raises:
        TypeError: If `image` is not a NumPy array.
        ValueError: If `image` is empty, has the wrong shape for
            `is_color`, or does not have dtype uint8, or if
            `dither_strength` is outside 0.0 to 1.0, or if `palette` is
            empty or contains invalid colors.

    Notes:
        Complexity is O(H * W * P) time for a color image of height H and
        width W with P palette colors, and O(H * W) time for grayscale.
        Working memory is O(H * W) for the float32 image copy.
    """
    _validate_image(image, is_color)
    _validate_dither_strength(dither_strength)
    if palette is None:
        palette = DEFAULT_COLOR_PALETTE

    img = image.astype(np.float32)
    if is_color:
        _atkinson_color(img, dither_strength, _palette_array(palette))
    else:
        _atkinson_grayscale(img, dither_strength)
    return np.clip(img, 0, 255).astype(np.uint8)


def _atkinson_color(
    img: np.ndarray,
    dither_strength: float,
    palette_array: np.ndarray,
) -> None:
    """Diffuse Atkinson error across a float32 BGR image in place."""
    h, w, _ = img.shape
    for y in range(h):
        for x in range(w):
            old_pixel = img[y, x].copy()
            new_pixel = _nearest_palette_color(old_pixel, palette_array)
            img[y, x] = new_pixel
            error = (old_pixel - new_pixel) * dither_strength / 8

            if x + 1 < w:
                img[y, x + 1] += error
            if x + 2 < w:
                img[y, x + 2] += error
            if y + 1 < h:
                if x > 0:
                    img[y + 1, x - 1] += error
                img[y + 1, x] += error
                if x + 1 < w:
                    img[y + 1, x + 1] += error
            if y + 2 < h:
                img[y + 2, x] += error


def _atkinson_grayscale(img: np.ndarray, dither_strength: float) -> None:
    """Diffuse Atkinson error across a float32 grayscale image in place."""
    h, w = img.shape
    for y in range(h):
        for x in range(w):
            old_pixel = img[y, x]
            new_value = 255 if old_pixel > 128 else 0
            img[y, x] = new_value
            error = (old_pixel - new_value) * dither_strength / 8

            if x + 1 < w:
                img[y, x + 1] += error
            if x + 2 < w:
                img[y, x + 2] += error
            if y + 1 < h:
                if x > 0:
                    img[y + 1, x - 1] += error
                img[y + 1, x] += error
                if x + 1 < w:
                    img[y + 1, x + 1] += error
            if y + 2 < h:
                img[y + 2, x] += error


def jarvis_judice_ninke_dither(
    image: np.ndarray,
    dither_strength: float = 1.0,
    is_color: bool = False,
    palette: Optional[List[Color]] = None,
) -> np.ndarray:
    """Apply Jarvis-Judice-Ninke error-diffusion dithering [2].

    Diffuses error across a wider 5x3 neighborhood than Floyd-Steinberg,
    producing smoother gradients at a higher computational cost. The
    sequential error propagation is why the loop below is not vectorized.

    Args:
        image: Grayscale (height, width) or color BGR (height, width, 3)
            array of dtype uint8.
        dither_strength: Fraction of the quantization error diffused to
            neighboring pixels, in the range 0.0 to 1.0.
        is_color: Whether `image` is a color (BGR) image rather than
            grayscale.
        palette: Candidate BGR colors to quantize to when `is_color` is
            True. Defaults to `DEFAULT_COLOR_PALETTE` when not provided.

    Returns:
        The dithered image as a uint8 array with the same shape as `image`.

    Raises:
        TypeError: If `image` is not a NumPy array.
        ValueError: If `image` is empty, has the wrong shape for
            `is_color`, or does not have dtype uint8, or if
            `dither_strength` is outside 0.0 to 1.0, or if `palette` is
            empty or contains invalid colors.

    Notes:
        Complexity is O(H * W * P) time for a color image of height H and
        width W with P palette colors, and O(H * W) time for grayscale.
        Working memory is O(H * W) for the float32 image copy.
    """
    _validate_image(image, is_color)
    _validate_dither_strength(dither_strength)
    if palette is None:
        palette = DEFAULT_COLOR_PALETTE

    img = image.astype(np.float32)
    if is_color:
        _jarvis_judice_ninke_color(img, dither_strength, _palette_array(palette))
    else:
        _jarvis_judice_ninke_grayscale(img, dither_strength)
    return np.clip(img, 0, 255).astype(np.uint8)


def _jarvis_judice_ninke_color(
    img: np.ndarray,
    dither_strength: float,
    palette_array: np.ndarray,
) -> None:
    """Diffuse Jarvis-Judice-Ninke error across a float32 BGR image in place."""
    h, w, _ = img.shape
    for y in range(h):
        for x in range(w):
            old_pixel = img[y, x].copy()
            new_pixel = _nearest_palette_color(old_pixel, palette_array)
            img[y, x] = new_pixel
            error = (old_pixel - new_pixel) * dither_strength

            if x + 1 < w:
                img[y, x + 1] += error * 7 / 48
            if x + 2 < w:
                img[y, x + 2] += error * 5 / 48
            if y + 1 < h:
                if x > 1:
                    img[y + 1, x - 2] += error * 3 / 48
                if x > 0:
                    img[y + 1, x - 1] += error * 5 / 48
                img[y + 1, x] += error * 7 / 48
                if x + 1 < w:
                    img[y + 1, x + 1] += error * 5 / 48
                if x + 2 < w:
                    img[y + 1, x + 2] += error * 3 / 48
            if y + 2 < h:
                if x > 1:
                    img[y + 2, x - 2] += error * 1 / 48
                if x > 0:
                    img[y + 2, x - 1] += error * 3 / 48
                img[y + 2, x] += error * 5 / 48
                if x + 1 < w:
                    img[y + 2, x + 1] += error * 3 / 48
                if x + 2 < w:
                    img[y + 2, x + 2] += error * 1 / 48


def _jarvis_judice_ninke_grayscale(
    img: np.ndarray,
    dither_strength: float,
) -> None:
    """Diffuse Jarvis-Judice-Ninke error across a float32 grayscale image in place."""
    h, w = img.shape
    for y in range(h):
        for x in range(w):
            old_pixel = img[y, x]
            new_value = 255 if old_pixel > 128 else 0
            img[y, x] = new_value
            error = (old_pixel - new_value) * dither_strength

            if x + 1 < w:
                img[y, x + 1] += error * 7 / 48
            if x + 2 < w:
                img[y, x + 2] += error * 5 / 48
            if y + 1 < h:
                if x > 1:
                    img[y + 1, x - 2] += error * 3 / 48
                if x > 0:
                    img[y + 1, x - 1] += error * 5 / 48
                img[y + 1, x] += error * 7 / 48
                if x + 1 < w:
                    img[y + 1, x + 1] += error * 5 / 48
                if x + 2 < w:
                    img[y + 1, x + 2] += error * 3 / 48
            if y + 2 < h:
                if x > 1:
                    img[y + 2, x - 2] += error * 1 / 48
                if x > 0:
                    img[y + 2, x - 1] += error * 3 / 48
                img[y + 2, x] += error * 5 / 48
                if x + 1 < w:
                    img[y + 2, x + 1] += error * 3 / 48
                if x + 2 < w:
                    img[y + 2, x + 2] += error * 1 / 48


def sierra_dither(
    image: np.ndarray,
    dither_strength: float = 1.0,
    is_color: bool = False,
    palette: Optional[List[Color]] = None,
) -> np.ndarray:
    """Apply Sierra (Sierra-3) error-diffusion dithering.

    Sierra dithering is attributed to Frankie Sierra; the kernel follows
    the description in [4]. Diffuses error across a 5x3 neighborhood with
    weights totaling 32, giving smoother gradients than Floyd-Steinberg
    while preserving more detail than Jarvis-Judice-Ninke. The sequential
    error propagation is why the loop below is not vectorized.

    Args:
        image: Grayscale (height, width) or color BGR (height, width, 3)
            array of dtype uint8.
        dither_strength: Fraction of the quantization error diffused to
            neighboring pixels, in the range 0.0 to 1.0.
        is_color: Whether `image` is a color (BGR) image rather than
            grayscale.
        palette: Candidate BGR colors to quantize to when `is_color` is
            True. Defaults to `DEFAULT_COLOR_PALETTE` when not provided.

    Returns:
        The dithered image as a uint8 array with the same shape as `image`.

    Raises:
        TypeError: If `image` is not a NumPy array.
        ValueError: If `image` is empty, has the wrong shape for
            `is_color`, or does not have dtype uint8, or if
            `dither_strength` is outside 0.0 to 1.0, or if `palette` is
            empty or contains invalid colors.

    Notes:
        Complexity is O(H * W * P) time for a color image of height H and
        width W with P palette colors, and O(H * W) time for grayscale.
        Working memory is O(H * W) for the float32 image copy.
    """
    _validate_image(image, is_color)
    _validate_dither_strength(dither_strength)
    if palette is None:
        palette = DEFAULT_COLOR_PALETTE

    img = image.astype(np.float32)
    if is_color:
        _sierra_color(img, dither_strength, _palette_array(palette))
    else:
        _sierra_grayscale(img, dither_strength)
    return np.clip(img, 0, 255).astype(np.uint8)


def _sierra_color(
    img: np.ndarray,
    dither_strength: float,
    palette_array: np.ndarray,
) -> None:
    """Diffuse Sierra error across a float32 BGR image in place."""
    h, w, _ = img.shape
    for y in range(h):
        for x in range(w):
            old_pixel = img[y, x].copy()
            new_pixel = _nearest_palette_color(old_pixel, palette_array)
            img[y, x] = new_pixel
            error = (old_pixel - new_pixel) * dither_strength

            if x + 1 < w:
                img[y, x + 1] += error * 5 / 32
            if x + 2 < w:
                img[y, x + 2] += error * 3 / 32
            if y + 1 < h:
                if x > 1:
                    img[y + 1, x - 2] += error * 2 / 32
                if x > 0:
                    img[y + 1, x - 1] += error * 4 / 32
                img[y + 1, x] += error * 5 / 32
                if x + 1 < w:
                    img[y + 1, x + 1] += error * 4 / 32
                if x + 2 < w:
                    img[y + 1, x + 2] += error * 2 / 32
            if y + 2 < h:
                if x > 0:
                    img[y + 2, x - 1] += error * 2 / 32
                img[y + 2, x] += error * 3 / 32
                if x + 1 < w:
                    img[y + 2, x + 1] += error * 2 / 32


def _sierra_grayscale(img: np.ndarray, dither_strength: float) -> None:
    """Diffuse Sierra error across a float32 grayscale image in place."""
    h, w = img.shape
    for y in range(h):
        for x in range(w):
            old_pixel = img[y, x]
            new_value = 255 if old_pixel > 128 else 0
            img[y, x] = new_value
            error = (old_pixel - new_value) * dither_strength

            if x + 1 < w:
                img[y, x + 1] += error * 5 / 32
            if x + 2 < w:
                img[y, x + 2] += error * 3 / 32
            if y + 1 < h:
                if x > 1:
                    img[y + 1, x - 2] += error * 2 / 32
                if x > 0:
                    img[y + 1, x - 1] += error * 4 / 32
                img[y + 1, x] += error * 5 / 32
                if x + 1 < w:
                    img[y + 1, x + 1] += error * 4 / 32
                if x + 2 < w:
                    img[y + 1, x + 2] += error * 2 / 32
            if y + 2 < h:
                if x > 0:
                    img[y + 2, x - 1] += error * 2 / 32
                img[y + 2, x] += error * 3 / 32
                if x + 1 < w:
                    img[y + 2, x + 1] += error * 2 / 32


def sierra_lite_dither(
    image: np.ndarray,
    dither_strength: float = 1.0,
    is_color: bool = False,
    palette: Optional[List[Color]] = None,
) -> np.ndarray:
    """Apply Sierra Lite error-diffusion dithering.

    Sierra Lite is the compact variant of Sierra dithering, commonly
    attributed to Frankie Sierra; the kernel follows the description in
    [4]. Its two-row kernel sends 2/4 of the quantization error right,
    1/4 down-left, and 1/4 down, diffusing the full error with fewer
    neighbor updates than Sierra-3. The sequential error propagation is
    why the loop below is not vectorized.

    Args:
        image: Grayscale (height, width) or color BGR (height, width, 3)
            array of dtype uint8.
        dither_strength: Fraction of the quantization error diffused to
            neighboring pixels, in the range 0.0 to 1.0.
        is_color: Whether `image` is a color (BGR) image rather than
            grayscale.
        palette: Candidate BGR colors to quantize to when `is_color` is
            True. Defaults to `DEFAULT_COLOR_PALETTE` when not provided.

    Returns:
        The dithered image as a uint8 array with the same shape as `image`.

    Raises:
        TypeError: If `image` is not a NumPy array.
        ValueError: If `image` is empty, has the wrong shape for
            `is_color`, or does not have dtype uint8, or if
            `dither_strength` is outside 0.0 to 1.0, or if `palette` is
            empty or contains invalid colors.

    Notes:
        Complexity is O(H * W * P) time for a color image of height H and
        width W with P palette colors, and O(H * W) time for grayscale.
        Working memory is O(H * W) for the float32 image copy.
    """
    _validate_image(image, is_color)
    _validate_dither_strength(dither_strength)
    if palette is None:
        palette = DEFAULT_COLOR_PALETTE

    img = image.astype(np.float32)
    if is_color:
        _sierra_lite_color(img, dither_strength, _palette_array(palette))
    else:
        _sierra_lite_grayscale(img, dither_strength)
    return np.clip(img, 0, 255).astype(np.uint8)


def _sierra_lite_color(
    img: np.ndarray,
    dither_strength: float,
    palette_array: np.ndarray,
) -> None:
    """Diffuse Sierra Lite error across a float32 BGR image in place."""
    h, w, _ = img.shape
    for y in range(h):
        for x in range(w):
            old_pixel = img[y, x].copy()
            new_pixel = _nearest_palette_color(old_pixel, palette_array)
            img[y, x] = new_pixel
            error = (old_pixel - new_pixel) * dither_strength

            if x + 1 < w:
                img[y, x + 1] += error * 2 / 4
            if y + 1 < h:
                if x > 0:
                    img[y + 1, x - 1] += error * 1 / 4
                img[y + 1, x] += error * 1 / 4


def _sierra_lite_grayscale(img: np.ndarray, dither_strength: float) -> None:
    """Diffuse Sierra Lite error across a float32 grayscale image in place."""
    h, w = img.shape
    for y in range(h):
        for x in range(w):
            old_pixel = img[y, x]
            new_value = 255 if old_pixel > 128 else 0
            img[y, x] = new_value
            error = (old_pixel - new_value) * dither_strength

            if x + 1 < w:
                img[y, x + 1] += error * 2 / 4
            if y + 1 < h:
                if x > 0:
                    img[y + 1, x - 1] += error * 1 / 4
                img[y + 1, x] += error * 1 / 4


def ordered_dither(
    image: np.ndarray,
    matrix_size: int = 4,
    is_color: bool = False,
    palette: Optional[List[Color]] = None,
) -> np.ndarray:
    """Apply ordered dithering with a Bayer threshold matrix [3].

    Each pixel is quantized against a per-position threshold from a tiled
    Bayer matrix. For a 2-color palette, the threshold splits pixels
    directly into the light or dark color; for larger palettes, each pixel
    is perturbed by a Bayer-derived offset before nearest-color matching,
    extending the Bayer method to an arbitrary palette. There is no error
    propagation between pixels, so this function is vectorized.

    Args:
        image: Grayscale (height, width) or color BGR (height, width, 3)
            array of dtype uint8.
        matrix_size: Bayer matrix dimension: 2, 4, or 8. Any other value
            falls back to the 8x8 matrix.
        is_color: Whether `image` is a color (BGR) image rather than
            grayscale.
        palette: Candidate BGR colors to quantize to when `is_color` is
            True. Defaults to `DEFAULT_COLOR_PALETTE` when not provided.

    Returns:
        The dithered image as a uint8 array with the same shape as `image`.

    Raises:
        TypeError: If `image` is not a NumPy array.
        ValueError: If `image` is empty, has the wrong shape for
            `is_color`, or does not have dtype uint8, or if `palette` is
            empty or contains invalid colors.

    Notes:
        Complexity is O(H * W * P) time and memory for a color image of
        height H and width W with P palette colors, and O(H * W) time and
        memory for grayscale.
    """
    _validate_image(image, is_color)
    if palette is None:
        palette = DEFAULT_COLOR_PALETTE

    if matrix_size == 2:
        bayer_matrix = np.array([[0, 2], [3, 1]]) / 4
    elif matrix_size == 4:
        bayer_matrix = (
            np.array(
                [
                    [0, 8, 2, 10],
                    [12, 4, 14, 6],
                    [3, 11, 1, 9],
                    [15, 7, 13, 5],
                ]
            )
            / 16
        )
    else:
        bayer_matrix = (
            np.array(
                [
                    [0, 32, 8, 40, 2, 34, 10, 42],
                    [48, 16, 56, 24, 50, 18, 58, 26],
                    [12, 44, 4, 36, 14, 46, 6, 38],
                    [60, 28, 52, 20, 62, 30, 54, 22],
                    [3, 35, 11, 43, 1, 33, 9, 41],
                    [51, 19, 59, 27, 49, 17, 57, 25],
                    [15, 47, 7, 39, 13, 45, 5, 37],
                    [63, 31, 55, 23, 61, 29, 53, 21],
                ]
            )
            / 64
        )

    img = image.astype(np.float32)
    matrix_h, matrix_w = bayer_matrix.shape

    if is_color:
        palette_array = _palette_array(palette)
        h, w, _ = img.shape
        thresholds = np.tile(bayer_matrix, (h // matrix_h + 1, w // matrix_w + 1))[:h, :w] * 255

        if len(palette_array) == 2:
            gray = img.mean(axis=2)
            mask = gray > thresholds
            img[mask] = palette_array[1]
            img[~mask] = palette_array[0]
        else:
            # Extend ordered dithering to an arbitrary palette: perturb each
            # pixel by a Bayer-derived offset, scaled to the average spacing
            # between quantization levels, before nearest-color matching. This
            # is what makes the Bayer pattern visible in the output; without the
            # offset, the result would be plain nearest-color quantization with
            # no dithering texture.
            level_step = 255.0 / max(len(palette_array) - 1, 1)
            offset = (thresholds / 255 - 0.5) * level_step
            perturbed = np.clip(img + offset[:, :, None], 0, 255)
            diffs = perturbed[:, :, None, :] - palette_array[None, None, :, :]
            distances = np.sum(diffs * diffs, axis=-1)
            nearest = np.argmin(distances, axis=-1)
            img = palette_array[nearest]
    else:
        h, w = img.shape
        thresholds = np.tile(bayer_matrix, (h // matrix_h + 1, w // matrix_w + 1))[:h, :w] * 255
        img = np.where(img > thresholds, 255, 0)

    return np.clip(img, 0, 255).astype(np.uint8)


def random_dither(
    image: np.ndarray,
    threshold_variance: int = 50,
    is_color: bool = False,
    palette: Optional[List[Color]] = None,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Apply random threshold dithering.

    Each pixel is quantized against an independently randomized threshold
    (or, for color images, against random per-channel noise), with no
    dependency between pixels, so this function is vectorized. Randomness
    comes from a local `numpy.random.Generator` [9], so the global NumPy
    random state is never read or modified.

    Args:
        image: Grayscale (height, width) or color BGR (height, width, 3)
            array of dtype uint8.
        threshold_variance: Maximum absolute deviation of the per-pixel
            random threshold (grayscale) or noise (color) from its base
            value. Must be a non-negative finite number.
        is_color: Whether `image` is a color (BGR) image rather than
            grayscale.
        palette: Candidate BGR colors to quantize to when `is_color` is
            True. Defaults to `DEFAULT_COLOR_PALETTE` when not provided.
        seed: Seed for the local random number generator. Pass an integer
            to make calls with the same inputs reproducible; `None` draws
            fresh entropy on every call.

    Returns:
        The dithered image as a uint8 array with the same shape as `image`.

    Raises:
        TypeError: If `image` is not a NumPy array.
        ValueError: If `image` is empty, has the wrong shape for
            `is_color`, or does not have dtype uint8, or if
            `threshold_variance` is negative or not finite, or if `seed`
            is not a non-negative integer, or if `palette` is empty or
            contains invalid colors.

    Notes:
        Complexity is O(H * W * P) time and memory for a color image of
        height H and width W with P palette colors (the vectorized
        distance tensor dominates), and O(H * W) time and memory for
        grayscale.
    """
    _validate_image(image, is_color)
    if not math.isfinite(threshold_variance) or threshold_variance < 0:
        raise ValueError('threshold_variance must be a non-negative finite number')
    if seed is not None and (not isinstance(seed, int) or seed < 0):
        raise ValueError('seed must be a non-negative integer')
    if palette is None:
        palette = DEFAULT_COLOR_PALETTE

    rng = np.random.default_rng(seed)
    img = image.astype(np.float32)

    if is_color:
        palette_array = _palette_array(palette)
        h, w, _ = img.shape
        noise = rng.uniform(-threshold_variance, threshold_variance, (h, w, 3))
        noisy = np.clip(img + noise, 0, 255).astype(np.float32)
        diffs = noisy[:, :, None, :] - palette_array[None, None, :, :]
        distances = np.sum(diffs * diffs, axis=-1)
        nearest = np.argmin(distances, axis=-1)
        img = palette_array[nearest]
    else:
        h, w = img.shape
        thresholds = 128 + rng.uniform(
            -threshold_variance,
            threshold_variance,
            (h, w),
        )
        img = np.where(img > thresholds, 255, 0).astype(np.float32)

    return np.clip(img, 0, 255).astype(np.uint8)


def apply_dithering(
    image: np.ndarray,
    method: str,
    is_color: bool = False,
    **kwargs: Any,
) -> np.ndarray:
    """Dispatch to the dithering function named by `method`.

    Args:
        image: Grayscale (height, width) or color BGR (height, width, 3)
            array of dtype uint8.
        method: One of 'floyd_steinberg', 'atkinson', 'jarvis_judice_ninke',
            'sierra', 'sierra_lite', 'ordered', or 'random'.
        is_color: Whether `image` is a color (BGR) image rather than
            grayscale.
        **kwargs: Extra arguments forwarded to the chosen dithering
            function (for example `dither_strength`, `matrix_size`,
            `threshold_variance`, `palette`, or `seed`).

    Returns:
        The dithered image as a uint8 array with the same shape as `image`.

    Raises:
        TypeError: If `image` is not a NumPy array.
        ValueError: If `method` does not name a supported algorithm, or if
            the chosen dithering function rejects an argument.

    Notes:
        Method dispatch is O(1); total cost is the complexity of the
        selected dithering function.
    """
    if method == 'floyd_steinberg':
        return floyd_steinberg_dither(image, is_color=is_color, **kwargs)
    elif method == 'atkinson':
        return atkinson_dither(image, is_color=is_color, **kwargs)
    elif method == 'jarvis_judice_ninke':
        return jarvis_judice_ninke_dither(image, is_color=is_color, **kwargs)
    elif method == 'sierra':
        return sierra_dither(image, is_color=is_color, **kwargs)
    elif method == 'sierra_lite':
        return sierra_lite_dither(image, is_color=is_color, **kwargs)
    elif method == 'ordered':
        return ordered_dither(image, is_color=is_color, **kwargs)
    elif method == 'random':
        return random_dither(image, is_color=is_color, **kwargs)
    else:
        raise ValueError(f'Unknown dithering method: {method}')


def frame_to_gif_image(
    dithered_frame: np.ndarray,
    is_color: bool,
    palette: Optional[List[Color]] = None,
) -> Image.Image:
    """Convert a dithered frame to a palette-mode PIL image for GIF export.

    Since every pixel in `dithered_frame` already matches one of the palette
    colors used during dithering, quantizing against that same palette (with
    dithering disabled) maps each pixel to its exact color instead of
    re-quantizing it with a lossy, auto-generated palette the way a generic
    GIF encoder normally would.

    Args:
        dithered_frame: A frame already produced by one of the dithering
            functions: grayscale (height, width) or color BGR
            (height, width, 3), dtype uint8.
        is_color: Whether `dithered_frame` is a color (BGR) frame rather
            than grayscale.
        palette: The BGR palette the frame was dithered against. Defaults
            to `DEFAULT_COLOR_PALETTE` when not provided and `is_color` is
            True; ignored for grayscale frames, which always map to
            black and white.

    Returns:
        A Pillow image in mode 'P' quantized onto the exact palette colors.

    Raises:
        TypeError: If `dithered_frame` is not a NumPy array.
        ValueError: If `dithered_frame` is empty, has the wrong shape for
            `is_color`, or does not have dtype uint8, or if `palette` is
            empty or contains invalid colors when `is_color` is True.

    Notes:
        Complexity is O(H * W) time and memory for a frame of height H and
        width W.
    """
    _validate_image(dithered_frame, is_color)
    if is_color:
        colors = palette if palette is not None else DEFAULT_COLOR_PALETTE
        _palette_array(colors)
        # Dithering operates on OpenCV's BGR channel order; convert to RGB for Pillow.
        colors_rgb = [tuple(reversed(color)) for color in colors]
        rgb_frame = cv2.cvtColor(dithered_frame, cv2.COLOR_BGR2RGB)
        pil_frame = Image.fromarray(rgb_frame, mode='RGB')
    else:
        colors_rgb = [(0, 0, 0), (255, 255, 255)]
        pil_frame = Image.fromarray(dithered_frame, mode='L').convert('RGB')

    palette_image = Image.new('P', (1, 1))
    flat_palette = [channel for color in colors_rgb for channel in color]
    flat_palette += [0] * (768 - len(flat_palette))
    palette_image.putpalette(flat_palette)

    return pil_frame.quantize(palette=palette_image, dither=Image.Dither.NONE)


def parse_time(value: str) -> float:
    """Parse a time value given as seconds or MM:SS into seconds.

    Args:
        value: Time string such as '12', '12.5', or '01:30'.

    Returns:
        The time in seconds as a non-negative float.

    Raises:
        ValueError: If `value` is not a non-negative number of seconds or a
            MM:SS string with seconds in the range 0 to 59.99.

    Examples:
        >>> parse_time('01:30')
        90.0
        >>> parse_time('12.5')
        12.5

    Notes:
        Complexity is O(len(value)) time for the input string.
    """
    parts = value.strip().split(':')
    try:
        if len(parts) == 1:
            seconds = float(parts[0])
        elif len(parts) == 2:
            minutes = int(parts[0])
            seconds = float(parts[1])
            if minutes < 0 or not 0 <= seconds < 60:
                raise ValueError
            seconds = minutes * 60 + seconds
        else:
            raise ValueError
    except ValueError:
        raise ValueError(f"Invalid time value '{value}': expected seconds or MM:SS") from None
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError(f"Invalid time value '{value}': expected seconds or MM:SS")
    return seconds


def _resolve_fps(fps: Optional[float], source_fps: float) -> float:
    """Return an explicit positive fps, else the source fps, else 30."""
    if fps is not None and fps > 0:
        return float(fps)
    if source_fps > 0:
        return source_fps
    return 30.0


def _source_fps(input_path: str) -> float:
    """Read a video's frame rate, falling back to 30 when unavailable."""
    capture = cv2.VideoCapture(input_path)
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
    finally:
        capture.release()
    return fps if fps > 0 else 30.0


class _FrameWriter(Protocol):
    """Interface for a frame export backend."""

    def write_frame(self, frame: np.ndarray) -> bool:
        """Write one dithered frame, returning False on a write failure."""
        ...

    def finish(self) -> Optional[str]:
        """Finalize the export and return an error message, or None."""
        ...


@dataclass(frozen=True)
class _FramePlan:
    """Resolved frame range and timing for one video processing run."""

    total_frames: int
    video_fps: float
    source_fps: float
    effective_fps: float
    start_frame: int
    frame_limit: int
    duration_frames: Optional[int]


class _PngFrameWriter:
    """Write dithered frames as numbered PNG files in a directory."""

    def __init__(self, output_path: str) -> None:
        """Store the output directory and counters."""
        self._output_path = output_path
        self._frame_count = 0
        self._error: Optional[str] = None

    def write_frame(self, frame: np.ndarray) -> bool:
        """Write the next numbered PNG frame."""
        if self._frame_count == 0:
            os.makedirs(self._output_path, exist_ok=True)
        filename = f'frame_{self._frame_count:04d}.png'
        frame_path = os.path.join(self._output_path, filename)
        if not cv2.imwrite(frame_path, frame):
            self._error = f'Error: Failed to write frame {frame_path}'
            return False
        self._frame_count += 1
        return True

    def finish(self) -> Optional[str]:
        """Remove stale numbered PNG frames and return any write error."""
        if self._error is not None:
            return self._error
        if self._frame_count == 0:
            return None
        exported_frames = {f'frame_{index:04d}.png' for index in range(self._frame_count)}
        for filename in os.listdir(self._output_path):
            frame_path = os.path.join(self._output_path, filename)
            if (
                filename.startswith('frame_')
                and filename.endswith('.png')
                and filename not in exported_frames
                and os.path.isfile(frame_path)
            ):
                os.remove(frame_path)
        return None


class _GifStreamWriter:
    """Stream palette-mode frames into an animated GIF one at a time."""

    def __init__(
        self,
        output_path: str,
        gif_loop: int,
        duration_ms: int,
        is_color: bool,
        palette: Optional[List[Color]],
    ) -> None:
        """Store GIF timing, palette, and output settings."""
        self._output_path = output_path
        self._gif_loop = gif_loop
        self._duration_ms = duration_ms
        self._is_color = is_color
        self._palette = palette
        self._file: Optional[BinaryIO] = None

    def write_frame(self, frame: np.ndarray) -> bool:
        """Append one frame, writing the GIF header first."""
        gif_image = frame_to_gif_image(frame, self._is_color, self._palette)
        output = self._file
        if output is None:
            parent_dir = os.path.dirname(self._output_path)
            if parent_dir:
                os.makedirs(parent_dir, exist_ok=True)
            # Header and frames share one open stream until finish() writes the trailer.
            output = open(self._output_path, 'wb')  # noqa: SIM115
            self._file = output
            header, _ = GifImagePlugin.getheader(
                gif_image,
                palette=None,
                info={'loop': self._gif_loop, 'optimize': False},
            )
            for chunk in header:
                output.write(chunk)
        for chunk in GifImagePlugin.getdata(
            gif_image,
            duration=self._duration_ms,
            disposal=2,
        ):
            output.write(chunk)
        return True

    def finish(self) -> Optional[str]:
        """Write the GIF trailer and close the output when it was opened."""
        if self._file is not None:
            self._file.write(b';')
            self._file.close()
            self._file = None
        return None


def _format_seconds(value: float) -> str:
    """Format a duration in seconds for FFmpeg without trailing zeros."""
    return f'{value:.6f}'.rstrip('0').rstrip('.')


def _mp4_dimension_error(width: int, height: int, scale: int) -> Optional[str]:
    """Return an error when scaled MP4 dimensions are odd for yuv420p."""
    output_width = width * scale
    output_height = height * scale
    if output_width % 2 or output_height % 2:
        return (
            'Error: MP4 export with yuv420p requires even width and height; '
            f'got {output_width}x{output_height}'
        )
    return None


def _read_stderr(stderr_file: BinaryIO) -> str:
    """Read and close a temporary FFmpeg stderr capture."""
    try:
        stderr_file.seek(0)
        return stderr_file.read().decode(errors='replace').strip()
    finally:
        stderr_file.close()


class _MP4StreamWriter:
    """Stream raw dithered frames into an FFmpeg H.264 MP4 encode."""

    def __init__(
        self,
        output_path: str,
        input_path: str,
        width: int,
        height: int,
        is_color: bool,
        fps: float,
        start_time: float,
    ) -> None:
        """Store FFmpeg command inputs and output settings."""
        self._output_path = output_path
        self._input_path = input_path
        self._width = width
        self._height = height
        self._is_color = is_color
        self._fps = fps
        self._start_time = start_time
        self._process: Optional[subprocess.Popen[bytes]] = None
        self._stdin: Optional[BinaryIO] = None
        self._stderr_file: Optional[BinaryIO] = None
        self._temp_path: Optional[str] = None
        self._frame_count = 0
        self._error: Optional[str] = None

    def _remove_temp(self) -> None:
        """Delete the temporary video-only MP4 used for muxing."""
        with suppress(OSError):
            os.remove(cast(str, self._temp_path))

    def _start(self) -> bool:
        """Start the video-only FFmpeg encode, recording startup errors."""
        parent_dir = os.path.dirname(self._output_path)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
        try:
            fd, temp_path = tempfile.mkstemp(
                prefix='video_dithering_',
                suffix='.mp4',
            )
        except OSError as exc:
            self._error = f'Error: could not create a temporary MP4 file: {exc}'
            return False
        os.close(fd)
        self._temp_path = temp_path
        pixel_format = 'bgr24' if self._is_color else 'gray'
        command = [
            'ffmpeg',
            '-y',
            '-loglevel',
            'error',
            '-f',
            'rawvideo',
            '-pix_fmt',
            pixel_format,
            '-s',
            f'{self._width}x{self._height}',
            '-r',
            f'{self._fps:g}',
            '-i',
            'pipe:0',
            '-c:v',
            'libx264',
            '-pix_fmt',
            'yuv420p',
            temp_path,
        ]
        # The capture stays open while FFmpeg streams frames and is read in finish().
        try:
            stderr_file = cast(BinaryIO, tempfile.TemporaryFile())  # noqa: SIM115
        except OSError as exc:
            self._remove_temp()
            self._error = f'Error: could not create a temporary file for ffmpeg: {exc}'
            return False
        try:
            process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stderr=stderr_file,
            )
        except OSError as exc:
            stderr_file.close()
            self._remove_temp()
            self._error = (
                'Error: ffmpeg could not be started; install FFmpeg '
                f'and ensure it is on PATH: {exc}'
            )
            return False
        self._process = process
        self._stdin = cast(BinaryIO, process.stdin)
        self._stderr_file = stderr_file
        return True

    def write_frame(self, frame: np.ndarray) -> bool:
        """Write one raw frame, returning False if FFmpeg closed its input."""
        if self._stdin is None and not self._start():
            return False
        stdin = cast(BinaryIO, self._stdin)
        try:
            stdin.write(frame.tobytes())
        except BrokenPipeError:
            return False
        self._frame_count += 1
        return True

    def _mux_audio(self) -> Optional[str]:
        """Mux copied source audio bounded to the exported video duration."""
        command = [
            'ffmpeg',
            '-y',
            '-loglevel',
            'error',
            '-i',
            cast(str, self._temp_path),
            '-ss',
            f'{self._start_time:g}',
            '-i',
            self._input_path,
            '-map',
            '0:v:0',
            '-map',
            '1:a?',
            '-c',
            'copy',
            '-t',
            _format_seconds(self._frame_count / self._fps),
            self._output_path,
        ]
        # The capture stays open until the mux process exits and is then read.
        try:
            stderr_file = cast(BinaryIO, tempfile.TemporaryFile())  # noqa: SIM115
        except OSError as exc:
            return f'Error: could not create a temporary file for ffmpeg: {exc}'
        try:
            process = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stderr=stderr_file,
            )
        except OSError as exc:
            stderr_file.close()
            return (
                'Error: ffmpeg could not be started; install FFmpeg '
                f'and ensure it is on PATH: {exc}'
            )
        returncode = process.wait()
        error_output = _read_stderr(stderr_file)
        if returncode != 0:
            return (
                f'Error: ffmpeg failed to mux audio into {self._output_path}: '
                f'{error_output or "unknown error"}'
            )
        return None

    def finish(self) -> Optional[str]:
        """Finish the encode, mux audio, and return any startup or encoding error."""
        if self._process is None:
            return self._error
        stdin = cast(BinaryIO, self._stdin)
        with suppress(BrokenPipeError):
            stdin.close()
        try:
            returncode = self._process.wait()
            stderr_file = cast(BinaryIO, self._stderr_file)
            error_output = _read_stderr(stderr_file)
            if returncode != 0:
                return (
                    f'Error: ffmpeg failed to encode {self._output_path}: '
                    f'{error_output or "unknown error"}'
                )
            return self._mux_audio()
        finally:
            self._remove_temp()


def _plan_frames(
    cap: cv2.VideoCapture,
    max_frames: int,
    start_time: float,
    duration: Optional[float],
    fps: Optional[float],
) -> _FramePlan:
    """Resolve frame ranges and timing, seeking to the start frame."""
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    source_fps = video_fps if video_fps > 0 else 30.0
    effective_fps = _resolve_fps(fps, video_fps)
    start_frame = round(start_time * source_fps)
    duration_frames: Optional[int] = None
    if duration is not None:
        duration_frames = max(1, round(duration * source_fps))
    frame_limit = max_frames if duration_frames is None else min(max_frames, duration_frames)
    if start_frame > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    return _FramePlan(
        total_frames=total_frames,
        video_fps=video_fps,
        source_fps=source_fps,
        effective_fps=effective_fps,
        start_frame=start_frame,
        frame_limit=frame_limit,
        duration_frames=duration_frames,
    )


def _create_writer(
    output_path: str,
    input_path: str,
    target_width: int,
    target_height: int,
    is_color: bool,
    scale: int,
    gif_loop: int,
    start_time: float,
    export_gif: bool,
    export_mp4: bool,
    plan: _FramePlan,
    palette: Optional[List[Color]],
) -> _FrameWriter:
    """Create the export backend for the selected output format."""
    if export_gif:
        return _GifStreamWriter(
            output_path,
            gif_loop,
            int(1000 / plan.effective_fps),
            is_color,
            palette,
        )
    if export_mp4:
        return _MP4StreamWriter(
            output_path,
            input_path,
            target_width * scale,
            target_height * scale,
            is_color,
            plan.effective_fps,
            start_time,
        )
    return _PngFrameWriter(output_path)


def _dither_frame(
    frame: np.ndarray,
    method: str,
    is_color: bool,
    target_width: int,
    target_height: int,
    scale: int,
    dither_params: Dict[str, Any],
) -> np.ndarray:
    """Resize one source frame, dither it, and apply optional upscaling."""
    frame = cv2.resize(frame, (target_width, target_height))
    if not is_color:
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    dithered = apply_dithering(frame, method, is_color, **dither_params)
    if scale > 1:
        dithered = cv2.resize(
            dithered,
            (target_width * scale, target_height * scale),
            interpolation=cv2.INTER_NEAREST,
        )
    return dithered


def _report_truncation(
    plan: _FramePlan,
    max_frames: int,
    frame_count: int,
) -> None:
    """Print the truncation notice when a frame limit stopped processing."""
    frames_limited = plan.frame_limit == max_frames and (
        plan.duration_frames is None or max_frames < plan.duration_frames
    )
    if (
        frames_limited
        and frame_count == plan.frame_limit
        and plan.total_frames > plan.start_frame + frame_count
    ):
        remaining = plan.total_frames - plan.start_frame - frame_count
        print(f'Notice: --frames limit reached; frames left unprocessed: {remaining}')


def process_video(
    input_path: str,
    output_path: str,
    method: str = 'floyd_steinberg',
    target_width: int = 540,
    target_height: int = 960,
    max_frames: int = 720,
    is_color: bool = False,
    export_gif: bool = False,
    fps: Optional[float] = None,
    gif_loop: int = 0,
    start_time: float = 0.0,
    duration: Optional[float] = None,
    scale: int = 1,
    **dither_params: Any,
) -> int:
    """Dither a video's frames and export them as PNG frames, GIF, or MP4.

    Args:
        input_path: Path to the source video file.
        output_path: Destination directory for PNG frames, or destination
            file path for GIF and MP4 exports. An `.mp4` path selects MP4
            export when `export_gif` is False.
        method: Dithering method name; see `apply_dithering`.
        target_width: Width, in pixels, each frame is resized to before
            dithering.
        target_height: Height, in pixels, each frame is resized to before
            dithering.
        max_frames: Maximum number of frames to read and process from the
            selected range.
        is_color: Whether to dither in color (BGR) rather than grayscale.
        export_gif: If True, export a single animated GIF at `output_path`
            instead of PNG frames or MP4.
        fps: Frame rate override for GIF timing, MP4 encoding, and the
            printed FFmpeg command. When None or not positive, the source
            video's frame rate is used, falling back to 30 when that is
            unavailable.
        gif_loop: Number of times the GIF should loop; 0 means loop
            indefinitely.
        start_time: Offset in seconds before the first processed frame.
        duration: Length in seconds of the section to process. When None,
            processing continues until `max_frames` or the end of the input.
        scale: Integer nearest-neighbor upscale factor applied after
            dithering. Values above 1 enlarge every output frame.
        **dither_params: Extra arguments forwarded to `apply_dithering`
            (for example `dither_strength`, `matrix_size`,
            `threshold_variance`, `palette`, or `seed`).

    Returns:
        The number of frames processed and exported. Returns 0 when the
        input cannot be opened, no frames are decoded, a PNG frame cannot
        be written, MP4 output dimensions are not even, or FFmpeg is
        missing or fails during MP4 export.

    Raises:
        ValueError: If `method` is unknown or a dithering option is
            invalid, such as an invalid palette or dithering strength.

    Notes:
        Each frame costs the complexity of the chosen dithering method
        plus O(H * W) for resizing, writing, and optional scaling. GIF
        frames are encoded and written one at a time, so memory use does
        not grow with the number of frames. MP4 export streams raw frames
        to FFmpeg, then copies the source audio track when present and
        bounds it to the exported video duration; MP4 output width and
        height, after `scale`, must both be even. PNG and GIF exports do
        not invoke FFmpeg.
    """
    if not os.path.isfile(input_path):
        print(f'Error: Cannot open video file {input_path}', file=sys.stderr)
        return 0

    export_mp4 = not export_gif and output_path.lower().endswith('.mp4')
    if export_mp4:
        dimension_error = _mp4_dimension_error(target_width, target_height, scale)
        if dimension_error is not None:
            print(dimension_error, file=sys.stderr)
            return 0

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        print(f'Error: Cannot open video file {input_path}', file=sys.stderr)
        return 0

    plan = _plan_frames(cap, max_frames, start_time, duration, fps)
    writer = _create_writer(
        output_path,
        input_path,
        target_width,
        target_height,
        is_color,
        scale,
        gif_loop,
        start_time,
        export_gif,
        export_mp4,
        plan,
        dither_params.get('palette'),
    )
    print(f'Video: {plan.video_fps} fps, {plan.total_frames} total frames')
    print(f'Processing up to {plan.frame_limit} frames using {method} dithering...')

    progress_total = min(
        plan.frame_limit,
        max(plan.total_frames - plan.start_frame, 0),
    )
    frame_count = 0
    error: Optional[str] = None
    try:
        with tqdm(total=progress_total, desc='Processing frames') as pbar:
            while frame_count < plan.frame_limit:
                ret, frame = cap.read()
                if not ret:
                    break
                dithered = _dither_frame(
                    frame,
                    method,
                    is_color,
                    target_width,
                    target_height,
                    scale,
                    dither_params,
                )
                if not writer.write_frame(dithered):
                    break
                frame_count += 1
                pbar.update(1)
    finally:
        cap.release()
        error = writer.finish()

    if error is not None:
        print(error, file=sys.stderr)
        return 0
    if frame_count == 0:
        print(f'Error: No frames were processed from {input_path}', file=sys.stderr)
        return 0

    _report_truncation(plan, max_frames, frame_count)
    if export_gif:
        print(f'Exported {frame_count} frames as an animated GIF to {output_path}')
    else:
        print(f'Exported {frame_count} frames to {output_path}')

    return frame_count


def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments for the video dithering tool.

    Returns:
        The parsed arguments namespace.

    Raises:
        SystemExit: If an argument is invalid or `--help` is requested.

    Notes:
        Complexity is O(n) in the number of command-line arguments.
    """
    parser = argparse.ArgumentParser(description='Apply various dithering effects to video frames')

    parser.add_argument('input_video', help='Path to input video file')

    parser.add_argument(
        '-o',
        '--output',
        default='frames',
        help='Output directory for frames, or .mp4 file path when --gif is not set '
        '(default: frames)',
    )

    parser.add_argument(
        '-m',
        '--method',
        choices=[
            'floyd_steinberg',
            'atkinson',
            'jarvis_judice_ninke',
            'sierra',
            'sierra_lite',
            'ordered',
            'random',
        ],
        default='floyd_steinberg',
        help='Dithering method (default: floyd_steinberg)',
    )

    parser.add_argument(
        '-w',
        '--width',
        type=int,
        default=540,
        help='Target width for frames (default: 540)',
    )

    parser.add_argument(
        '--height',
        type=int,
        default=960,
        help='Target height for frames (default: 960)',
    )

    parser.add_argument(
        '-f',
        '--frames',
        type=int,
        default=720,
        help='Maximum number of frames to process (default: 720)',
    )

    parser.add_argument(
        '--start',
        default=None,
        help='Start time as seconds or MM:SS (default: 0)',
    )

    parser.add_argument(
        '--duration',
        default=None,
        help='Duration to process as seconds or MM:SS (default: end of input)',
    )

    parser.add_argument(
        '--scale',
        type=int,
        default=1,
        help='Integer nearest-neighbor upscale factor applied after dithering (default: 1)',
    )

    parser.add_argument(
        '-c',
        '--color',
        action='store_true',
        help='Process as color image (default: grayscale)',
    )

    parser.add_argument(
        '-d',
        '--dither-strength',
        type=float,
        default=1.0,
        help='Dithering strength for error diffusion methods (0.0-1.0, default: 1.0)',
    )

    parser.add_argument(
        '--matrix-size',
        type=int,
        choices=[2, 4, 8],
        default=4,
        help='Matrix size for ordered dithering (default: 4)',
    )

    parser.add_argument(
        '--threshold-variance',
        type=int,
        default=50,
        help='Threshold variance for random dithering (default: 50)',
    )

    parser.add_argument(
        '--seed',
        type=int,
        default=None,
        help='Random seed for reproducible random dithering (default: unseeded)',
    )

    parser.add_argument(
        '--fps',
        type=int,
        default=None,
        help='Frame rate override for GIF timing, MP4 output, and the printed '
        'FFmpeg command (default: source frame rate)',
    )

    parser.add_argument(
        '--gif',
        action='store_true',
        help='Export directly as an animated GIF instead of PNG frames or MP4',
    )

    parser.add_argument(
        '--gif-loop',
        type=int,
        default=0,
        help='Number of times the GIF should loop, 0 = infinite (default: 0)',
    )

    return parser.parse_args()


def _validate_cli_values(args: argparse.Namespace) -> None:
    """Validate numeric CLI options, exiting on the first invalid value.

    Raises:
        SystemExit: If any numeric option is out of range or the scaled
            MP4 output dimensions are not even.
    """
    if not 0.0 <= args.dither_strength <= 1.0:
        print('Error: Dithering strength must be between 0.0 and 1.0', file=sys.stderr)
        sys.exit(1)

    if args.width <= 0 or args.height <= 0:
        print('Error: --width and --height must be positive', file=sys.stderr)
        sys.exit(1)

    if args.frames <= 0:
        print('Error: --frames must be positive', file=sys.stderr)
        sys.exit(1)

    if args.scale < 1:
        print('Error: --scale must be at least 1', file=sys.stderr)
        sys.exit(1)

    if args.fps is not None and args.fps <= 0:
        print('Error: --fps must be positive', file=sys.stderr)
        sys.exit(1)

    if args.threshold_variance < 0:
        print('Error: --threshold-variance must be non-negative', file=sys.stderr)
        sys.exit(1)

    if args.seed is not None and args.seed < 0:
        print('Error: --seed must be non-negative', file=sys.stderr)
        sys.exit(1)

    if args.gif_loop < 0:
        print('Error: --gif-loop must be non-negative', file=sys.stderr)
        sys.exit(1)

    if not args.gif and args.output.lower().endswith('.mp4'):
        dimension_error = _mp4_dimension_error(args.width, args.height, args.scale)
        if dimension_error is not None:
            print(dimension_error, file=sys.stderr)
            sys.exit(1)


def _parse_cli_times(
    args: argparse.Namespace,
) -> Tuple[float, Optional[float]]:
    """Parse --start and --duration, exiting with status 1 on bad input.

    Raises:
        SystemExit: If either time is invalid or the duration is not
            positive.
    """
    try:
        start_time = parse_time(args.start) if args.start is not None else 0.0
        duration = parse_time(args.duration) if args.duration is not None else None
    except ValueError as exc:
        print(f'Error: {exc}', file=sys.stderr)
        sys.exit(1)

    if duration is not None and duration <= 0:
        print('Error: --duration must be positive', file=sys.stderr)
        sys.exit(1)
    return start_time, duration


def _dither_params_for_args(args: argparse.Namespace) -> Dict[str, Any]:
    """Select dithering parameters matching the chosen method."""
    if args.method in (
        'floyd_steinberg',
        'atkinson',
        'jarvis_judice_ninke',
        'sierra',
        'sierra_lite',
    ):
        return {'dither_strength': args.dither_strength}
    if args.method == 'ordered':
        return {'matrix_size': args.matrix_size}
    return {
        'threshold_variance': args.threshold_variance,
        'seed': args.seed,
    }


def main() -> None:
    """Parse arguments, validate them, and run the dithering pipeline.

    Raises:
        SystemExit: If an option is invalid, the input file is missing, or
            processing exports zero frames.

    Notes:
        Argument handling is O(n) in the number of command-line arguments;
        per-frame cost is the complexity of `process_video`.
    """
    args = parse_arguments()
    _validate_cli_values(args)
    start_time, duration = _parse_cli_times(args)

    if not os.path.isfile(args.input_video):
        print(f'Error: Input video file not found: {args.input_video}', file=sys.stderr)
        sys.exit(1)

    output_path = args.output
    if args.gif:
        if output_path == 'frames':
            output_path = 'output.gif'
        elif not output_path.lower().endswith('.gif'):
            output_path = f'{output_path}.gif'
    export_mp4 = not args.gif and output_path.lower().endswith('.mp4')

    output_kind = 'GIF file' if args.gif else 'MP4 file' if export_mp4 else 'directory'
    print(f'Processing video: {args.input_video}')
    print(f'Output {output_kind}: {output_path}')
    print(f'Dithering method: {args.method}')
    print(f'Target dimensions: {args.width}x{args.height}')
    print(f'Max frames: {args.frames}')
    print(f'Color mode: {"Color" if args.color else "Grayscale"}')
    print()

    dither_params = _dither_params_for_args(args)
    frame_count = process_video(
        args.input_video,
        output_path,
        args.method,
        args.width,
        args.height,
        args.frames,
        args.color,
        export_gif=args.gif,
        fps=args.fps,
        gif_loop=args.gif_loop,
        start_time=start_time,
        duration=duration,
        scale=args.scale,
        **dither_params,
    )
    if frame_count == 0:
        sys.exit(1)

    if args.gif:
        print(f'\nDone! Your animated GIF is ready: {output_path}')
    elif export_mp4:
        print(f'\nDone! Your MP4 video is ready: {output_path}')
    else:
        print('\nDone! You can now create a video from frames using:')
        suffix = f'_{args.method}_{"color" if args.color else "bw"}'
        output_mp4 = f'output_dithered{suffix}.mp4'
        output_fps = args.fps if args.fps is not None else _source_fps(args.input_video)
        print(
            f'ffmpeg -r {output_fps:g} -i {output_path}/frame_%04d.png '
            f'-c:v libx264 -pix_fmt yuv420p {output_mp4}'
        )


if __name__ == '__main__':
    main()
