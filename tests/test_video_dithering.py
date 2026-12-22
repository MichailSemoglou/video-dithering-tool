"""Tests for the video dithering tool."""

import io
import os
import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from importlib.metadata import PackageNotFoundError
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import video_dithering  # noqa: E402
from video_dithering import (  # noqa: E402
    DEFAULT_COLOR_PALETTE,
    __version__,
    _resolve_fps,
    _resolve_version,
    _source_fps,
    apply_dithering,
    atkinson_dither,
    floyd_steinberg_dither,
    frame_to_gif_image,
    jarvis_judice_ninke_dither,
    main,
    ordered_dither,
    parse_time,
    process_video,
    random_dither,
    sierra_dither,
    sierra_lite_dither,
)

ALL_METHODS = [
    'floyd_steinberg',
    'atkinson',
    'jarvis_judice_ninke',
    'sierra',
    'sierra_lite',
    'ordered',
    'random',
]


class TestDitheringMethods(unittest.TestCase):
    """Tests for each dithering algorithm."""

    def setUp(self):
        """Set up test fixtures with sample images."""
        self.grayscale_image = np.random.randint(0, 256, (100, 100), dtype=np.uint8)
        self.color_image = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)

    def test_floyd_steinberg_grayscale(self):
        """Test Floyd-Steinberg dithering on grayscale image."""
        result = floyd_steinberg_dither(self.grayscale_image, dither_strength=1.0)

        self.assertEqual(result.shape, self.grayscale_image.shape)
        self.assertEqual(result.dtype, np.uint8)
        self.assertTrue(np.all((result == 0) | (result == 255)))

    def test_floyd_steinberg_color(self):
        """Test Floyd-Steinberg dithering on color image."""
        palette = [(0, 0, 0), (255, 255, 255), (255, 0, 0), (0, 255, 0)]
        result = floyd_steinberg_dither(
            self.color_image, dither_strength=1.0, is_color=True, palette=palette
        )

        self.assertEqual(result.shape, self.color_image.shape)
        self.assertEqual(result.dtype, np.uint8)

    def test_atkinson_dither(self):
        """Test Atkinson dithering."""
        result = atkinson_dither(self.grayscale_image, dither_strength=1.0)

        self.assertEqual(result.shape, self.grayscale_image.shape)
        self.assertEqual(result.dtype, np.uint8)
        self.assertTrue(np.all((result == 0) | (result == 255)))

    def test_atkinson_dither_color(self):
        """Test Atkinson dithering on color image."""
        palette = [(0, 0, 0), (255, 255, 255), (255, 0, 0), (0, 255, 0)]
        result = atkinson_dither(
            self.color_image,
            dither_strength=1.0,
            is_color=True,
            palette=palette,
        )

        self.assertEqual(result.shape, self.color_image.shape)
        self.assertEqual(result.dtype, np.uint8)
        unique_colors = np.unique(result.reshape(-1, 3), axis=0)
        for color in unique_colors:
            self.assertTrue(any(np.array_equal(color, p) for p in palette))

    def test_jarvis_judice_ninke_dither(self):
        """Test Jarvis-Judice-Ninke dithering."""
        result = jarvis_judice_ninke_dither(self.grayscale_image, dither_strength=1.0)

        self.assertEqual(result.shape, self.grayscale_image.shape)
        self.assertEqual(result.dtype, np.uint8)
        self.assertTrue(np.all((result == 0) | (result == 255)))

    def test_jarvis_judice_ninke_dither_color(self):
        """Test Jarvis-Judice-Ninke dithering on color image."""
        palette = [(0, 0, 0), (255, 255, 255), (255, 0, 0), (0, 255, 0)]
        result = jarvis_judice_ninke_dither(
            self.color_image,
            dither_strength=1.0,
            is_color=True,
            palette=palette,
        )

        self.assertEqual(result.shape, self.color_image.shape)
        self.assertEqual(result.dtype, np.uint8)
        unique_colors = np.unique(result.reshape(-1, 3), axis=0)
        for color in unique_colors:
            self.assertTrue(any(np.array_equal(color, p) for p in palette))

    def test_sierra_dither_grayscale(self):
        """Test Sierra-3 dithering on grayscale image."""
        result = sierra_dither(self.grayscale_image, dither_strength=1.0)

        self.assertEqual(result.shape, self.grayscale_image.shape)
        self.assertEqual(result.dtype, np.uint8)
        self.assertTrue(np.all((result == 0) | (result == 255)))

    def test_sierra_dither_color(self):
        """Test Sierra-3 dithering on color image."""
        palette = [(0, 0, 0), (255, 255, 255), (255, 0, 0), (0, 255, 0)]
        result = sierra_dither(
            self.color_image, dither_strength=1.0, is_color=True, palette=palette
        )

        self.assertEqual(result.shape, self.color_image.shape)
        self.assertEqual(result.dtype, np.uint8)
        unique_colors = np.unique(result.reshape(-1, 3), axis=0)
        for color in unique_colors:
            self.assertTrue(any(np.array_equal(color, p) for p in palette))

    def test_sierra_lite_dither_grayscale(self):
        """Test Sierra Lite dithering on grayscale image."""
        result = sierra_lite_dither(self.grayscale_image, dither_strength=1.0)

        self.assertEqual(result.shape, self.grayscale_image.shape)
        self.assertEqual(result.dtype, np.uint8)
        self.assertTrue(np.all((result == 0) | (result == 255)))

    def test_sierra_lite_dither_color(self):
        """Test Sierra Lite dithering on color image."""
        palette = [(0, 0, 0), (255, 255, 255), (255, 0, 0), (0, 255, 0)]
        result = sierra_lite_dither(
            self.color_image,
            dither_strength=1.0,
            is_color=True,
            palette=palette,
        )

        self.assertEqual(result.shape, self.color_image.shape)
        self.assertEqual(result.dtype, np.uint8)
        unique_colors = np.unique(result.reshape(-1, 3), axis=0)
        for color in unique_colors:
            self.assertTrue(any(np.array_equal(color, p) for p in palette))

    def test_sierra_lite_kernel_weights(self):
        """Sierra Lite diffuses 2/4 right, 1/4 down-left, and 1/4 down."""
        uniform_image = np.full((2, 2), 104, dtype=np.uint8)
        expected = np.array([[0, 255], [0, 255]], dtype=np.uint8)

        result = sierra_lite_dither(uniform_image, dither_strength=1.0)

        np.testing.assert_array_equal(result, expected)

    def test_ordered_dither(self):
        """Test ordered dithering with different matrix sizes."""
        for matrix_size in [2, 4, 8]:
            result = ordered_dither(self.grayscale_image, matrix_size=matrix_size)

            self.assertEqual(result.shape, self.grayscale_image.shape)
            self.assertEqual(result.dtype, np.uint8)
            self.assertTrue(np.all((result == 0) | (result == 255)))

    def test_ordered_dither_color_two_color_palette(self):
        """Ordered dithering with a 2-color palette should map pixels to black or white."""
        palette = [(0, 0, 0), (255, 255, 255)]
        result = ordered_dither(
            self.color_image,
            matrix_size=4,
            is_color=True,
            palette=palette,
        )

        self.assertEqual(result.shape, self.color_image.shape)
        self.assertEqual(result.dtype, np.uint8)
        unique_colors = np.unique(result.reshape(-1, 3), axis=0)
        for color in unique_colors:
            self.assertTrue(any(np.array_equal(color, p) for p in palette))

    def test_ordered_dither_color_multi_color_palette_uses_threshold(self):
        """Ordered dithering with a >2-color palette should vary by pixel position.

        A uniform-gray input is equidistant from no single palette color, so its
        nearest color is fixed for every pixel unless the Bayer threshold actually
        perturbs the pixel before quantizing. If the threshold were ignored (as it
        was before the fix), every pixel would quantize to the same single color.
        """
        palette = [(0, 0, 0), (255, 255, 255), (255, 0, 0), (0, 255, 0)]
        uniform_image = np.full((8, 8, 3), 128, dtype=np.uint8)

        result = ordered_dither(uniform_image, matrix_size=4, is_color=True, palette=palette)

        unique_colors = np.unique(result.reshape(-1, 3), axis=0)
        self.assertGreater(len(unique_colors), 1)
        for color in unique_colors:
            self.assertTrue(any(np.array_equal(color, p) for p in palette))

    def test_random_dither(self):
        """Test random dithering."""
        result = random_dither(self.grayscale_image, threshold_variance=50)

        self.assertEqual(result.shape, self.grayscale_image.shape)
        self.assertEqual(result.dtype, np.uint8)
        self.assertTrue(np.all((result == 0) | (result == 255)))

    def test_random_dither_color(self):
        """Test random dithering on color image."""
        palette = [(0, 0, 0), (255, 255, 255), (255, 0, 0), (0, 255, 0)]
        result = random_dither(
            self.color_image,
            threshold_variance=50,
            is_color=True,
            palette=palette,
        )

        self.assertEqual(result.shape, self.color_image.shape)
        self.assertEqual(result.dtype, np.uint8)
        unique_colors = np.unique(result.reshape(-1, 3), axis=0)
        for color in unique_colors:
            self.assertTrue(any(np.array_equal(color, p) for p in palette))

    def test_apply_dithering_method_selection(self):
        """Test apply_dithering function with different methods."""
        methods = [
            'floyd_steinberg',
            'atkinson',
            'jarvis_judice_ninke',
            'sierra',
            'sierra_lite',
            'ordered',
            'random',
        ]

        for method in methods:
            result = apply_dithering(self.grayscale_image, method)

            self.assertEqual(result.shape, self.grayscale_image.shape)
            self.assertEqual(result.dtype, np.uint8)

    def test_invalid_method(self):
        """Test apply_dithering with invalid method."""
        with self.assertRaises(ValueError):
            apply_dithering(self.grayscale_image, 'invalid_method')

    def test_dither_strength_boundaries(self):
        """Test dithering with boundary strength values."""
        result_zero = floyd_steinberg_dither(self.grayscale_image, dither_strength=0.0)
        result_full = floyd_steinberg_dither(self.grayscale_image, dither_strength=1.0)

        self.assertEqual(result_zero.shape, self.grayscale_image.shape)
        self.assertEqual(result_full.shape, self.grayscale_image.shape)

    def test_color_palette_consistency(self):
        """Test that color dithering uses only palette colors."""
        palette = [(0, 0, 0), (255, 255, 255)]
        result = floyd_steinberg_dither(self.color_image, is_color=True, palette=palette)

        unique_colors = np.unique(result.reshape(-1, 3), axis=0)

        for color in unique_colors:
            self.assertTrue(any(np.array_equal(color, p) for p in palette))


class TestVersion(unittest.TestCase):
    """Tests for package version resolution."""

    def test_module_exposes_version(self):
        """Test that the module exposes a non-empty version string."""
        self.assertIsInstance(__version__, str)
        self.assertTrue(__version__)

    def test_resolve_version_reads_package_metadata(self):
        """Test that version resolution reads installed package metadata."""
        with patch('video_dithering.package_version', return_value='1.2.3'):
            self.assertEqual(_resolve_version(), '1.2.3')

    def test_resolve_version_fallback_without_metadata(self):
        """Test that version resolution falls back for source checkouts."""
        with patch(
            'video_dithering.package_version',
            side_effect=PackageNotFoundError,
        ):
            self.assertEqual(_resolve_version(), '0+unknown')


class TestImageProperties(unittest.TestCase):
    """Tests for dithering image boundary cases."""

    def test_small_image(self):
        """Test dithering on very small image."""
        small_image = np.array([[100, 150], [200, 50]], dtype=np.uint8)
        result = floyd_steinberg_dither(small_image)

        self.assertEqual(result.shape, small_image.shape)
        self.assertTrue(np.all((result == 0) | (result == 255)))

    def test_single_pixel(self):
        """Test dithering on single pixel."""
        single_pixel = np.array([[128]], dtype=np.uint8)
        result = floyd_steinberg_dither(single_pixel)

        self.assertEqual(result.shape, single_pixel.shape)
        self.assertTrue(result[0, 0] in [0, 255])

    def test_uniform_image(self):
        """Test dithering on uniform gray image."""
        uniform_image = np.full((50, 50), 128, dtype=np.uint8)
        result = floyd_steinberg_dither(uniform_image)

        self.assertEqual(result.shape, uniform_image.shape)
        self.assertTrue(np.all((result == 0) | (result == 255)))


class TestParameterValidation(unittest.TestCase):
    """Tests for input and option validation."""

    def setUp(self):
        """Set up a sample grayscale image for validation tests."""
        self.test_image = np.random.randint(0, 256, (50, 50), dtype=np.uint8)

    def test_matrix_size_validation(self):
        """Test ordered dithering with valid matrix sizes."""
        valid_sizes = [2, 4, 8]

        for size in valid_sizes:
            result = ordered_dither(self.test_image, matrix_size=size)
            self.assertEqual(result.shape, self.test_image.shape)

    def test_threshold_variance_range(self):
        """Test random dithering with different variance values."""
        variance_values = [0, 25, 50, 100]

        for variance in variance_values:
            result = random_dither(self.test_image, threshold_variance=variance)
            self.assertEqual(result.shape, self.test_image.shape)

    def test_image_type_validation(self):
        """Non-NumPy inputs should raise TypeError for every method."""
        for method in ALL_METHODS:
            with (
                self.subTest(method=method),
                self.assertRaisesRegex(TypeError, 'numpy.ndarray'),
            ):
                apply_dithering([[0, 1], [2, 3]], method)

    def test_image_dtype_validation(self):
        """Non-uint8 images should raise ValueError for every method."""
        float_image = np.zeros((2, 2), dtype=np.float32)
        for method in ALL_METHODS:
            with (
                self.subTest(method=method),
                self.assertRaisesRegex(ValueError, 'dtype uint8'),
            ):
                apply_dithering(float_image, method)

    def test_image_empty_validation(self):
        """Empty images should raise ValueError for every method."""
        empty_image = np.zeros((0, 0), dtype=np.uint8)
        for method in ALL_METHODS:
            with (
                self.subTest(method=method),
                self.assertRaisesRegex(ValueError, 'at least one pixel'),
            ):
                apply_dithering(empty_image, method)

    def test_image_shape_validation(self):
        """Shapes that disagree with is_color should raise ValueError."""
        cases = [
            (np.zeros((2, 2, 3), dtype=np.uint8), False, 'grayscale image must have shape'),
            (np.zeros((4,), dtype=np.uint8), False, 'grayscale image must have shape'),
            (np.zeros((2, 2), dtype=np.uint8), True, 'color image must have shape'),
            (np.zeros((2, 2, 4), dtype=np.uint8), True, 'color image must have shape'),
        ]
        for method in ALL_METHODS:
            for image, is_color, message in cases:
                with (
                    self.subTest(
                        method=method,
                        shape=image.shape,
                        is_color=is_color,
                    ),
                    self.assertRaisesRegex(ValueError, message),
                ):
                    apply_dithering(image, method, is_color=is_color)

    def test_invalid_dither_strength_raises(self):
        """Out-of-range or non-finite strengths should raise ValueError."""
        functions = [
            floyd_steinberg_dither,
            atkinson_dither,
            jarvis_judice_ninke_dither,
            sierra_dither,
            sierra_lite_dither,
        ]
        for function in functions:
            for strength in (-0.1, 1.5, float('nan')):
                with (
                    self.subTest(
                        function=function.__name__,
                        strength=strength,
                    ),
                    self.assertRaisesRegex(
                        ValueError,
                        'between 0.0 and 1.0',
                    ),
                ):
                    function(self.test_image, dither_strength=strength)

    def test_invalid_palette_raises(self):
        """Invalid color palettes should raise ValueError for every method."""
        color_image = np.zeros((2, 2, 3), dtype=np.uint8)
        cases = [
            ([], 'at least one color'),
            ([(0, 0)], 'sequence of'),
            ([1, 2, 3], 'sequence of'),
            ([(0, 0, 0), (1, 2)], 'sequence of'),
            ([(0, 0, 0), (1, 2, 3, 4)], 'sequence of'),
            ([('a', 'b', 'c')], 'sequence of'),
            ([object()], 'sequence of'),
            ([(0, 0, float('nan'))], 'finite numbers'),
            ([(0, 0, float('inf'))], 'finite numbers'),
            ([(-1, 0, 0)], 'between 0 and 255'),
            ([(0, 0, 256)], 'between 0 and 255'),
        ]
        for method in ALL_METHODS:
            for palette, message in cases:
                with (
                    self.subTest(method=method, palette=palette),
                    self.assertRaisesRegex(ValueError, message),
                ):
                    apply_dithering(
                        color_image,
                        method,
                        is_color=True,
                        palette=palette,
                    )

    def test_invalid_threshold_variance_raises(self):
        """Negative or non-finite variance should raise ValueError."""
        for variance in (-1, float('nan'), float('inf')):
            with (
                self.subTest(variance=variance),
                self.assertRaisesRegex(
                    ValueError,
                    'threshold_variance must be a non-negative finite number',
                ),
            ):
                random_dither(
                    self.test_image,
                    threshold_variance=variance,
                )

    def test_invalid_seed_raises(self):
        """Non-integer or negative seeds should raise ValueError."""
        for seed in (-1, 1.5, 'abc'):
            with (
                self.subTest(seed=seed),
                self.assertRaisesRegex(
                    ValueError,
                    'seed must be a non-negative integer',
                ),
            ):
                random_dither(self.test_image, seed=seed)


class TestRandomSeed(unittest.TestCase):
    """Tests for reproducible random dithering."""

    def test_seeded_random_dither_is_reproducible(self):
        """The same seed should produce identical grayscale and color output."""
        grayscale = np.full((32, 32), 128, dtype=np.uint8)
        color = np.full((32, 32, 3), 128, dtype=np.uint8)

        first_gray = random_dither(grayscale, threshold_variance=50, seed=42)
        second_gray = random_dither(grayscale, threshold_variance=50, seed=42)
        first_color = random_dither(
            color,
            threshold_variance=50,
            is_color=True,
            seed=42,
        )
        second_color = random_dither(
            color,
            threshold_variance=50,
            is_color=True,
            seed=42,
        )

        np.testing.assert_array_equal(first_gray, second_gray)
        np.testing.assert_array_equal(first_color, second_color)

    def test_different_seeds_change_output(self):
        """Different seeds should produce different random patterns."""
        grayscale = np.full((32, 32), 128, dtype=np.uint8)
        color = np.full((32, 32, 3), 128, dtype=np.uint8)

        self.assertFalse(
            np.array_equal(
                random_dither(grayscale, threshold_variance=50, seed=42),
                random_dither(grayscale, threshold_variance=50, seed=43),
            )
        )
        self.assertFalse(
            np.array_equal(
                random_dither(
                    color,
                    threshold_variance=50,
                    is_color=True,
                    seed=42,
                ),
                random_dither(
                    color,
                    threshold_variance=50,
                    is_color=True,
                    seed=43,
                ),
            )
        )

    def test_apply_dithering_forwards_seed(self):
        """apply_dithering should pass seed through to random_dither."""
        grayscale = np.full((16, 16), 128, dtype=np.uint8)
        expected = random_dither(grayscale, threshold_variance=30, seed=7)
        result = apply_dithering(
            grayscale,
            'random',
            threshold_variance=30,
            seed=7,
        )
        np.testing.assert_array_equal(result, expected)

    def test_random_dither_does_not_touch_global_numpy_state(self):
        """Random dithering should use only its local generator."""
        image = np.full((16, 16), 128, dtype=np.uint8)
        np.random.seed(1234)
        expected = np.random.random(5)
        np.random.seed(1234)
        random_dither(image, seed=7)
        random_dither(image)
        actual = np.random.random(5)
        np.testing.assert_array_equal(actual, expected)

    def test_random_dither_color_uses_default_palette(self):
        """Color random dithering should default to the standard palette."""
        image = np.full((16, 16, 3), 128, dtype=np.uint8)
        result = random_dither(image, is_color=True, seed=1)
        unique_colors = np.unique(result.reshape(-1, 3), axis=0)
        for color in unique_colors:
            self.assertIn(tuple(int(value) for value in color), DEFAULT_COLOR_PALETTE)


class TestEdgeCaseImages(unittest.TestCase):
    """Tests for degenerate images across all methods."""

    def test_single_pixel_all_methods_grayscale(self):
        """Every method should handle a 1x1 grayscale image."""
        single_pixel = np.array([[128]], dtype=np.uint8)
        for method in ALL_METHODS:
            with self.subTest(method=method):
                result = apply_dithering(single_pixel, method)
                self.assertEqual(result.shape, single_pixel.shape)
                self.assertEqual(result.dtype, np.uint8)
                self.assertIn(int(result[0, 0]), (0, 255))

    def test_single_pixel_all_methods_color(self):
        """Every method should handle a 1x1 color image."""
        palette = [(0, 0, 0), (255, 255, 255)]
        single_pixel = np.array([[[128, 128, 128]]], dtype=np.uint8)
        for method in ALL_METHODS:
            with self.subTest(method=method):
                result = apply_dithering(
                    single_pixel,
                    method,
                    is_color=True,
                    palette=palette,
                )
                self.assertEqual(result.shape, single_pixel.shape)
                self.assertEqual(result.dtype, np.uint8)
                pixel = tuple(int(value) for value in result[0, 0])
                self.assertIn(pixel, palette)

    def test_one_color_palette_all_color_methods(self):
        """A one-color palette should map every pixel to that color."""
        palette = [(10, 20, 30)]
        image = np.array(
            [
                [[0, 255, 128], [64, 32, 200]],
                [[200, 10, 50], [128, 128, 128]],
            ],
            dtype=np.uint8,
        )
        expected = np.broadcast_to(
            np.array(palette[0], dtype=np.uint8),
            image.shape,
        )
        for method in ALL_METHODS:
            with self.subTest(method=method):
                result = apply_dithering(
                    image,
                    method,
                    is_color=True,
                    palette=palette,
                )
                self.assertEqual(result.shape, image.shape)
                self.assertEqual(result.dtype, np.uint8)
                np.testing.assert_array_equal(result, expected)


class TestGifExport(unittest.TestCase):
    """Tests for GIF palette conversion."""

    def setUp(self):
        """Set up sample grayscale and color images for GIF tests."""
        self.grayscale_image = np.random.randint(0, 256, (20, 20), dtype=np.uint8)
        self.color_image = np.random.randint(0, 256, (20, 20, 3), dtype=np.uint8)

    def test_frame_to_gif_image_grayscale(self):
        """Grayscale dithered frames should convert to a 2-color palette image."""
        dithered = floyd_steinberg_dither(self.grayscale_image)
        gif_image = frame_to_gif_image(dithered, is_color=False)

        self.assertIsInstance(gif_image, Image.Image)
        self.assertEqual(gif_image.mode, 'P')
        self.assertEqual(gif_image.size, (20, 20))

    def test_frame_to_gif_image_color_exact_palette(self):
        """Color dithered frames should map exactly onto the dithering palette."""
        # Palette is in OpenCV's BGR channel order, matching frame_to_gif_image's input.
        # The intended *visible* RGB colors are written out literally below (not derived
        # by reproducing the function's own BGR-to-RGB conversion) so this test fails if
        # that conversion is missing or wrong: black, white, blue, green.
        bgr_palette = [(0, 0, 0), (255, 255, 255), (255, 0, 0), (0, 255, 0)]
        expected_rgb_colors = {(0, 0, 0), (255, 255, 255), (0, 0, 255), (0, 255, 0)}

        # Build the frame directly from the palette (rather than running actual
        # dithering on random data) so every palette entry is guaranteed to appear;
        # the nearest-color selection for dithering is not guaranteed to hit every entry.
        rows = [bgr_palette[x % len(bgr_palette)] for x in range(20)]
        dithered = np.array([rows for _ in range(20)], dtype=np.uint8)

        gif_image = frame_to_gif_image(dithered, is_color=True, palette=bgr_palette)

        self.assertIsInstance(gif_image, Image.Image)
        self.assertEqual(gif_image.mode, 'P')

        rgb_image = gif_image.convert('RGB')
        result_colors = {
            tuple(int(v) for v in color) for color in np.array(rgb_image).reshape(-1, 3)
        }

        self.assertEqual(result_colors, expected_rgb_colors)

    def test_frame_to_gif_image_default_palette(self):
        """When no palette is supplied, the default color palette should be used."""
        dithered = floyd_steinberg_dither(self.color_image, is_color=True)
        gif_image = frame_to_gif_image(dithered, is_color=True, palette=None)

        self.assertIsInstance(gif_image, Image.Image)
        self.assertLessEqual(len(gif_image.getcolors(maxcolors=256)), len(DEFAULT_COLOR_PALETTE))

    def test_frame_to_gif_image_validates_frame(self):
        """frame_to_gif_image should reject invalid frames."""
        cases = [
            ([[0, 1], [2, 3]], False, TypeError, 'numpy.ndarray'),
            (np.zeros((4, 4), dtype=np.float32), False, ValueError, 'dtype uint8'),
            (np.zeros((0, 0), dtype=np.uint8), False, ValueError, 'at least one pixel'),
            (
                np.zeros((4, 4, 3), dtype=np.uint8),
                False,
                ValueError,
                'grayscale image must have shape',
            ),
            (np.zeros((4, 4), dtype=np.uint8), True, ValueError, 'color image must have shape'),
            (np.zeros((4, 4, 4), dtype=np.uint8), True, ValueError, 'color image must have shape'),
        ]
        for frame, is_color, error, message in cases:
            with (
                self.subTest(
                    shape=getattr(frame, 'shape', None),
                    is_color=is_color,
                ),
                self.assertRaisesRegex(error, message),
            ):
                frame_to_gif_image(frame, is_color=is_color)

    def test_frame_to_gif_image_validates_color_palette(self):
        """frame_to_gif_image should reject invalid color palettes."""
        cases = [
            ([], 'at least one color'),
            ([(0, 0)], 'sequence of'),
        ]
        for palette, message in cases:
            with (
                self.subTest(palette=palette),
                self.assertRaisesRegex(ValueError, message),
            ):
                frame_to_gif_image(
                    self.color_image,
                    is_color=True,
                    palette=palette,
                )

    def test_frame_to_gif_image_grayscale_ignores_palette(self):
        """Grayscale GIF conversion should ignore an invalid palette."""
        dithered = floyd_steinberg_dither(self.grayscale_image)
        gif_image = frame_to_gif_image(dithered, is_color=False, palette=[])
        self.assertEqual(gif_image.mode, 'P')


def write_test_video(path, frame_count=3, width=16, height=16, fps=10.0):
    """Write a small synthetic AVI video for pipeline and CLI tests."""
    fourcc = cv2.VideoWriter_fourcc(*'MJPG')
    writer = cv2.VideoWriter(path, fourcc, fps, (width, height))
    if not writer.isOpened():
        writer.release()
        raise RuntimeError(f'OpenCV could not create a test video at {path}')

    try:
        for index in range(frame_count):
            shade = 32 + (index * 192 // max(frame_count - 1, 1))
            frame = np.full((height, width, 3), shade, dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()


class FakeProcess:
    """Stand-in for subprocess.Popen used by MP4 export tests."""

    def __init__(self, returncode=0, error=b''):
        """Store the simulated return code, stderr bytes, and written frames."""
        self.command = []
        self.kwargs = {}
        self.stdin = self
        self.written = []
        self.closed = False
        self.returncode = returncode
        self.error = error

    def write(self, data):
        """Record written bytes and return their length."""
        self.written.append(data)
        return len(data)

    def close(self):
        """Mark the process input as closed."""
        self.closed = True

    def wait(self):
        """Return the configured exit status."""
        return self.returncode


class FakePopen:
    """Scripted replacement for subprocess.Popen in MP4 export tests."""

    def __init__(self, *outcomes):
        """Queue FakeProcess instances or exceptions for successive calls."""
        self.outcomes = list(outcomes) or [FakeProcess(), FakeProcess()]
        self.calls = []

    def __call__(self, command, **kwargs):
        """Record the command and return or raise the next scripted outcome."""
        outcome = self.outcomes[min(len(self.calls), len(self.outcomes) - 1)]
        self.calls.append((command, kwargs))
        if isinstance(outcome, Exception):
            raise outcome
        outcome.command = command
        outcome.kwargs = kwargs
        stderr_file = kwargs.get('stderr')
        if outcome.error and stderr_file is not None:
            stderr_file.write(outcome.error)
        return outcome


def write_av_test_video(
    path,
    video_duration,
    audio_duration,
    fps=10.0,
    width=16,
    height=16,
    shortest=False,
):
    """Create a synthetic H.264/AAC MP4 fixture with FFmpeg."""
    command = [
        'ffmpeg',
        '-y',
        '-loglevel',
        'error',
        '-f',
        'lavfi',
        '-i',
        f'color=c=gray:s={width}x{height}:r={fps:g}:d={video_duration:g}',
        '-f',
        'lavfi',
        '-i',
        f'sine=frequency=440:duration={audio_duration:g}',
        '-c:v',
        'libx264',
        '-pix_fmt',
        'yuv420p',
        '-c:a',
        'aac',
    ]
    if shortest:
        command.append('-shortest')
    command.append(path)
    subprocess.run(command, check=True)


def probe_duration(path, stream=None):
    """Return the container or selected stream duration reported by ffprobe."""
    command = ['ffprobe', '-v', 'error']
    if stream is not None:
        command.extend(['-select_streams', stream])
    entries = 'format=duration' if stream is None else 'stream=duration'
    command.extend(['-show_entries', entries, '-of', 'csv=p=0', path])
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    return float(result.stdout.strip())


class TestTimeParsing(unittest.TestCase):
    """Tests for parse_time."""

    def test_parse_time_seconds(self):
        """Plain seconds should parse to float seconds."""
        cases = [('0', 0.0), ('12', 12.0), ('12.5', 12.5), (' 3 ', 3.0)]
        for value, expected in cases:
            with self.subTest(value=value):
                self.assertEqual(parse_time(value), expected)

    def test_parse_time_minutes_and_seconds(self):
        """MM:SS values should convert to total seconds."""
        cases = [('01:30', 90.0), ('0:00.5', 0.5), ('2:05.25', 125.25)]
        for value, expected in cases:
            with self.subTest(value=value):
                self.assertEqual(parse_time(value), expected)

    def test_parse_time_rejects_invalid_values(self):
        """Invalid time strings should raise ValueError."""
        invalid_values = [
            '',
            'abc',
            '-1',
            '-0.5',
            'nan',
            'inf',
            '1:60',
            '1:-1',
            '-1:30',
            '1:2:3',
            'a:10',
            '1:abc',
        ]
        for value in invalid_values:
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(ValueError, 'expected seconds or MM:SS'),
            ):
                parse_time(value)


class TestFpsHelpers(unittest.TestCase):
    """Tests for frame-rate helpers."""

    def test_resolve_fps_prefers_explicit_positive_value(self):
        """An explicit positive fps should override the source frame rate."""
        self.assertEqual(_resolve_fps(24, 10.0), 24.0)

    def test_resolve_fps_uses_source_when_explicit_missing_or_non_positive(self):
        """Missing or non-positive fps should fall back to the source rate."""
        self.assertEqual(_resolve_fps(None, 10.0), 10.0)
        self.assertEqual(_resolve_fps(0, 10.0), 10.0)

    def test_resolve_fps_falls_back_to_30(self):
        """Both unavailable frame rates should fall back to 30."""
        self.assertEqual(_resolve_fps(None, 0.0), 30.0)

    def test_source_fps_reads_video_frame_rate(self):
        """The helper should read fps from OpenCV and release the capture."""
        fake_capture = MagicMock()
        fake_capture.get.return_value = 24.0

        with patch('video_dithering.cv2.VideoCapture', return_value=fake_capture):
            self.assertEqual(_source_fps('input.mp4'), 24.0)

        fake_capture.release.assert_called_once()

    def test_source_fps_falls_back_to_30_when_unavailable(self):
        """A missing source frame rate should fall back to 30."""
        fake_capture = MagicMock()
        fake_capture.get.return_value = 0.0

        with patch('video_dithering.cv2.VideoCapture', return_value=fake_capture):
            self.assertEqual(_source_fps('input.mp4'), 30.0)


class TestVideoPipeline(unittest.TestCase):
    """Tests for the video processing pipeline."""

    def setUp(self):
        """Set up a temporary directory and sample input video."""
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.video_path = os.path.join(self.temp_dir.name, 'input.avi')
        write_test_video(self.video_path)

    def test_process_video_exports_png_frames(self):
        """process_video should write one PNG per frame and return the count."""
        output_dir = os.path.join(self.temp_dir.name, 'frames')
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            frame_count = process_video(
                self.video_path,
                output_dir,
                method='ordered',
                target_width=8,
                target_height=8,
                max_frames=2,
            )

        self.assertEqual(frame_count, 2)
        self.assertEqual(
            sorted(os.listdir(output_dir)),
            ['frame_0000.png', 'frame_0001.png'],
        )
        frame_path = os.path.join(output_dir, 'frame_0000.png')
        frame = cv2.imread(frame_path, cv2.IMREAD_UNCHANGED)
        self.assertEqual(frame.shape, (8, 8))
        self.assertTrue(np.all((frame == 0) | (frame == 255)))

    def test_process_video_removes_stale_frames(self):
        """PNG export should delete stale frame files, leaving directories and other files."""
        output_dir = os.path.join(self.temp_dir.name, 'frames')
        os.makedirs(output_dir)
        stale_path = os.path.join(output_dir, 'frame_0005.png')
        cv2.imwrite(stale_path, np.zeros((4, 4), dtype=np.uint8))
        backup_dir = os.path.join(output_dir, 'frame_backup.png')
        os.makedirs(backup_dir)
        keep_path = os.path.join(output_dir, 'notes.txt')
        with open(keep_path, 'w', encoding='utf-8') as handle:
            handle.write('keep')

        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            frame_count = process_video(
                self.video_path,
                output_dir,
                method='ordered',
                target_width=8,
                target_height=8,
                max_frames=2,
            )

        self.assertEqual(frame_count, 2)
        self.assertFalse(os.path.exists(stale_path))
        self.assertTrue(os.path.isdir(backup_dir))
        self.assertTrue(os.path.exists(keep_path))
        self.assertEqual(
            sorted(
                name
                for name in os.listdir(output_dir)
                if name.endswith('.png') and os.path.isfile(os.path.join(output_dir, name))
            ),
            ['frame_0000.png', 'frame_0001.png'],
        )

    def test_process_video_exports_gif(self):
        """GIF export should write an animated file with the processed frames."""
        gif_path = os.path.join(self.temp_dir.name, 'output.gif')
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            frame_count = process_video(
                self.video_path,
                gif_path,
                method='ordered',
                target_width=8,
                target_height=8,
                max_frames=2,
                export_gif=True,
                fps=10,
            )

        self.assertEqual(frame_count, 2)
        self.assertTrue(os.path.isfile(gif_path))
        with Image.open(gif_path) as gif:
            self.assertEqual(gif.size, (8, 8))
            self.assertEqual(gif.n_frames, 2)

    def test_process_video_color_mode(self):
        """process_video should keep color frames when is_color is True."""
        output_dir = os.path.join(self.temp_dir.name, 'color_frames')
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            frame_count = process_video(
                self.video_path,
                output_dir,
                method='ordered',
                target_width=8,
                target_height=8,
                max_frames=2,
                is_color=True,
            )

        self.assertEqual(frame_count, 2)
        frame_path = os.path.join(output_dir, 'frame_0000.png')
        frame = cv2.imread(frame_path, cv2.IMREAD_UNCHANGED)
        self.assertEqual(frame.shape, (8, 8, 3))

    def test_process_video_capture_open_failure_returns_zero(self):
        """A file that OpenCV cannot open should return 0 and report the error."""
        output_dir = os.path.join(self.temp_dir.name, 'unopenable_frames')
        stderr = io.StringIO()
        fake_capture = MagicMock()
        fake_capture.isOpened.return_value = False

        with (
            patch('video_dithering.cv2.VideoCapture', return_value=fake_capture),
            redirect_stdout(io.StringIO()),
            redirect_stderr(stderr),
        ):
            frame_count = process_video(self.video_path, output_dir)

        self.assertEqual(frame_count, 0)
        self.assertIn('Cannot open video file', stderr.getvalue())
        self.assertFalse(os.path.exists(output_dir))

    def test_process_video_write_failure_returns_zero_without_cleanup(self):
        """A failed PNG write should return 0, report an error, and keep old frames."""
        output_dir = os.path.join(self.temp_dir.name, 'write_failure_frames')
        os.makedirs(output_dir)
        stale_path = os.path.join(output_dir, 'frame_0005.png')
        cv2.imwrite(stale_path, np.zeros((4, 4), dtype=np.uint8))
        stderr = io.StringIO()

        with (
            patch('video_dithering.cv2.imwrite', side_effect=[True, False]),
            redirect_stdout(io.StringIO()),
            redirect_stderr(stderr),
        ):
            frame_count = process_video(
                self.video_path,
                output_dir,
                method='ordered',
                target_width=8,
                target_height=8,
                max_frames=2,
            )

        self.assertEqual(frame_count, 0)
        self.assertIn('Failed to write frame', stderr.getvalue())
        self.assertTrue(os.path.exists(stale_path))

    def test_process_video_gif_uses_source_fps_when_fps_not_positive(self):
        """GIF export should fall back to the source frame rate when fps is zero."""
        gif_path = os.path.join(self.temp_dir.name, 'source_fps.gif')
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            frame_count = process_video(
                self.video_path,
                gif_path,
                method='ordered',
                target_width=8,
                target_height=8,
                max_frames=2,
                export_gif=True,
                fps=0,
            )

        self.assertEqual(frame_count, 2)
        with Image.open(gif_path) as gif:
            self.assertEqual(gif.n_frames, 2)
            self.assertEqual(gif.info.get('duration'), 100)

    def test_process_video_gif_falls_back_to_30_fps(self):
        """GIF export should use 30 fps when both fps and source frame rate are zero."""
        gif_path = os.path.join(self.temp_dir.name, 'fallback_fps.gif')
        black_frame = np.zeros((8, 8, 3), dtype=np.uint8)
        white_frame = np.full((8, 8, 3), 255, dtype=np.uint8)
        fake_capture = MagicMock()
        fake_capture.isOpened.return_value = True
        fake_capture.get.return_value = 0.0
        fake_capture.read.side_effect = [
            (True, black_frame),
            (True, white_frame),
            (False, None),
        ]

        with (
            patch('video_dithering.cv2.VideoCapture', return_value=fake_capture),
            redirect_stdout(io.StringIO()),
            redirect_stderr(io.StringIO()),
        ):
            frame_count = process_video(
                self.video_path,
                gif_path,
                method='ordered',
                target_width=8,
                target_height=8,
                max_frames=2,
                export_gif=True,
                fps=0,
            )

        self.assertEqual(frame_count, 2)
        with Image.open(gif_path) as gif:
            self.assertEqual(gif.n_frames, 2)
            self.assertEqual(gif.info.get('duration'), 30)

    def test_process_video_missing_input_returns_zero(self):
        """A missing input should return 0, report the error, and write nothing."""
        missing_path = os.path.join(self.temp_dir.name, 'missing.avi')
        output_dir = os.path.join(self.temp_dir.name, 'missing_frames')
        stderr = io.StringIO()

        with redirect_stdout(io.StringIO()), redirect_stderr(stderr):
            frame_count = process_video(missing_path, output_dir)

        self.assertEqual(frame_count, 0)
        self.assertIn('Cannot open video file', stderr.getvalue())
        self.assertFalse(os.path.exists(output_dir))

    def test_process_video_empty_video_returns_zero(self):
        """A video with no decodable frames should return 0 and leave output untouched."""
        empty_path = os.path.join(self.temp_dir.name, 'empty.avi')
        write_test_video(empty_path, frame_count=0)
        output_dir = os.path.join(self.temp_dir.name, 'empty_frames')
        os.makedirs(output_dir)
        stale_path = os.path.join(output_dir, 'frame_0000.png')
        cv2.imwrite(stale_path, np.zeros((4, 4), dtype=np.uint8))
        stderr = io.StringIO()

        with redirect_stdout(io.StringIO()), redirect_stderr(stderr):
            frame_count = process_video(empty_path, output_dir)

        self.assertEqual(frame_count, 0)
        self.assertIn('No frames were processed', stderr.getvalue())
        self.assertTrue(os.path.exists(stale_path))

    def test_process_video_empty_video_gif_returns_zero_without_creating_file(self):
        """An empty video should not create a GIF file."""
        empty_path = os.path.join(self.temp_dir.name, 'empty_gif.avi')
        write_test_video(empty_path, frame_count=0)
        gif_path = os.path.join(self.temp_dir.name, 'empty.gif')
        stderr = io.StringIO()

        with redirect_stdout(io.StringIO()), redirect_stderr(stderr):
            frame_count = process_video(
                empty_path,
                gif_path,
                method='ordered',
                target_width=8,
                target_height=8,
                export_gif=True,
            )

        self.assertEqual(frame_count, 0)
        self.assertIn('No frames were processed', stderr.getvalue())
        self.assertFalse(os.path.exists(gif_path))

    def test_process_video_gif_default_uses_source_fps_and_exact_palette(self):
        """GIF export should use source fps by default and preserve palette colors."""
        gif_path = os.path.join(self.temp_dir.name, 'source_default.gif')
        palette = [(0, 0, 0), (255, 255, 255), (255, 0, 0), (0, 255, 0)]
        expected_rgb = {(0, 0, 0), (255, 255, 255), (0, 0, 255), (0, 255, 0)}

        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            frame_count = process_video(
                self.video_path,
                gif_path,
                method='ordered',
                target_width=8,
                target_height=8,
                max_frames=2,
                is_color=True,
                export_gif=True,
                gif_loop=1,
                palette=palette,
            )

        self.assertEqual(frame_count, 2)
        with Image.open(gif_path) as gif:
            self.assertEqual(gif.n_frames, 2)
            self.assertEqual(gif.info.get('duration'), 100)
            self.assertEqual(gif.info.get('loop'), 1)
            for index in range(gif.n_frames):
                gif.seek(index)
                rgb = np.array(gif.convert('RGB'))
                colors = {tuple(int(value) for value in color) for color in rgb.reshape(-1, 3)}
                self.assertTrue(colors)
                self.assertTrue(colors.issubset(expected_rgb))

    def test_process_video_start_and_duration_select_frames(self):
        """start_time seeks to a frame and duration caps the selected section."""
        output_dir = os.path.join(self.temp_dir.name, 'range_frames')
        stdout = io.StringIO()

        with redirect_stdout(stdout), redirect_stderr(io.StringIO()):
            frame_count = process_video(
                self.video_path,
                output_dir,
                method='ordered',
                target_width=8,
                target_height=8,
                start_time=0.2,
                duration=0.1,
            )

        self.assertEqual(frame_count, 1)
        self.assertEqual(os.listdir(output_dir), ['frame_0000.png'])
        frame = cv2.imread(
            os.path.join(output_dir, 'frame_0000.png'),
            cv2.IMREAD_UNCHANGED,
        )
        self.assertGreater(frame.mean(), 150)
        self.assertNotIn('Notice', stdout.getvalue())

    def test_process_video_frames_limit_prints_truncation_notice(self):
        """Stopping at --frames should report how many frames remain."""
        output_dir = os.path.join(self.temp_dir.name, 'truncated_frames')
        stdout = io.StringIO()

        with redirect_stdout(stdout), redirect_stderr(io.StringIO()):
            frame_count = process_video(
                self.video_path,
                output_dir,
                method='ordered',
                target_width=8,
                target_height=8,
                max_frames=2,
            )

        self.assertEqual(frame_count, 2)
        self.assertIn('frames left unprocessed: 1', stdout.getvalue())

    def test_process_video_frames_limit_with_duration_prints_notice(self):
        """--frames should report remaining frames inside a longer duration."""
        output_dir = os.path.join(self.temp_dir.name, 'truncated_duration_frames')
        stdout = io.StringIO()

        with redirect_stdout(stdout), redirect_stderr(io.StringIO()):
            frame_count = process_video(
                self.video_path,
                output_dir,
                method='ordered',
                target_width=8,
                target_height=8,
                max_frames=2,
                duration=0.3,
            )

        self.assertEqual(frame_count, 2)
        self.assertIn('frames left unprocessed: 1', stdout.getvalue())

    def test_process_video_scale_png_uses_nearest_neighbor(self):
        """--scale should enlarge PNG frames by exact pixel replication."""
        output_dir = os.path.join(self.temp_dir.name, 'scaled_frames')

        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            frame_count = process_video(
                self.video_path,
                output_dir,
                method='ordered',
                target_width=8,
                target_height=8,
                max_frames=1,
                scale=3,
            )

        self.assertEqual(frame_count, 1)
        frame = cv2.imread(
            os.path.join(output_dir, 'frame_0000.png'),
            cv2.IMREAD_UNCHANGED,
        )
        self.assertEqual(frame.shape, (24, 24))
        expected = np.repeat(np.repeat(frame[::3, ::3], 3, axis=0), 3, axis=1)
        np.testing.assert_array_equal(frame, expected)

    def test_process_video_scale_gif(self):
        """--scale should enlarge GIF frames."""
        gif_path = os.path.join(self.temp_dir.name, 'scaled.gif')

        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            frame_count = process_video(
                self.video_path,
                gif_path,
                method='ordered',
                target_width=8,
                target_height=8,
                max_frames=2,
                export_gif=True,
                fps=10,
                scale=2,
            )

        self.assertEqual(frame_count, 2)
        with Image.open(gif_path) as gif:
            self.assertEqual(gif.size, (16, 16))
            self.assertEqual(gif.n_frames, 2)

    def test_process_video_mp4_streams_frames_to_ffmpeg(self):
        """MP4 export should stream frames, then mux audio bounded by their duration."""
        output_path = os.path.join(self.temp_dir.name, 'nested', 'output.mp4')
        fake_popen = FakePopen()
        stdout = io.StringIO()

        with (
            patch('video_dithering.subprocess.Popen', fake_popen),
            redirect_stdout(stdout),
            redirect_stderr(io.StringIO()),
        ):
            frame_count = process_video(
                self.video_path,
                output_path,
                method='ordered',
                target_width=8,
                target_height=8,
                max_frames=2,
            )

        self.assertEqual(frame_count, 2)
        self.assertEqual(len(fake_popen.calls), 2)
        encode_command, encode_kwargs = fake_popen.calls[0]
        mux_command, mux_kwargs = fake_popen.calls[1]
        temp_video_path = encode_command[-1]
        self.assertEqual(
            encode_command,
            [
                'ffmpeg',
                '-y',
                '-loglevel',
                'error',
                '-f',
                'rawvideo',
                '-pix_fmt',
                'gray',
                '-s',
                '8x8',
                '-r',
                '10',
                '-i',
                'pipe:0',
                '-c:v',
                'libx264',
                '-pix_fmt',
                'yuv420p',
                temp_video_path,
            ],
        )
        self.assertTrue(temp_video_path.endswith('.mp4'))
        self.assertEqual(encode_kwargs.get('stdin'), subprocess.PIPE)
        self.assertEqual(
            mux_command,
            [
                'ffmpeg',
                '-y',
                '-loglevel',
                'error',
                '-i',
                temp_video_path,
                '-ss',
                '0',
                '-i',
                self.video_path,
                '-map',
                '0:v:0',
                '-map',
                '1:a?',
                '-c',
                'copy',
                '-t',
                '0.2',
                output_path,
            ],
        )
        self.assertEqual(mux_kwargs.get('stdin'), subprocess.DEVNULL)
        self.assertIsNot(encode_kwargs.get('stderr'), subprocess.PIPE)
        self.assertIsNot(mux_kwargs.get('stderr'), subprocess.PIPE)
        self.assertTrue(encode_kwargs['stderr'].closed)
        self.assertTrue(mux_kwargs['stderr'].closed)
        encode_process = fake_popen.outcomes[0]
        self.assertEqual(len(encode_process.written), 2)
        self.assertEqual(
            sum(len(chunk) for chunk in encode_process.written),
            2 * 8 * 8,
        )
        self.assertTrue(encode_process.closed)
        self.assertFalse(os.path.exists(temp_video_path))
        self.assertTrue(os.path.isdir(os.path.dirname(output_path)))
        self.assertIn('Exported 2 frames to', stdout.getvalue())

    def test_process_video_mp4_color_scaled_with_range(self):
        """Color MP4 export should stream BGR frames at the scaled size."""
        output_path = os.path.join(self.temp_dir.name, 'color_scaled.mp4')
        fake_popen = FakePopen()

        with (
            patch('video_dithering.subprocess.Popen', fake_popen),
            redirect_stdout(io.StringIO()),
            redirect_stderr(io.StringIO()),
        ):
            frame_count = process_video(
                self.video_path,
                output_path,
                method='ordered',
                target_width=8,
                target_height=8,
                max_frames=2,
                is_color=True,
                start_time=0.1,
                duration=0.1,
                scale=2,
            )

        self.assertEqual(frame_count, 1)
        encode_command = fake_popen.calls[0][0]
        mux_command = fake_popen.calls[1][0]
        self.assertIn('bgr24', encode_command)
        self.assertIn('16x16', encode_command)
        self.assertEqual(mux_command[mux_command.index('-ss') + 1], '0.1')
        self.assertEqual(mux_command[mux_command.index('-t') + 1], '0.1')
        encode_process = fake_popen.outcomes[0]
        self.assertEqual(
            sum(len(chunk) for chunk in encode_process.written),
            16 * 16 * 3,
        )
        self.assertTrue(encode_process.closed)

    def test_process_video_mp4_missing_ffmpeg_returns_zero(self):
        """Missing FFmpeg should return 0 with an error naming ffmpeg."""
        output_path = os.path.join(self.temp_dir.name, 'missing_ffmpeg.mp4')
        stderr = io.StringIO()

        with (
            patch(
                'video_dithering.subprocess.Popen',
                side_effect=FileNotFoundError('ffmpeg not found'),
            ),
            redirect_stdout(io.StringIO()),
            redirect_stderr(stderr),
        ):
            frame_count = process_video(
                self.video_path,
                output_path,
                method='ordered',
                target_width=8,
                target_height=8,
                max_frames=2,
            )

        self.assertEqual(frame_count, 0)
        self.assertIn('ffmpeg', stderr.getvalue())
        self.assertIn('PATH', stderr.getvalue())
        self.assertFalse(os.path.exists(output_path))

    def test_process_video_mp4_ffmpeg_failure_reports_error(self):
        """A nonzero FFmpeg exit should return 0 and include its error output."""
        output_path = os.path.join(self.temp_dir.name, 'failed.mp4')
        fake_process = FakeProcess(returncode=1, error=b'encoder failed')
        fake_popen = FakePopen(fake_process)
        stderr = io.StringIO()

        with (
            patch('video_dithering.subprocess.Popen', fake_popen),
            redirect_stdout(io.StringIO()),
            redirect_stderr(stderr),
        ):
            frame_count = process_video(
                self.video_path,
                output_path,
                method='ordered',
                target_width=8,
                target_height=8,
                max_frames=2,
            )

        self.assertEqual(frame_count, 0)
        self.assertIn('ffmpeg failed to encode', stderr.getvalue())
        self.assertIn('encoder failed', stderr.getvalue())
        self.assertEqual(len(fake_popen.calls), 1)
        self.assertFalse(os.path.exists(fake_popen.calls[0][0][-1]))

    def test_process_video_mp4_broken_pipe_returns_zero(self):
        """FFmpeg closing its input early should surface the encoder failure."""
        output_path = os.path.join(self.temp_dir.name, 'broken_pipe.mp4')
        stderr = io.StringIO()

        class BrokenPipeProcess(FakeProcess):
            def write(self, data):
                raise BrokenPipeError('pipe closed')

            def close(self):
                raise BrokenPipeError('pipe closed')

        fake_popen = FakePopen(BrokenPipeProcess(returncode=1, error=b'pipe broke'))
        with (
            patch('video_dithering.subprocess.Popen', fake_popen),
            redirect_stdout(io.StringIO()),
            redirect_stderr(stderr),
        ):
            frame_count = process_video(
                self.video_path,
                output_path,
                method='ordered',
                target_width=8,
                target_height=8,
                max_frames=2,
            )

        self.assertEqual(frame_count, 0)
        self.assertIn('pipe broke', stderr.getvalue())
        self.assertEqual(len(fake_popen.calls), 1)

    def test_process_video_empty_video_mp4_does_not_start_ffmpeg(self):
        """An empty video should not start FFmpeg or create an MP4 file."""
        empty_path = os.path.join(self.temp_dir.name, 'empty_mp4.avi')
        write_test_video(empty_path, frame_count=0)
        output_path = os.path.join(self.temp_dir.name, 'empty.mp4')
        stderr = io.StringIO()

        with (
            patch('video_dithering.subprocess.Popen') as popen,
            redirect_stdout(io.StringIO()),
            redirect_stderr(stderr),
        ):
            frame_count = process_video(
                empty_path,
                output_path,
                method='ordered',
                target_width=8,
                target_height=8,
            )

        self.assertEqual(frame_count, 0)
        self.assertIn('No frames were processed', stderr.getvalue())
        popen.assert_not_called()
        self.assertFalse(os.path.exists(output_path))

    def test_process_video_mp4_odd_dimensions_rejected(self):
        """MP4 export should reject odd scaled dimensions before starting FFmpeg."""
        cases = [(5, 4, '5x4'), (4, 5, '4x5')]
        for width, height, expected_size in cases:
            with self.subTest(width=width, height=height):
                output_path = os.path.join(
                    self.temp_dir.name,
                    f'odd_{width}x{height}.mp4',
                )
                stderr = io.StringIO()
                with (
                    patch('video_dithering.subprocess.Popen') as popen,
                    redirect_stdout(io.StringIO()),
                    redirect_stderr(stderr),
                ):
                    frame_count = process_video(
                        self.video_path,
                        output_path,
                        method='ordered',
                        target_width=width,
                        target_height=height,
                        max_frames=1,
                    )
                self.assertEqual(frame_count, 0)
                self.assertIn('even width and height', stderr.getvalue())
                self.assertIn(expected_size, stderr.getvalue())
                popen.assert_not_called()
                self.assertFalse(os.path.exists(output_path))

    def test_process_video_mp4_odd_target_with_even_scale_allowed(self):
        """An even scale should make odd target dimensions valid for MP4."""
        output_path = os.path.join(self.temp_dir.name, 'scaled_odd.mp4')
        fake_popen = FakePopen()
        with (
            patch('video_dithering.subprocess.Popen', fake_popen),
            redirect_stdout(io.StringIO()),
            redirect_stderr(io.StringIO()),
        ):
            frame_count = process_video(
                self.video_path,
                output_path,
                method='ordered',
                target_width=5,
                target_height=5,
                max_frames=1,
                scale=2,
            )
        self.assertEqual(frame_count, 1)
        encode_command = fake_popen.calls[0][0]
        self.assertIn('10x10', encode_command)
        self.assertEqual(
            sum(len(chunk) for chunk in fake_popen.outcomes[0].written),
            10 * 10,
        )

    def test_process_video_odd_dimensions_allowed_without_mp4(self):
        """Odd dimensions should remain valid for PNG and GIF exports."""
        output_dir = os.path.join(self.temp_dir.name, 'odd_png')
        gif_path = os.path.join(self.temp_dir.name, 'odd.gif')
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            png_frames = process_video(
                self.video_path,
                output_dir,
                method='ordered',
                target_width=5,
                target_height=7,
                max_frames=1,
            )
            gif_frames = process_video(
                self.video_path,
                gif_path,
                method='ordered',
                target_width=5,
                target_height=7,
                max_frames=1,
                export_gif=True,
                fps=10,
            )
        self.assertEqual(png_frames, 1)
        self.assertEqual(gif_frames, 1)
        frame = cv2.imread(
            os.path.join(output_dir, 'frame_0000.png'),
            cv2.IMREAD_UNCHANGED,
        )
        self.assertEqual(frame.shape, (7, 5))
        with Image.open(gif_path) as gif:
            self.assertEqual(gif.size, (5, 7))

    def test_process_video_mp4_temp_file_failure_returns_zero(self):
        """Failure to create the temporary video file should report an error."""
        output_path = os.path.join(self.temp_dir.name, 'temp_failure.mp4')
        stderr = io.StringIO()
        with (
            patch(
                'video_dithering.tempfile.mkstemp',
                side_effect=OSError('disk full'),
            ),
            patch('video_dithering.subprocess.Popen') as popen,
            redirect_stdout(io.StringIO()),
            redirect_stderr(stderr),
        ):
            frame_count = process_video(
                self.video_path,
                output_path,
                method='ordered',
                target_width=8,
                target_height=8,
                max_frames=1,
            )
        self.assertEqual(frame_count, 0)
        self.assertIn('temporary MP4 file', stderr.getvalue())
        self.assertIn('disk full', stderr.getvalue())
        popen.assert_not_called()

    def test_process_video_mp4_stderr_capture_failure_returns_zero(self):
        """Failure to create the FFmpeg stderr capture should remove the temp MP4."""
        output_path = os.path.join(self.temp_dir.name, 'capture_failure.mp4')
        stderr = io.StringIO()
        real_mkstemp = tempfile.mkstemp
        temp_paths = []

        def record_mkstemp(*args, **kwargs):
            fd, path = real_mkstemp(*args, **kwargs)
            temp_paths.append(path)
            return fd, path

        with (
            patch(
                'video_dithering.tempfile.mkstemp',
                side_effect=record_mkstemp,
            ),
            patch(
                'video_dithering.tempfile.TemporaryFile',
                side_effect=OSError('cannot capture stderr'),
            ),
            patch('video_dithering.subprocess.Popen') as popen,
            redirect_stdout(io.StringIO()),
            redirect_stderr(stderr),
        ):
            frame_count = process_video(
                self.video_path,
                output_path,
                method='ordered',
                target_width=8,
                target_height=8,
                max_frames=1,
            )
        self.assertEqual(frame_count, 0)
        self.assertIn('temporary file', stderr.getvalue())
        self.assertIn('cannot capture stderr', stderr.getvalue())
        popen.assert_not_called()
        self.assertEqual(len(temp_paths), 1)
        self.assertFalse(os.path.exists(temp_paths[0]))

    def test_process_video_mp4_mux_failure_reports_error(self):
        """A failing FFmpeg mux pass should return 0 and report its stderr."""
        output_path = os.path.join(self.temp_dir.name, 'mux_failed.mp4')
        fake_popen = FakePopen(
            FakeProcess(),
            FakeProcess(returncode=1, error=b'mux failed'),
        )
        stderr = io.StringIO()
        with (
            patch('video_dithering.subprocess.Popen', fake_popen),
            redirect_stdout(io.StringIO()),
            redirect_stderr(stderr),
        ):
            frame_count = process_video(
                self.video_path,
                output_path,
                method='ordered',
                target_width=8,
                target_height=8,
                max_frames=2,
            )
        self.assertEqual(frame_count, 0)
        self.assertIn('ffmpeg failed to mux audio into', stderr.getvalue())
        self.assertIn('mux failed', stderr.getvalue())
        self.assertEqual(len(fake_popen.calls), 2)
        self.assertFalse(os.path.exists(fake_popen.calls[0][0][-1]))

    def test_process_video_mp4_mux_start_failure_reports_error(self):
        """Failure to start the FFmpeg mux pass should report an ffmpeg error."""
        output_path = os.path.join(self.temp_dir.name, 'mux_start_failed.mp4')
        fake_popen = FakePopen(
            FakeProcess(),
            FileNotFoundError('ffmpeg gone'),
        )
        stderr = io.StringIO()
        with (
            patch('video_dithering.subprocess.Popen', fake_popen),
            redirect_stdout(io.StringIO()),
            redirect_stderr(stderr),
        ):
            frame_count = process_video(
                self.video_path,
                output_path,
                method='ordered',
                target_width=8,
                target_height=8,
                max_frames=2,
            )
        self.assertEqual(frame_count, 0)
        self.assertIn('ffmpeg could not be started', stderr.getvalue())
        self.assertIn('ffmpeg gone', stderr.getvalue())
        self.assertEqual(len(fake_popen.calls), 2)
        self.assertFalse(os.path.exists(fake_popen.calls[0][0][-1]))

    def test_process_video_mp4_mux_stderr_capture_failure_reports_error(self):
        """Failure to create the mux stderr capture should report an error."""
        output_path = os.path.join(self.temp_dir.name, 'mux_capture_failed.mp4')
        fake_popen = FakePopen(FakeProcess())
        real_temporary_file = tempfile.TemporaryFile
        capture_calls = []

        def open_capture():
            capture_calls.append(1)
            if len(capture_calls) == 1:
                return real_temporary_file()
            raise OSError('mux capture failed')

        stderr = io.StringIO()
        with (
            patch(
                'video_dithering.tempfile.TemporaryFile',
                side_effect=open_capture,
            ),
            patch('video_dithering.subprocess.Popen', fake_popen),
            redirect_stdout(io.StringIO()),
            redirect_stderr(stderr),
        ):
            frame_count = process_video(
                self.video_path,
                output_path,
                method='ordered',
                target_width=8,
                target_height=8,
                max_frames=2,
            )
        self.assertEqual(frame_count, 0)
        self.assertIn('temporary file', stderr.getvalue())
        self.assertIn('mux capture failed', stderr.getvalue())
        self.assertEqual(len(fake_popen.calls), 1)
        self.assertFalse(os.path.exists(fake_popen.calls[0][0][-1]))

    @unittest.skipUnless(
        shutil.which('ffmpeg') and shutil.which('ffprobe'),
        'ffmpeg and ffprobe are required',
    )
    def test_process_video_mp4_real_ffmpeg_copies_audio(self):
        """MP4 export should write a readable H.264 file and copy source audio."""
        source_path = os.path.join(self.temp_dir.name, 'with_audio.mp4')
        subprocess.run(
            [
                'ffmpeg',
                '-y',
                '-loglevel',
                'error',
                '-f',
                'lavfi',
                '-i',
                'color=c=gray:s=16x16:r=10:d=0.3',
                '-f',
                'lavfi',
                '-i',
                'sine=frequency=440:duration=0.3',
                '-c:v',
                'libx264',
                '-pix_fmt',
                'yuv420p',
                '-c:a',
                'aac',
                '-shortest',
                source_path,
            ],
            check=True,
        )
        output_path = os.path.join(self.temp_dir.name, 'with_audio_out.mp4')

        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            frame_count = process_video(
                source_path,
                output_path,
                method='ordered',
                target_width=8,
                target_height=8,
                max_frames=2,
            )

        self.assertEqual(frame_count, 2)
        self.assertTrue(os.path.isfile(output_path))
        capture = cv2.VideoCapture(output_path)
        try:
            self.assertEqual(int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), 8)
            self.assertEqual(int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)), 8)
            self.assertEqual(int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), 2)
        finally:
            capture.release()

        audio_probe = subprocess.run(
            [
                'ffprobe',
                '-v',
                'error',
                '-select_streams',
                'a:0',
                '-show_entries',
                'stream=codec_name',
                '-of',
                'csv=p=0',
                output_path,
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertEqual(audio_probe.stdout.strip(), 'aac')

        video_probe = subprocess.run(
            [
                'ffprobe',
                '-v',
                'error',
                '-select_streams',
                'v:0',
                '-show_entries',
                'stream=codec_name',
                '-of',
                'csv=p=0',
                output_path,
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertEqual(video_probe.stdout.strip(), 'h264')

    @unittest.skipUnless(
        shutil.which('ffmpeg') and shutil.which('ffprobe'),
        'ffmpeg and ffprobe are required',
    )
    def test_process_video_mp4_real_ffmpeg_reports_incompatible_audio(self):
        """Audio codecs the MP4 container rejects should surface a mux error."""
        source_path = os.path.join(self.temp_dir.name, 'mulaw_audio.mov')
        subprocess.run(
            [
                'ffmpeg',
                '-y',
                '-loglevel',
                'error',
                '-f',
                'lavfi',
                '-i',
                'color=c=gray:s=16x16:r=10:d=0.3',
                '-f',
                'lavfi',
                '-i',
                'sine=frequency=440:duration=0.3',
                '-c:v',
                'libx264',
                '-pix_fmt',
                'yuv420p',
                '-c:a',
                'pcm_mulaw',
                '-shortest',
                source_path,
            ],
            check=True,
        )
        output_path = os.path.join(self.temp_dir.name, 'mulaw_audio_out.mp4')
        stderr = io.StringIO()

        with redirect_stdout(io.StringIO()), redirect_stderr(stderr):
            frame_count = process_video(
                source_path,
                output_path,
                method='ordered',
                target_width=8,
                target_height=8,
            )

        self.assertEqual(frame_count, 0)
        self.assertIn('ffmpeg failed to mux audio into', stderr.getvalue())

    @unittest.skipUnless(
        shutil.which('ffmpeg') and shutil.which('ffprobe'),
        'ffmpeg and ffprobe are required',
    )
    def test_process_video_mp4_real_ffmpeg_without_audio(self):
        """MP4 export should produce a video-only file when the source has no audio."""
        source_path = os.path.join(self.temp_dir.name, 'video_only.mp4')
        subprocess.run(
            [
                'ffmpeg',
                '-y',
                '-loglevel',
                'error',
                '-f',
                'lavfi',
                '-i',
                'color=c=gray:s=16x16:r=10:d=0.5',
                '-c:v',
                'libx264',
                '-pix_fmt',
                'yuv420p',
                source_path,
            ],
            check=True,
        )
        output_path = os.path.join(self.temp_dir.name, 'video_only_out.mp4')
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            frame_count = process_video(
                source_path,
                output_path,
                method='ordered',
                target_width=8,
                target_height=8,
            )

        self.assertEqual(frame_count, 5)
        capture = cv2.VideoCapture(output_path)
        try:
            self.assertEqual(int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), 5)
        finally:
            capture.release()
        audio_probe = subprocess.run(
            [
                'ffprobe',
                '-v',
                'error',
                '-select_streams',
                'a:0',
                '-show_entries',
                'stream=index',
                '-of',
                'csv=p=0',
                output_path,
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertEqual(audio_probe.stdout.strip(), '')
        video_probe = subprocess.run(
            [
                'ffprobe',
                '-v',
                'error',
                '-select_streams',
                'v:0',
                '-show_entries',
                'stream=codec_name',
                '-of',
                'csv=p=0',
                output_path,
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertEqual(video_probe.stdout.strip(), 'h264')

    @unittest.skipUnless(
        shutil.which('ffmpeg') and shutil.which('ffprobe'),
        'ffmpeg and ffprobe are required',
    )
    def test_process_video_mp4_real_ffmpeg_bounds_long_audio(self):
        """Copied audio should be trimmed to the actual exported video duration."""
        source_path = os.path.join(self.temp_dir.name, 'long_audio.mp4')
        write_av_test_video(
            source_path,
            video_duration=2,
            audio_duration=2,
            fps=10,
            shortest=True,
        )
        output_path = os.path.join(self.temp_dir.name, 'long_audio_out.mp4')

        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            frame_count = process_video(
                source_path,
                output_path,
                method='ordered',
                target_width=8,
                target_height=8,
                fps=20,
            )

        self.assertEqual(frame_count, 20)
        capture = cv2.VideoCapture(output_path)
        try:
            self.assertEqual(int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), 20)
        finally:
            capture.release()
        video_duration = probe_duration(output_path, 'v:0')
        audio_duration = probe_duration(output_path, 'a:0')
        format_duration = probe_duration(output_path)
        self.assertAlmostEqual(video_duration, 1.0, delta=0.1)
        self.assertGreater(audio_duration, 0.9)
        self.assertLess(audio_duration, 1.5)
        self.assertLess(format_duration, 1.5)

    @unittest.skipUnless(
        shutil.which('ffmpeg') and shutil.which('ffprobe'),
        'ffmpeg and ffprobe are required',
    )
    def test_process_video_mp4_real_ffmpeg_keeps_video_with_short_audio(self):
        """Shorter source audio should not truncate the exported video frames."""
        source_path = os.path.join(self.temp_dir.name, 'short_audio.mp4')
        write_av_test_video(
            source_path,
            video_duration=2,
            audio_duration=0.5,
            fps=10,
        )
        output_path = os.path.join(self.temp_dir.name, 'short_audio_out.mp4')

        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            frame_count = process_video(
                source_path,
                output_path,
                method='ordered',
                target_width=8,
                target_height=8,
            )

        self.assertEqual(frame_count, 20)
        capture = cv2.VideoCapture(output_path)
        try:
            self.assertEqual(int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), 20)
        finally:
            capture.release()
        video_duration = probe_duration(output_path, 'v:0')
        audio_duration = probe_duration(output_path, 'a:0')
        format_duration = probe_duration(output_path)
        self.assertAlmostEqual(video_duration, 2.0, delta=0.1)
        self.assertAlmostEqual(audio_duration, 0.5, delta=0.1)
        self.assertAlmostEqual(format_duration, 2.0, delta=0.1)


class TestCommandLineInterface(unittest.TestCase):
    """Tests for the command-line interface."""

    def setUp(self):
        """Set up a temporary directory, sample video, and working directory."""
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.video_path = os.path.join(self.temp_dir.name, 'input.avi')
        write_test_video(self.video_path)
        original_cwd = os.getcwd()
        self.addCleanup(os.chdir, original_cwd)

    def run_cli(self, *args):
        """Run main() with the given CLI arguments and capture its output."""
        stdout = io.StringIO()
        stderr = io.StringIO()
        exit_code = 0
        with (
            patch.object(sys, 'argv', ['video_dithering.py', *args]),
            redirect_stdout(stdout),
            redirect_stderr(stderr),
        ):
            try:
                main()
            except SystemExit as exc:
                exit_code = exc.code if isinstance(exc.code, int) else 1
        return exit_code, stdout.getvalue(), stderr.getvalue()

    def test_sierra_method_cli(self):
        """The CLI should accept sierra and write dithered PNG frames."""
        output_dir = os.path.join(self.temp_dir.name, 'sierra_frames')

        exit_code, stdout, stderr = self.run_cli(
            self.video_path,
            '-m',
            'sierra',
            '-o',
            output_dir,
            '-w',
            '8',
            '--height',
            '8',
            '-f',
            '2',
        )

        self.assertEqual(exit_code, 0, stderr)
        self.assertTrue(os.path.isfile(os.path.join(output_dir, 'frame_0000.png')))
        self.assertTrue(os.path.isfile(os.path.join(output_dir, 'frame_0001.png')))
        self.assertIn('Done!', stdout)

    def test_sierra_lite_method_cli(self):
        """The CLI should accept sierra_lite and write dithered PNG frames."""
        output_dir = os.path.join(self.temp_dir.name, 'sierra_lite_frames')

        exit_code, stdout, stderr = self.run_cli(
            self.video_path,
            '-m',
            'sierra_lite',
            '-o',
            output_dir,
            '-w',
            '8',
            '--height',
            '8',
            '-f',
            '2',
        )

        self.assertEqual(exit_code, 0, stderr)
        self.assertTrue(os.path.isfile(os.path.join(output_dir, 'frame_0000.png')))
        self.assertTrue(os.path.isfile(os.path.join(output_dir, 'frame_0001.png')))
        self.assertIn('Done!', stdout)

    def test_random_method_cli(self):
        """The CLI should accept random and forward the threshold variance."""
        output_dir = os.path.join(self.temp_dir.name, 'random_frames')

        exit_code, stdout, stderr = self.run_cli(
            self.video_path,
            '-m',
            'random',
            '--threshold-variance',
            '25',
            '-o',
            output_dir,
            '-w',
            '8',
            '--height',
            '8',
            '-f',
            '2',
        )

        self.assertEqual(exit_code, 0, stderr)
        self.assertTrue(os.path.isfile(os.path.join(output_dir, 'frame_0000.png')))
        self.assertIn('Done!', stdout)

    def test_random_method_cli_seed_is_reproducible(self):
        """--seed should make random CLI output reproducible across runs."""
        first_dir = os.path.join(self.temp_dir.name, 'seed_a')
        second_dir = os.path.join(self.temp_dir.name, 'seed_b')
        different_dir = os.path.join(self.temp_dir.name, 'seed_c')
        for output_dir, seed in (
            (first_dir, '42'),
            (second_dir, '42'),
            (different_dir, '43'),
        ):
            exit_code, stdout, stderr = self.run_cli(
                self.video_path,
                '-m',
                'random',
                '--seed',
                seed,
                '-o',
                output_dir,
                '-w',
                '8',
                '--height',
                '8',
                '-f',
                '2',
            )
            self.assertEqual(exit_code, 0, stderr)
            self.assertIn('Done!', stdout)

        with open(os.path.join(first_dir, 'frame_0001.png'), 'rb') as handle:
            first_frame = handle.read()
        with open(os.path.join(second_dir, 'frame_0001.png'), 'rb') as handle:
            second_frame = handle.read()
        with open(os.path.join(different_dir, 'frame_0001.png'), 'rb') as handle:
            different_frame = handle.read()

        self.assertEqual(first_frame, second_frame)
        self.assertNotEqual(first_frame, different_frame)

    def test_script_entry_point_runs_main(self):
        """Running the module as a script should invoke main."""
        output_dir = os.path.join(self.temp_dir.name, 'script_frames')
        script_path = os.path.abspath(video_dithering.__file__)
        stdout = io.StringIO()
        stderr = io.StringIO()

        with (
            patch.object(
                sys,
                'argv',
                [
                    'video_dithering.py',
                    self.video_path,
                    '-o',
                    output_dir,
                    '-w',
                    '8',
                    '--height',
                    '8',
                    '-f',
                    '1',
                ],
            ),
            redirect_stdout(stdout),
            redirect_stderr(stderr),
        ):
            runpy.run_path(script_path, run_name='__main__')

        self.assertTrue(os.path.isfile(os.path.join(output_dir, 'frame_0000.png')))
        self.assertIn('Done!', stdout.getvalue())

    def test_missing_input_exits_with_status_one(self):
        """A missing input file should exit 1 before creating any output."""
        missing_path = os.path.join(self.temp_dir.name, 'missing.avi')
        output_dir = os.path.join(self.temp_dir.name, 'frames')

        exit_code, stdout, stderr = self.run_cli(
            missing_path,
            '-o',
            output_dir,
        )

        self.assertEqual(exit_code, 1)
        self.assertIn('not found', stderr)
        self.assertNotIn('Done!', stdout)
        self.assertFalse(os.path.exists(output_dir))

    def test_zero_frame_video_exits_with_status_one(self):
        """A video with no decodable frames should exit 1 without Done output."""
        empty_path = os.path.join(self.temp_dir.name, 'empty.avi')
        write_test_video(empty_path, frame_count=0)
        output_dir = os.path.join(self.temp_dir.name, 'empty_frames')

        exit_code, stdout, stderr = self.run_cli(
            empty_path,
            '-o',
            output_dir,
            '-w',
            '8',
            '--height',
            '8',
        )

        self.assertEqual(exit_code, 1)
        self.assertIn('No frames were processed', stderr)
        self.assertNotIn('Done!', stdout)

    def test_png_write_failure_exits_with_status_one(self):
        """A failed PNG write should exit 1 without reporting Done."""
        output_dir = os.path.join(self.temp_dir.name, 'write_failure_frames')

        with patch('video_dithering.cv2.imwrite', return_value=False):
            exit_code, stdout, stderr = self.run_cli(
                self.video_path,
                '-o',
                output_dir,
                '-w',
                '8',
                '--height',
                '8',
            )

        self.assertEqual(exit_code, 1)
        self.assertIn('Failed to write frame', stderr)
        self.assertNotIn('Done!', stdout)

    def test_invalid_numeric_options_exit_with_status_one(self):
        """Out-of-range numeric options should exit 1 with a message."""
        cases = [
            (['--threshold-variance', '-1'], '--threshold-variance'),
            (['--gif-loop', '-1'], '--gif-loop'),
            (['-d', '1.5'], 'between 0.0 and 1.0'),
            (['-w', '0'], '--width and --height'),
            (['--height', '0'], '--width and --height'),
            (['-f', '0'], '--frames'),
            (['--scale', '0'], '--scale must be at least 1'),
            (['--fps', '0'], '--fps must be positive'),
            (['--fps', '-5'], '--fps must be positive'),
            (['--seed', '-1'], '--seed must be non-negative'),
            (['--duration', '0'], '--duration must be positive'),
        ]
        for extra_args, expected_message in cases:
            with self.subTest(extra_args=extra_args):
                exit_code, stdout, stderr = self.run_cli(
                    self.video_path,
                    *extra_args,
                )
                self.assertEqual(exit_code, 1)
                self.assertIn(expected_message, stderr)
                self.assertNotIn('Done!', stdout)

    def test_invalid_time_options_exit_with_status_one(self):
        """Malformed --start and --duration values should exit 1 with a message."""
        cases = [
            ['--start', 'abc'],
            ['--start', '-1'],
            ['--start', '1:60'],
            ['--duration', 'abc'],
            ['--duration', '1:60'],
        ]
        for extra_args in cases:
            with self.subTest(extra_args=extra_args):
                exit_code, stdout, stderr = self.run_cli(
                    self.video_path,
                    *extra_args,
                )
                self.assertEqual(exit_code, 1)
                self.assertIn('expected seconds or MM:SS', stderr)
                self.assertNotIn('Done!', stdout)

    def test_png_command_uses_source_fps_by_default(self):
        """The printed FFmpeg command should use the source fps unless --fps is given."""
        output_dir = os.path.join(self.temp_dir.name, 'source_fps_frames')

        exit_code, stdout, stderr = self.run_cli(
            self.video_path,
            '-m',
            'ordered',
            '-o',
            output_dir,
            '-w',
            '8',
            '--height',
            '8',
            '-f',
            '1',
        )
        self.assertEqual(exit_code, 0, stderr)
        self.assertIn('ffmpeg -r 10 -i', stdout)

        override_dir = os.path.join(self.temp_dir.name, 'override_fps_frames')
        exit_code, stdout, stderr = self.run_cli(
            self.video_path,
            '-m',
            'ordered',
            '-o',
            override_dir,
            '-w',
            '8',
            '--height',
            '8',
            '-f',
            '1',
            '--fps',
            '24',
        )
        self.assertEqual(exit_code, 0, stderr)
        self.assertIn('ffmpeg -r 24 -i', stdout)

    def test_cli_start_duration_scale_and_notice(self):
        """--start, --duration, --scale, and truncation notices should work from the CLI."""
        range_dir = os.path.join(self.temp_dir.name, 'range_frames')
        exit_code, stdout, stderr = self.run_cli(
            self.video_path,
            '-m',
            'ordered',
            '-o',
            range_dir,
            '-w',
            '8',
            '--height',
            '8',
            '--start',
            '0:00.1',
            '--duration',
            '0.1',
            '--scale',
            '2',
        )
        self.assertEqual(exit_code, 0, stderr)
        self.assertEqual(os.listdir(range_dir), ['frame_0000.png'])
        frame = cv2.imread(
            os.path.join(range_dir, 'frame_0000.png'),
            cv2.IMREAD_UNCHANGED,
        )
        self.assertEqual(frame.shape, (16, 16))
        self.assertNotIn('Notice', stdout)

        limited_dir = os.path.join(self.temp_dir.name, 'limited_frames')
        exit_code, stdout, stderr = self.run_cli(
            self.video_path,
            '-m',
            'ordered',
            '-o',
            limited_dir,
            '-w',
            '8',
            '--height',
            '8',
            '-f',
            '2',
        )
        self.assertEqual(exit_code, 0, stderr)
        self.assertIn('frames left unprocessed: 1', stdout)

    def test_mp4_output_cli(self):
        """A .mp4 output path should stream frames to FFmpeg and report the MP4."""
        os.chdir(self.temp_dir.name)
        fake_popen = FakePopen()

        with patch('video_dithering.subprocess.Popen', fake_popen):
            exit_code, stdout, stderr = self.run_cli(
                self.video_path,
                '-m',
                'ordered',
                '-o',
                'clip.mp4',
                '-w',
                '8',
                '--height',
                '8',
                '-f',
                '2',
            )

        self.assertEqual(exit_code, 0, stderr)
        self.assertIn('Output MP4 file: clip.mp4', stdout)
        self.assertIn('Done! Your MP4 video is ready: clip.mp4', stdout)
        self.assertEqual(len(fake_popen.calls), 2)
        self.assertEqual(fake_popen.calls[-1][0][-1], 'clip.mp4')
        self.assertEqual(len(fake_popen.outcomes[0].written), 2)

    def test_mp4_odd_dimensions_exit_with_status_one(self):
        """Odd scaled MP4 dimensions should exit 1 before processing."""
        cases = [
            (['-w', '135', '--height', '240', '-o', 'odd.mp4'], '135x240'),
            (['-w', '240', '--height', '135', '-o', 'tall_odd.mp4'], '240x135'),
        ]
        for extra_args, expected_dims in cases:
            with self.subTest(extra_args=extra_args):
                with patch('video_dithering.subprocess.Popen') as popen:
                    exit_code, stdout, stderr = self.run_cli(
                        self.video_path,
                        *extra_args,
                    )
                self.assertEqual(exit_code, 1)
                self.assertIn('even width and height', stderr)
                self.assertIn(expected_dims, stderr)
                self.assertNotIn('Done!', stdout)
                popen.assert_not_called()

    def test_mp4_odd_target_dimensions_allowed_with_even_scale(self):
        """Odd target dimensions should be valid when scale yields even MP4 size."""
        output_path = os.path.join(self.temp_dir.name, 'scaled_odd.mp4')
        fake_popen = FakePopen()
        with patch('video_dithering.subprocess.Popen', fake_popen):
            exit_code, stdout, stderr = self.run_cli(
                self.video_path,
                '-m',
                'ordered',
                '-o',
                output_path,
                '-w',
                '135',
                '--height',
                '240',
                '-f',
                '1',
                '--scale',
                '2',
            )
        self.assertEqual(exit_code, 0, stderr)
        self.assertIn(f'Done! Your MP4 video is ready: {output_path}', stdout)
        encode_command = fake_popen.calls[0][0]
        self.assertIn('270x480', encode_command)
        self.assertEqual(fake_popen.calls[1][0][-1], output_path)

    def test_cli_odd_dimensions_valid_for_png_and_gif(self):
        """Odd dimensions should work for PNG frames and GIF exports."""
        output_dir = os.path.join(self.temp_dir.name, 'cli_odd_frames')
        exit_code, stdout, stderr = self.run_cli(
            self.video_path,
            '-m',
            'ordered',
            '-o',
            output_dir,
            '-w',
            '5',
            '--height',
            '7',
            '-f',
            '1',
        )
        self.assertEqual(exit_code, 0, stderr)
        frame = cv2.imread(
            os.path.join(output_dir, 'frame_0000.png'),
            cv2.IMREAD_UNCHANGED,
        )
        self.assertEqual(frame.shape, (7, 5))
        self.assertIn('Done!', stdout)

        os.chdir(self.temp_dir.name)
        exit_code, stdout, stderr = self.run_cli(
            self.video_path,
            '--gif',
            '-m',
            'ordered',
            '-o',
            'odd_clip.mp4',
            '-w',
            '5',
            '--height',
            '7',
            '-f',
            '1',
        )
        self.assertEqual(exit_code, 0, stderr)
        self.assertIn('Done! Your animated GIF is ready: odd_clip.mp4.gif', stdout)
        with Image.open(os.path.join(self.temp_dir.name, 'odd_clip.mp4.gif')) as gif:
            self.assertEqual(gif.size, (5, 7))

    def test_gif_output_naming(self):
        """--gif output naming should follow the default, extension, and case rules."""
        os.chdir(self.temp_dir.name)
        cases = [
            ([], 'output.gif'),
            (['-o', 'my_animation'], 'my_animation.gif'),
            (['-o', 'custom.gif'], 'custom.gif'),
            (['-o', 'UPPER.GIF'], 'UPPER.GIF'),
            (['-o', 'clip.mp4'], 'clip.mp4.gif'),
        ]
        for extra_args, expected_name in cases:
            with self.subTest(extra_args=extra_args):
                expected_path = os.path.join(self.temp_dir.name, expected_name)
                if os.path.exists(expected_path):
                    os.remove(expected_path)
                exit_code, stdout, stderr = self.run_cli(
                    self.video_path,
                    '--gif',
                    '-m',
                    'ordered',
                    '-w',
                    '8',
                    '--height',
                    '8',
                    '-f',
                    '2',
                    *extra_args,
                )
                self.assertEqual(exit_code, 0, stderr)
                self.assertTrue(os.path.isfile(expected_path))
                self.assertIn('Done!', stdout)


if __name__ == '__main__':
    unittest.main()
