import unittest
import numpy as np
import cv2
import tempfile
import os
import sys
import io
import runpy
from contextlib import redirect_stderr, redirect_stdout
from importlib.metadata import PackageNotFoundError
from unittest.mock import MagicMock, patch
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from video_dithering import (
    floyd_steinberg_dither,
    atkinson_dither,
    jarvis_judice_ninke_dither,
    sierra_dither,
    ordered_dither,
    random_dither,
    apply_dithering,
    frame_to_gif_image,
    process_video,
    main,
    DEFAULT_COLOR_PALETTE,
    _resolve_version,
    __version__,
)

class TestDitheringMethods(unittest.TestCase):
    
    def setUp(self):
        """Set up test fixtures with sample images"""
        self.grayscale_image = np.random.randint(0, 256, (100, 100), dtype=np.uint8)
        self.color_image = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)
        
    def test_floyd_steinberg_grayscale(self):
        """Test Floyd-Steinberg dithering on grayscale image"""
        result = floyd_steinberg_dither(self.grayscale_image, dither_strength=1.0)
        
        self.assertEqual(result.shape, self.grayscale_image.shape)
        self.assertEqual(result.dtype, np.uint8)
        self.assertTrue(np.all((result == 0) | (result == 255)))
        
    def test_floyd_steinberg_color(self):
        """Test Floyd-Steinberg dithering on color image"""
        palette = [(0, 0, 0), (255, 255, 255), (255, 0, 0), (0, 255, 0)]
        result = floyd_steinberg_dither(self.color_image, dither_strength=1.0, 
                                      is_color=True, palette=palette)
        
        self.assertEqual(result.shape, self.color_image.shape)
        self.assertEqual(result.dtype, np.uint8)
        
    def test_atkinson_dither(self):
        """Test Atkinson dithering"""
        result = atkinson_dither(self.grayscale_image, dither_strength=1.0)
        
        self.assertEqual(result.shape, self.grayscale_image.shape)
        self.assertEqual(result.dtype, np.uint8)
        self.assertTrue(np.all((result == 0) | (result == 255)))
        
    def test_atkinson_dither_color(self):
        """Test Atkinson dithering on color image"""
        palette = [(0, 0, 0), (255, 255, 255), (255, 0, 0), (0, 255, 0)]
        result = atkinson_dither(
            self.color_image, dither_strength=1.0, is_color=True, palette=palette,
        )

        self.assertEqual(result.shape, self.color_image.shape)
        self.assertEqual(result.dtype, np.uint8)
        unique_colors = np.unique(result.reshape(-1, 3), axis=0)
        for color in unique_colors:
            self.assertTrue(any(np.array_equal(color, p) for p in palette))

    def test_jarvis_judice_ninke_dither(self):
        """Test Jarvis-Judice-Ninke dithering"""
        result = jarvis_judice_ninke_dither(self.grayscale_image, dither_strength=1.0)
        
        self.assertEqual(result.shape, self.grayscale_image.shape)
        self.assertEqual(result.dtype, np.uint8)
        self.assertTrue(np.all((result == 0) | (result == 255)))
        
    def test_jarvis_judice_ninke_dither_color(self):
        """Test Jarvis-Judice-Ninke dithering on color image"""
        palette = [(0, 0, 0), (255, 255, 255), (255, 0, 0), (0, 255, 0)]
        result = jarvis_judice_ninke_dither(
            self.color_image, dither_strength=1.0, is_color=True, palette=palette,
        )

        self.assertEqual(result.shape, self.color_image.shape)
        self.assertEqual(result.dtype, np.uint8)
        unique_colors = np.unique(result.reshape(-1, 3), axis=0)
        for color in unique_colors:
            self.assertTrue(any(np.array_equal(color, p) for p in palette))

    def test_sierra_dither_grayscale(self):
        """Test Sierra-3 dithering on grayscale image"""
        result = sierra_dither(self.grayscale_image, dither_strength=1.0)

        self.assertEqual(result.shape, self.grayscale_image.shape)
        self.assertEqual(result.dtype, np.uint8)
        self.assertTrue(np.all((result == 0) | (result == 255)))

    def test_sierra_dither_color(self):
        """Test Sierra-3 dithering on color image"""
        palette = [(0, 0, 0), (255, 255, 255), (255, 0, 0), (0, 255, 0)]
        result = sierra_dither(self.color_image, dither_strength=1.0,
                               is_color=True, palette=palette)

        self.assertEqual(result.shape, self.color_image.shape)
        self.assertEqual(result.dtype, np.uint8)
        unique_colors = np.unique(result.reshape(-1, 3), axis=0)
        for color in unique_colors:
            self.assertTrue(any(np.array_equal(color, p) for p in palette))

    def test_ordered_dither(self):
        """Test ordered dithering with different matrix sizes"""
        for matrix_size in [2, 4, 8]:
            result = ordered_dither(self.grayscale_image, matrix_size=matrix_size)
            
            self.assertEqual(result.shape, self.grayscale_image.shape)
            self.assertEqual(result.dtype, np.uint8)
            self.assertTrue(np.all((result == 0) | (result == 255)))

    def test_ordered_dither_color_two_color_palette(self):
        """Ordered dithering with a 2-color palette should map pixels to black or white"""
        palette = [(0, 0, 0), (255, 255, 255)]
        result = ordered_dither(
            self.color_image, matrix_size=4, is_color=True, palette=palette,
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
        """Test random dithering"""
        result = random_dither(self.grayscale_image, threshold_variance=50)
        
        self.assertEqual(result.shape, self.grayscale_image.shape)
        self.assertEqual(result.dtype, np.uint8)
        self.assertTrue(np.all((result == 0) | (result == 255)))
        
    def test_random_dither_color(self):
        """Test random dithering on color image"""
        palette = [(0, 0, 0), (255, 255, 255), (255, 0, 0), (0, 255, 0)]
        result = random_dither(
            self.color_image, threshold_variance=50, is_color=True, palette=palette,
        )

        self.assertEqual(result.shape, self.color_image.shape)
        self.assertEqual(result.dtype, np.uint8)
        unique_colors = np.unique(result.reshape(-1, 3), axis=0)
        for color in unique_colors:
            self.assertTrue(any(np.array_equal(color, p) for p in palette))

    def test_apply_dithering_method_selection(self):
        """Test apply_dithering function with different methods"""
        methods = ['floyd_steinberg', 'atkinson', 'jarvis_judice_ninke', 'sierra', 'ordered', 'random']
        
        for method in methods:
            result = apply_dithering(self.grayscale_image, method)
            
            self.assertEqual(result.shape, self.grayscale_image.shape)
            self.assertEqual(result.dtype, np.uint8)
            
    def test_invalid_method(self):
        """Test apply_dithering with invalid method"""
        with self.assertRaises(ValueError):
            apply_dithering(self.grayscale_image, 'invalid_method')
            
    def test_dither_strength_boundaries(self):
        """Test dithering with boundary strength values"""
        result_zero = floyd_steinberg_dither(self.grayscale_image, dither_strength=0.0)
        result_full = floyd_steinberg_dither(self.grayscale_image, dither_strength=1.0)
        
        self.assertEqual(result_zero.shape, self.grayscale_image.shape)
        self.assertEqual(result_full.shape, self.grayscale_image.shape)
        
    def test_color_palette_consistency(self):
        """Test that color dithering uses only palette colors"""
        palette = [(0, 0, 0), (255, 255, 255)]
        result = floyd_steinberg_dither(self.color_image, is_color=True, palette=palette)
        
        unique_colors = np.unique(result.reshape(-1, 3), axis=0)
        
        for color in unique_colors:
            self.assertTrue(any(np.array_equal(color, p) for p in palette))


class TestVersion(unittest.TestCase):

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
    
    def test_small_image(self):
        """Test dithering on very small image"""
        small_image = np.array([[100, 150], [200, 50]], dtype=np.uint8)
        result = floyd_steinberg_dither(small_image)
        
        self.assertEqual(result.shape, small_image.shape)
        self.assertTrue(np.all((result == 0) | (result == 255)))
        
    def test_single_pixel(self):
        """Test dithering on single pixel"""
        single_pixel = np.array([[128]], dtype=np.uint8)
        result = floyd_steinberg_dither(single_pixel)
        
        self.assertEqual(result.shape, single_pixel.shape)
        self.assertTrue(result[0, 0] in [0, 255])
        
    def test_uniform_image(self):
        """Test dithering on uniform gray image"""
        uniform_image = np.full((50, 50), 128, dtype=np.uint8)
        result = floyd_steinberg_dither(uniform_image)
        
        self.assertEqual(result.shape, uniform_image.shape)
        self.assertTrue(np.all((result == 0) | (result == 255)))

class TestParameterValidation(unittest.TestCase):
    
    def setUp(self):
        self.test_image = np.random.randint(0, 256, (50, 50), dtype=np.uint8)
        
    def test_matrix_size_validation(self):
        """Test ordered dithering with valid matrix sizes"""
        valid_sizes = [2, 4, 8]
        
        for size in valid_sizes:
            result = ordered_dither(self.test_image, matrix_size=size)
            self.assertEqual(result.shape, self.test_image.shape)
            
    def test_threshold_variance_range(self):
        """Test random dithering with different variance values"""
        variance_values = [0, 25, 50, 100]
        
        for variance in variance_values:
            result = random_dither(self.test_image, threshold_variance=variance)
            self.assertEqual(result.shape, self.test_image.shape)

class TestGifExport(unittest.TestCase):

    def setUp(self):
        self.grayscale_image = np.random.randint(0, 256, (20, 20), dtype=np.uint8)
        self.color_image = np.random.randint(0, 256, (20, 20, 3), dtype=np.uint8)

    def test_frame_to_gif_image_grayscale(self):
        """Grayscale dithered frames should convert to a 2-color palette image"""
        dithered = floyd_steinberg_dither(self.grayscale_image)
        gif_image = frame_to_gif_image(dithered, is_color=False)

        self.assertIsInstance(gif_image, Image.Image)
        self.assertEqual(gif_image.mode, 'P')
        self.assertEqual(gif_image.size, (20, 20))

    def test_frame_to_gif_image_color_exact_palette(self):
        """Color dithered frames should map exactly onto the dithering palette"""
        # Palette is in OpenCV's BGR channel order, matching frame_to_gif_image's input.
        # The intended *visible* RGB colors are written out literally below (not derived
        # by reproducing the function's own BGR-to-RGB conversion) so this test fails if
        # that conversion is missing or wrong: black, white, blue, green.
        bgr_palette = [(0, 0, 0), (255, 255, 255), (255, 0, 0), (0, 255, 0)]
        expected_rgb_colors = {(0, 0, 0), (255, 255, 255), (0, 0, 255), (0, 255, 0)}

        # Build the frame directly from the palette (rather than running actual
        # dithering on random data) so every palette entry is guaranteed to appear;
        # dithering's nearest-color selection isn't guaranteed to hit every entry.
        rows = [bgr_palette[x % len(bgr_palette)] for x in range(20)]
        dithered = np.array([rows for _ in range(20)], dtype=np.uint8)

        gif_image = frame_to_gif_image(dithered, is_color=True, palette=bgr_palette)

        self.assertIsInstance(gif_image, Image.Image)
        self.assertEqual(gif_image.mode, 'P')

        rgb_image = gif_image.convert('RGB')
        result_colors = {tuple(int(v) for v in color)
                          for color in np.array(rgb_image).reshape(-1, 3)}

        self.assertEqual(result_colors, expected_rgb_colors)

    def test_frame_to_gif_image_default_palette(self):
        """When no palette is supplied, the default color palette should be used"""
        dithered = floyd_steinberg_dither(self.color_image, is_color=True)
        gif_image = frame_to_gif_image(dithered, is_color=True, palette=None)

        self.assertIsInstance(gif_image, Image.Image)
        self.assertLessEqual(len(gif_image.getcolors(maxcolors=256)), len(DEFAULT_COLOR_PALETTE))

def write_test_video(path, frame_count=3, width=16, height=16, fps=10.0):
    """Write a small synthetic AVI video for pipeline and CLI tests."""
    fourcc = cv2.VideoWriter_fourcc(*'MJPG')
    writer = cv2.VideoWriter(path, fourcc, fps, (width, height))
    if not writer.isOpened():
        writer.release()
        raise RuntimeError(f"OpenCV could not create a test video at {path}")

    try:
        for index in range(frame_count):
            shade = 32 + (index * 192 // max(frame_count - 1, 1))
            frame = np.full((height, width, 3), shade, dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()


class TestVideoPipeline(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.video_path = os.path.join(self.temp_dir.name, 'input.avi')
        write_test_video(self.video_path)

    def test_process_video_exports_png_frames(self):
        """process_video should write one PNG per frame and return the count."""
        output_dir = os.path.join(self.temp_dir.name, 'frames')
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            frame_count = process_video(
                self.video_path, output_dir, method='ordered',
                target_width=8, target_height=8, max_frames=2,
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
                self.video_path, output_dir, method='ordered',
                target_width=8, target_height=8, max_frames=2,
            )

        self.assertEqual(frame_count, 2)
        self.assertFalse(os.path.exists(stale_path))
        self.assertTrue(os.path.isdir(backup_dir))
        self.assertTrue(os.path.exists(keep_path))
        self.assertEqual(
            sorted(
                name for name in os.listdir(output_dir)
                if name.endswith('.png') and os.path.isfile(os.path.join(output_dir, name))
            ),
            ['frame_0000.png', 'frame_0001.png'],
        )

    def test_process_video_exports_gif(self):
        """GIF export should write an animated file with the processed frames."""
        gif_path = os.path.join(self.temp_dir.name, 'output.gif')
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            frame_count = process_video(
                self.video_path, gif_path, method='ordered',
                target_width=8, target_height=8, max_frames=2,
                export_gif=True, fps=10,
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
                self.video_path, output_dir, method='ordered',
                target_width=8, target_height=8, max_frames=2,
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

        with patch('video_dithering.cv2.VideoCapture', return_value=fake_capture), \
                redirect_stdout(io.StringIO()), redirect_stderr(stderr):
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

        with patch('video_dithering.cv2.imwrite', side_effect=[True, False]), \
                redirect_stdout(io.StringIO()), redirect_stderr(stderr):
            frame_count = process_video(
                self.video_path, output_dir, method='ordered',
                target_width=8, target_height=8, max_frames=2,
            )

        self.assertEqual(frame_count, 0)
        self.assertIn('Failed to write frame', stderr.getvalue())
        self.assertTrue(os.path.exists(stale_path))

    def test_process_video_gif_uses_source_fps_when_fps_not_positive(self):
        """GIF export should fall back to the source frame rate when fps is zero."""
        gif_path = os.path.join(self.temp_dir.name, 'source_fps.gif')
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            frame_count = process_video(
                self.video_path, gif_path, method='ordered',
                target_width=8, target_height=8, max_frames=2,
                export_gif=True, fps=0,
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
            (True, black_frame), (True, white_frame), (False, None),
        ]

        with patch('video_dithering.cv2.VideoCapture', return_value=fake_capture), \
                redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            frame_count = process_video(
                self.video_path, gif_path, method='ordered',
                target_width=8, target_height=8, max_frames=2,
                export_gif=True, fps=0,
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


class TestCommandLineInterface(unittest.TestCase):

    def setUp(self):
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
        with patch.object(sys, 'argv', ['video_dithering.py', *args]), \
                redirect_stdout(stdout), redirect_stderr(stderr):
            try:
                main()
            except SystemExit as exc:
                exit_code = exc.code if isinstance(exc.code, int) else 1
        return exit_code, stdout.getvalue(), stderr.getvalue()

    def test_sierra_method_cli(self):
        """The CLI should accept sierra and write dithered PNG frames."""
        output_dir = os.path.join(self.temp_dir.name, 'sierra_frames')

        exit_code, stdout, stderr = self.run_cli(
            self.video_path, '-m', 'sierra', '-o', output_dir,
            '-w', '8', '--height', '8', '-f', '2',
        )

        self.assertEqual(exit_code, 0, stderr)
        self.assertTrue(os.path.isfile(os.path.join(output_dir, 'frame_0000.png')))
        self.assertTrue(os.path.isfile(os.path.join(output_dir, 'frame_0001.png')))
        self.assertIn('Done!', stdout)

    def test_random_method_cli(self):
        """The CLI should accept random and forward the threshold variance."""
        output_dir = os.path.join(self.temp_dir.name, 'random_frames')

        exit_code, stdout, stderr = self.run_cli(
            self.video_path, '-m', 'random', '--threshold-variance', '25',
            '-o', output_dir, '-w', '8', '--height', '8', '-f', '2',
        )

        self.assertEqual(exit_code, 0, stderr)
        self.assertTrue(os.path.isfile(os.path.join(output_dir, 'frame_0000.png')))
        self.assertIn('Done!', stdout)

    def test_script_entry_point_runs_main(self):
        """Running the module as a script should invoke main."""
        output_dir = os.path.join(self.temp_dir.name, 'script_frames')
        script_path = os.path.abspath(
            os.path.join(os.path.dirname(__file__), '..', 'video_dithering.py')
        )
        stdout = io.StringIO()
        stderr = io.StringIO()

        with patch.object(sys, 'argv', [
            'video_dithering.py', self.video_path, '-o', output_dir,
            '-w', '8', '--height', '8', '-f', '1',
        ]), redirect_stdout(stdout), redirect_stderr(stderr):
            runpy.run_path(script_path, run_name='__main__')

        self.assertTrue(os.path.isfile(os.path.join(output_dir, 'frame_0000.png')))
        self.assertIn('Done!', stdout.getvalue())

    def test_missing_input_exits_with_status_one(self):
        """A missing input file should exit 1 before creating any output."""
        missing_path = os.path.join(self.temp_dir.name, 'missing.avi')
        output_dir = os.path.join(self.temp_dir.name, 'frames')

        exit_code, stdout, stderr = self.run_cli(
            missing_path, '-o', output_dir,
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
            empty_path, '-o', output_dir, '-w', '8', '--height', '8',
        )

        self.assertEqual(exit_code, 1)
        self.assertIn('No frames were processed', stderr)
        self.assertNotIn('Done!', stdout)

    def test_png_write_failure_exits_with_status_one(self):
        """A failed PNG write should exit 1 without reporting Done."""
        output_dir = os.path.join(self.temp_dir.name, 'write_failure_frames')

        with patch('video_dithering.cv2.imwrite', return_value=False):
            exit_code, stdout, stderr = self.run_cli(
                self.video_path, '-o', output_dir, '-w', '8', '--height', '8',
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
        ]
        for extra_args, expected_message in cases:
            with self.subTest(extra_args=extra_args):
                exit_code, stdout, stderr = self.run_cli(
                    self.video_path, *extra_args,
                )
                self.assertEqual(exit_code, 1)
                self.assertIn(expected_message, stderr)
                self.assertNotIn('Done!', stdout)

    def test_gif_output_naming(self):
        """--gif output naming should follow the default, extension, and case rules."""
        os.chdir(self.temp_dir.name)
        cases = [
            ([], 'output.gif'),
            (['-o', 'my_animation'], 'my_animation.gif'),
            (['-o', 'custom.gif'], 'custom.gif'),
            (['-o', 'UPPER.GIF'], 'UPPER.GIF'),
        ]
        for extra_args, expected_name in cases:
            with self.subTest(extra_args=extra_args):
                expected_path = os.path.join(self.temp_dir.name, expected_name)
                if os.path.exists(expected_path):
                    os.remove(expected_path)
                exit_code, stdout, stderr = self.run_cli(
                    self.video_path, '--gif', '-m', 'ordered',
                    '-w', '8', '--height', '8', '-f', '2', *extra_args,
                )
                self.assertEqual(exit_code, 0, stderr)
                self.assertTrue(os.path.isfile(expected_path))
                self.assertIn('Done!', stdout)


if __name__ == '__main__':
    unittest.main()
