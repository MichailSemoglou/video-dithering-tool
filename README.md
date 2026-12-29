# Video Dithering Tool

[![CI](https://github.com/MichailSemoglou/video-dithering-tool/actions/workflows/ci.yml/badge.svg)](https://github.com/MichailSemoglou/video-dithering-tool/actions/workflows/ci.yml)
[![PyPI version](https://img.shields.io/pypi/v/video-dithering-tool.svg)](https://pypi.org/project/video-dithering-tool/)
[![Python versions](https://img.shields.io/pypi/pyversions/video-dithering-tool.svg)](https://pypi.org/project/video-dithering-tool/)
[![PyPI Downloads](https://static.pepy.tech/personalized-badge/video-dithering-tool?period=total&units=INTERNATIONAL_SYSTEM&left_color=BLACK&right_color=GREEN&left_text=downloads)](https://pepy.tech/projects/video-dithering-tool)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A Python tool that applies dithering effects to video files, frame by frame. It implements seven algorithms: Floyd-Steinberg [1], Atkinson, Jarvis-Judice-Ninke [2], Sierra (Sierra-3), Sierra Lite, ordered (Bayer) dithering [3], and random threshold dithering. It writes the dithered frames as PNG images, a palette-exact animated GIF, or an H.264 MP4 video with audio copied through when present.

## Showcase

One still frame from [COCO val2017](https://cocodataset.org/) (image 000000292908, [“Big Exit”](https://www.flickr.com/photos/kjholiday/5530326316/) by Kevin Jones, [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/)) is resized to 216 × 384 and rendered with each of the seven algorithms, in grayscale and with the default 8-color palette. Random dithering uses seed 42, so every tile is reproducible.

![Grayscale comparison of COCO val2017 image 000000292908 with Floyd-Steinberg, Atkinson, Jarvis-Judice-Ninke, Sierra, Sierra Lite, ordered Bayer, and random dithering at seed 42](https://raw.githubusercontent.com/MichailSemoglou/video-dithering-tool/main/docs/images/method-comparison-grayscale.png)

![Color comparison of COCO val2017 image 000000292908 with Floyd-Steinberg, Atkinson, Jarvis-Judice-Ninke, Sierra, Sierra Lite, ordered Bayer, and random dithering at seed 42](https://raw.githubusercontent.com/MichailSemoglou/video-dithering-tool/main/docs/images/method-comparison-color.png)

The source image is saved at [`docs/source/coco_val2017_000000292908.jpg`](docs/source/coco_val2017_000000292908.jpg) and can be downloaded from the [COCO val2017 image URL](http://images.cocodataset.org/val2017/000000292908.jpg). Recreate both figures with:

```bash
python scripts/generate_showcase.py
```

Pass `--seed` to use a different random seed, or `--source` to render another still image.

## What is Dithering?

Dithering is a technique that creates the illusion of color depth in images with a limited color palette. It is commonly used to create:

- **Retro/vintage aesthetics** (like old computer graphics)
- **Artistic effects** with reduced color palettes
- **Print-style graphics** with dot patterns
- **Low-fi video effects** for social media

## Features

### Seven Dithering Algorithms

- **Floyd-Steinberg** – Error diffusion with smooth gradients
- **Atkinson** – Softer transitions, developed for early Macintosh computers
- **Jarvis-Judice-Ninke** – Distributed error diffusion for smoother results
- **Sierra** – Error diffusion with smooth gradients and retained detail
- **Sierra Lite** – Faster error diffusion with a compact two-row kernel
- **Ordered (Bayer)** – Regular dot patterns in 2x2, 4x4, or 8x8 grids
- **Random** – Pseudo-random threshold noise for a film-grain look

### Processing Options

- **Color and grayscale** processing
- **Custom output dimensions** for different social media formats
- **Frame range selection** with `--start` and `--duration` (seconds or `MM:SS`)
- **Frame limiting** for quick previews, with a notice reporting how many frames remain unprocessed
- **Nearest-neighbor upscale** with `--scale N` for chunky, pixelated dithering patterns
- **Adjustable effect intensity**
- **Direct H.264 MP4 export**, writing to a `.mp4` output path and copying source audio when present (requires FFmpeg)
- **Direct animated GIF export**, with frames mapped exactly onto the dithering palette (no extra lossy re-quantization) and encoded one frame at a time so memory use does not grow with the number of frames
- **Source frame rate by default**, with `--fps` as an explicit override
- **Reproducible random dithering** with `--seed` or the `seed` argument to `random_dither`

## Installation

### Step 1: Install Python

Download Python 3.10 or higher from [python.org](https://www.python.org/downloads/)

### Step 2: Install FFmpeg

FFmpeg is required for direct MP4 export and for the manual frame-to-video commands below. PNG frame and GIF exports do not call FFmpeg.

**Windows:** Download from [ffmpeg.org](https://ffmpeg.org/download.html)  
**Mac:** Install via Homebrew: `brew install ffmpeg`  
**Linux:** `sudo apt install ffmpeg`

Direct MP4 export is tested with FFmpeg 7.1.1 and with the Ubuntu `ffmpeg` package in CI. The Ubuntu test matrix covers Python 3.10–3.14. CI also runs Python 3.12 smoke jobs on macOS and Windows with FFmpeg installed through Homebrew and Chocolatey. Other OS and Python combinations are untested; `ffmpeg -version` shows which build you have installed.

### Step 3: Install the Tool

Clone the repository and install the package, which also registers the `video-dithering` console script:

```bash
git clone https://github.com/MichailSemoglou/video-dithering-tool.git
cd video-dithering-tool

# Install the package and the video-dithering console script
pip install .
```

For development, install the package in editable mode with the test, lint, type-check, and build tools:

```bash
pip install -e ".[dev]"
```

After installation, `video-dithering --help` lists every option. The examples below use `python video_dithering.py`, which is equivalent inside the source checkout; with an installed package you can replace it with `video-dithering`.

## Quick Start Guide

### Basic Usage (Copy and paste these commands)

```bash
# Apply Floyd-Steinberg dithering and export PNG frames
python video_dithering.py your_video.mp4

# Export a dithered MP4 directly, copying audio when present
python video_dithering.py your_video.mp4 -o dithered.mp4 --scale 2

# Export five seconds starting at 00:10 as a pixelated MP4
python video_dithering.py your_video.mp4 -o clip.mp4 --start 0:10 --duration 5 --scale 3

# For stronger dithering effect, use color mode
python video_dithering.py your_video.mp4 --color

# Try different algorithms
python video_dithering.py your_video.mp4 -m atkinson --color
python video_dithering.py your_video.mp4 -m sierra --color
python video_dithering.py your_video.mp4 -m sierra_lite --color
python video_dithering.py your_video.mp4 -m ordered
python video_dithering.py your_video.mp4 -m random

# Make random dithering reproducible with a fixed seed
python video_dithering.py your_video.mp4 -m random --seed 42
```

### Understanding the Output

By default, the tool creates a folder called `frames/` containing PNG images of each processed frame. Pass a `.mp4` path to `-o/--output` without `--gif` to encode an H.264 MP4 directly with FFmpeg, or add `--gif` to export an animated GIF. PNG and GIF exports do not require FFmpeg.

## Creating a Prominent Dithering Effect

To make the dithering pattern more visible and dramatic, process at a low resolution and enlarge each dithered frame with nearest-neighbor scaling. The `--scale` option applies nearest-neighbor upscaling after dithering, so the workflow takes one command:

```bash
python video_dithering.py input.mp4 -w 135 --height 240 -d 1.0 --scale 4 -o dithered.mp4
```

The same option works for PNG and GIF exports:

```bash
python video_dithering.py input.mp4 -w 135 --height 240 -d 1.0 --scale 4 --gif -o dithered.gif
```

**Why this works:**

- `--scale` enlarges each frame with nearest-neighbor interpolation, keeping pixels sharp with no smoothing
- Low resolution makes the dithering pattern more visible
- Scaling up preserves the chunky, retro aesthetic
- `--scale` accepts any integer factor of 1 or greater

If you prefer to assemble PNG frames yourself, the equivalent two-step workflow is:

```bash
# Extract low-res dithered frames
python video_dithering.py input.mp4 -w 135 --height 240 -d 1.0

# Reassemble and scale up with FFmpeg (use the frame rate printed by the tool)
ffmpeg -r 30 -i frames/frame_%04d.png -vf scale=540:960:flags=neighbor -c:v libx264 -pix_fmt yuv420p output_dithered.mp4
```

## Social Media Formats

### Instagram/TikTok Stories (9:16)

```bash
# Standard resolution
python video_dithering.py input.mp4 -w 540 --height 960 -m floyd_steinberg --color

# High resolution for better quality
python video_dithering.py input.mp4 -w 1080 --height 1920 -m atkinson --color
```

### Instagram Posts (1:1)

```bash
python video_dithering.py input.mp4 -w 1080 --height 1080 -m ordered --matrix-size 4
```

### YouTube/Landscape (16:9)

```bash
python video_dithering.py input.mp4 -w 1920 --height 1080 -m jarvis_judice_ninke --color
```

### Twitter/X (16:9)

```bash
python video_dithering.py input.mp4 -w 1280 --height 720 -m random --threshold-variance 60
```

## Command Reference

### Required

- `input_video` – Path to your video file (MP4, AVI, MOV, etc.)

### Common Options

| Option         | What it does                                                        | Example           |
| -------------- | ------------------------------------------------------------------- | ----------------- |
| `-m, --method` | Choose dithering style                                              | `-m atkinson`     |
| `-c, --color`  | Keep colors (vs black & white)                                      | `--color`         |
| `-w, --width`  | Video width in pixels                                               | `-w 1080`         |
| `--height`     | Video height in pixels                                              | `--height 1920`   |
| `-f, --frames` | Limit frames (for testing)                                          | `-f 120`          |
| `--start`      | Start time in seconds or `MM:SS`                                    | `--start 0:10`    |
| `--duration`   | Section length in seconds or `MM:SS`                                | `--duration 5`    |
| `-o, --output` | Output folder for PNG frames, or `.mp4` file path for direct export | `-o dithered.mp4` |
| `--gif`        | Export an animated GIF instead of PNG frames or MP4                 | `--gif`           |

### Additional Options

| Option                  | What it does                                                               | Default                 | Example                   |
| ----------------------- | -------------------------------------------------------------------------- | ----------------------- | ------------------------- |
| `-d, --dither-strength` | Effect intensity (0.0–1.0)                                                 | 1.0                     | `-d 0.5`                  |
| `--matrix-size`         | Dot pattern size (2, 4, 8)                                                 | 4                       | `--matrix-size 8`         |
| `--threshold-variance`  | Random noise amount                                                        | 50                      | `--threshold-variance 75` |
| `--seed`                | Random seed for reproducible random dithering (non-negative integer)       | Unseeded                | `--seed 42`               |
| `--fps`                 | Frame rate override for GIF timing, MP4 output, and printed FFmpeg command | Source video frame rate | `--fps 24`                |
| `--gif-loop`            | GIF loop count, 0 = infinite                                               | 0                       | `--gif-loop 1`            |
| `--scale`               | Nearest-neighbor upscale factor applied after dithering                    | 1                       | `--scale 3`               |

## Dithering Methods Explained

### Floyd-Steinberg (`floyd_steinberg`)

Implements the error-diffusion algorithm of Floyd and Steinberg [1].

**Best for:** General use, smooth gradients  
**Look:** Classic dithering with flowing patterns

```bash
python video_dithering.py input.mp4 -m floyd_steinberg --color
```

### Atkinson (`atkinson`)

Implements Bill Atkinson’s dithering algorithm, developed for early Macintosh graphics. The kernel weights follow the description in [4].

**Best for:** Retro computer aesthetic, softer look  
**Look:** Less aggressive than Floyd-Steinberg, reminiscent of early Mac graphics

```bash
python video_dithering.py input.mp4 -m atkinson --color
```

### Jarvis-Judice-Ninke (`jarvis_judice_ninke`)

Implements the error-diffusion algorithm of Jarvis, Judice, and Ninke [2].

**Best for:** Smoother results, less visible patterns  
**Look:** Most subtle dithering, good for maintaining detail

```bash
python video_dithering.py input.mp4 -m jarvis_judice_ninke --color
```

### Sierra (`sierra`)

Implements the Sierra-3 error-diffusion algorithm commonly attributed to Frankie Sierra, with kernel weights from [4]. Its 5x3 kernel diffuses quantization error with weights totaling 32.

**Best for:** Balanced smooth gradients that keep detail  
**Look:** Finer texture than Jarvis-Judice-Ninke and softer transitions than Floyd-Steinberg

```bash
python video_dithering.py input.mp4 -m sierra --color
```

### Sierra Lite (`sierra_lite`)

Implements Sierra Lite, the compact error-diffusion variant commonly attributed to Frankie Sierra, with kernel weights from [4]. Its two-row kernel sends 2/4 of the quantization error right, 1/4 down-left, and 1/4 down.

**Best for:** Lighter error diffusion when speed matters  
**Look:** Slightly grainier and crisper than Sierra, with tight local patterns

```bash
python video_dithering.py input.mp4 -m sierra_lite --color
```

### Ordered/Bayer (`ordered`)

Implements the ordered dither matrix of Bayer [3], extended in this tool to palettes with more than two colors by applying a Bayer-derived offset before nearest-color matching.

**Best for:** Regular patterns, newspaper/comic book effects  
**Look:** Visible dot grids, very graphic and geometric

```bash
python video_dithering.py input.mp4 -m ordered --matrix-size 4
python video_dithering.py input.mp4 -m ordered --matrix-size 8  # Bigger dots
```

### Random (`random`)

Applies pseudo-random threshold noise per pixel.

**Best for:** Film grain, organic textures  
**Look:** Noisy, film-like quality

```bash
python video_dithering.py input.mp4 -m random --threshold-variance 60

# Repeatable output: the same input and seed produce identical frames
python video_dithering.py input.mp4 -m random --threshold-variance 60 --seed 42
```

Pass `--seed` to make the output reproducible across runs. Omitting `--seed` draws fresh randomness on every run. The `random_dither` function exposes the same control through its `seed` argument.

## Direct GIF Export

Instead of exporting PNG frames and stitching them together yourself, you can export an animated GIF directly:

```bash
# Export straight to an animated GIF
python video_dithering.py input.mp4 --gif -m ordered --matrix-size 4

# Choose your own output filename and loop once instead of looping forever
python video_dithering.py input.mp4 --gif -o my_animation --gif-loop 1 --color
```

The GIF’s palette is built from the exact colors used during dithering (the default 8-color palette, or black/white in grayscale mode), so each pixel is mapped onto its palette color directly rather than being re-quantized by a generic GIF encoder. This avoids the double-dithering and color-shift artifacts that FFmpeg’s `palettegen`/`paletteuse` filters otherwise produce.

Frames are encoded and written one at a time, so memory use does not grow with the number of frames. Frame timing follows the source video’s frame rate unless you pass `--fps`.

If `-o/--output` is left at its default, the GIF is written to `output.gif`; otherwise `.gif` is appended automatically when the filename does not include it.

## Direct MP4 Export

Pass a `.mp4` path to `-o/--output` without `--gif` to encode an H.264 MP4 directly:

```bash
# Export a dithered MP4 with audio copied through when present
python video_dithering.py input.mp4 -o dithered.mp4 -m ordered --scale 2

# Export a five-second color section starting at 00:10
python video_dithering.py input.mp4 -o clip.mp4 --start 0:10 --duration 5 --color
```

Frames are streamed to FFmpeg as raw video, so memory use does not grow with the number of frames. The output uses the source frame rate by default; pass `--fps` to override it. Overriding the frame rate changes the video playback speed while copied audio keeps its original timing, so audio can drift out of sync and end early.

When the source contains an audio track, it is copied into the MP4 unchanged and trimmed to the duration of the exported video. The audio codec must be one that the MP4 container supports, such as AAC. If FFmpeg cannot copy the audio, the export fails with a mux error after the video has been encoded; convert incompatible audio to AAC before export. Because H.264 uses `yuv420p`, the output width and height after `--scale` must both be even; PNG and GIF exports accept odd dimensions.

FFmpeg must be installed and on `PATH` for MP4 export; the export is tested with FFmpeg 7.1.1. If it cannot be started, the tool reports an error naming `ffmpeg`. PNG frame and GIF exports remain independent of FFmpeg.

## Python API

The installed package exposes the dithering functions and helpers for use from Python. Inputs are `uint8` NumPy arrays. Color images use BGR channel order, matching OpenCV, and default to `DEFAULT_COLOR_PALETTE`.

```python
>>> import numpy as np
>>> from video_dithering import DEFAULT_COLOR_PALETTE, apply_dithering, parse_time, random_dither
>>> image = np.full((2, 2), 128, dtype=np.uint8)
>>> result = apply_dithering(image, 'ordered')
>>> result.shape
(2, 2)
>>> sorted(int(value) for value in np.unique(result))
[0, 255]
>>> first = random_dither(image, threshold_variance=50, seed=7)
>>> second = random_dither(image, threshold_variance=50, seed=7)
>>> bool(np.array_equal(first, second))
True
>>> parse_time('01:30')
90.0

```

## Creating Your Final Video

If you want more control over the encode than direct MP4 export gives, or prefer to assemble the MP4 yourself, you will have a folder full of PNG frames. Use these FFmpeg commands to create your final video:

### Standard Quality

```bash
ffmpeg -r 30 -i frames/frame_%04d.png -c:v libx264 -pix_fmt yuv420p output.mp4
```

### High Quality (Recommended)

```bash
ffmpeg -r 30 -i frames/frame_%04d.png -c:v libx264 -crf 18 -pix_fmt yuv420p output_hq.mp4
```

### For Social Media (Smaller file size)

```bash
ffmpeg -r 30 -i frames/frame_%04d.png -c:v libx264 -crf 28 -preset fast output_social.mp4
```

### Create an Animated GIF

The `--gif` flag produces palette-exact output without `palettegen` re-quantization. To build a GIF from PNG frames with FFmpeg instead:

```bash
# Generate color palette
ffmpeg -r 15 -i frames/frame_%04d.png -vf "palettegen" palette.png

# Create GIF with palette
ffmpeg -r 15 -i frames/frame_%04d.png -i palette.png -lavfi "paletteuse" output.gif
```

## Workflow Tips for Designers

### 1. Start Small and Fast

Always test with a short clip first:

```bash
python video_dithering.py input.mp4 -f 60 -m floyd_steinberg
```

This processes only 60 frames so you can see the effect quickly. When `--frames` stops before the end of the input, the tool prints a notice with the number of frames left unprocessed.

### 2. Resolution Strategy

- **Low-res + upscale** = More visible, chunky dithering; use `--scale` to enlarge in the same run
- **High-res direct** = Subtle, professional dithering
- **Medium-res** = Balanced approach

### 3. Color vs Grayscale

- **Grayscale** (default): Faster processing, classic look
- **Color** (`--color` flag): More vibrant, modern retro feel

### 4. Performance Tips

- **Ordered dithering** is fastest
- **Random dithering** is fast
- **Error diffusion** methods (Floyd-Steinberg, Atkinson, JJN, Sierra, Sierra Lite) are slower but higher quality; Sierra Lite has the smallest kernel of the group
- **Grayscale processing** is ~3x faster than color

## Troubleshooting

### "Cannot open video file"

- Check your file path is correct
- Input decoding is handled by OpenCV, so which containers and codecs open depends on the OpenCV build installed with the package. MP4, AVI, MOV, MKV, WMV, and FLV are common examples rather than a fixed list
- Run `python -c "import cv2; print(cv2.getBuildInformation())"` and check the Video I/O section to see which video backends your OpenCV build includes
- Try a different video file, or re-encode the clip to H.264 MP4, to see whether the file itself is the problem

### "FFmpeg not found"

- Make sure FFmpeg is installed and on your system PATH; direct MP4 export starts `ffmpeg` from `PATH`
- Run `ffmpeg -version` to confirm which build is on your PATH; direct MP4 export is tested with FFmpeg 7.1.1
- PNG frame and GIF exports do not require FFmpeg
- For manual commands, you can also use the full path, such as `/usr/local/bin/ffmpeg`

### "Out of memory" errors

- Reduce resolution: `-w 270 --height 480`
- Process fewer frames: `-f 300`
- Close other applications
- GIF and MP4 exports stream one frame at a time, so memory use stays bounded by the frame size rather than the frame count

### Processing is too slow

- Use ordered dithering: `-m ordered`
- Lower resolution for testing
- Skip color processing (remove `--color`)

### Effect is too subtle

- Use low resolution and scale up with `--scale` (see “Creating a Prominent Dithering Effect”)
- Try ordered dithering with larger matrices: `--matrix-size 8`
- Increase random variance: `--threshold-variance 100`

## Project Examples

### Retro Gaming Aesthetic

```bash
python video_dithering.py gameplay.mp4 -m ordered --matrix-size 4 -w 320 --height 240 --scale 4 -o retro.mp4
```

### Vintage Computer Look

```bash
python video_dithering.py input.mp4 -m atkinson --color -w 512 --height 384 --scale 2 -o vintage.mp4
```

### Artistic Black & White

```bash
python video_dithering.py input.mp4 -m jarvis_judice_ninke -d 0.8 -w 540 --height 960
```

### Film Grain Effect

```bash
python video_dithering.py input.mp4 -m random --threshold-variance 30 --color
```

## Supported Formats

**Input:** Frames are decoded by OpenCV, so the containers and codecs you can open follow the OpenCV build installed with the package. MP4, AVI, MOV, MKV, WMV, and FLV are common examples; run `python -c "import cv2; print(cv2.getBuildInformation())"` to see which video backends your build includes.  
**Output:** PNG frames, animated GIF, or H.264 MP4 (audio copied through when present). PNG and GIF exports do not invoke FFmpeg; MP4 export requires FFmpeg on `PATH` (tested with FFmpeg 7.1.1).

## Contributing

The maintainer develops and maintains this project and welcomes bug reports and feature suggestions through the [issue templates](https://github.com/MichailSemoglou/video-dithering-tool/issues/new/choose). See [CONTRIBUTING.md](CONTRIBUTING.md) for the issue guidelines, development setup, and project standards, and follow the [Code of Conduct](CODE_OF_CONDUCT.md). Report security vulnerabilities privately as described in [SECURITY.md](SECURITY.md).

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

## Credits

- **Floyd-Steinberg algorithm** – Floyd and Steinberg [1]
- **Atkinson dithering** – Bill Atkinson, Apple Computer; kernel weights from [4]
- **Jarvis-Judice-Ninke** – Jarvis, Judice, and Ninke [2]
- **Sierra (Sierra-3) and Sierra Lite dithering** – Frankie Sierra; kernel weights from [4]
- **Ordered (Bayer) dithering** – Bayer [3]; arbitrary-palette extension in this tool
- **Showcase source image** – “Big Exit” by Kevin Jones, [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/), from COCO val2017 image 000000292908; resized and dithered for the method comparison figures
- Built with **OpenCV**, **NumPy**, **Pillow**, **tqdm**, and **FFmpeg**

See [REFERENCES.md](REFERENCES.md) for the numbered IEEE reference list, attribution notes, software documentation, and format specifications behind the tool.

---

For further help, [open an issue](https://github.com/MichailSemoglou/video-dithering-tool/issues) or see the troubleshooting section above.
