# References

This document lists the sources behind Video Dithering Tool: the dithering
algorithms, the secondary descriptions used where no primary publication was
verified, the software libraries, and the output format specifications. It is
also a reading list for students who want to understand how the methods work.

All bibliographic details and links were rechecked on 21 December 2026. Where an
entry gives no DOI, a search did not locate one and none has been supplied.
Where a method has no formal primary publication, the note below says so and
names the secondary source used for its kernel weights.

## Reference list

[1] R. W. Floyd and L. Steinberg, “An adaptive algorithm for spatial grey
scale,” _Proc. Soc. Inf. Disp._, vol. 17, no. 2, pp. 75–77, 1976.

[2] J. F. Jarvis, C. N. Judice, and W. H. Ninke, “A survey of techniques for
the display of continuous tone pictures on bilevel displays,” _Comput. Graph.
Image Process._, vol. 5, no. 1, pp. 13–40, Mar. 1976, doi:
[10.1016/S0146-664X(76)80003-2](<https://doi.org/10.1016/S0146-664X(76)80003-2>).

[3] B. E. Bayer, “An optimum method for two-level rendition of continuous-tone
pictures,” in _Proc. IEEE Int. Conf. Commun., Conf. Rec._, 1973, pp. 26-11–26-15.

[4] T. Helland, “Image dithering: Eleven algorithms and source code,” Tanner
Helland, Dec. 28, 2012. Accessed: Dec. 21, 2026. [Online]. Available:
https://tannerhelland.com/2012/12/28/dithering-eleven-algorithms-source-code.html

[5] R. Ulichney, _Digital Halftoning_. Cambridge, MA, USA: MIT Press, 1987,
doi: [10.7551/mitpress/2421.001.0001](https://doi.org/10.7551/mitpress/2421.001.0001).

[6] J. O. Limb, “Design of dither waveforms for quantized visual signals,”
_Bell Syst. Tech. J._, vol. 48, no. 7, pp. 2555–2582, Sep. 1969, doi:
[10.1002/j.1538-7305.1969.tb01187.x](https://doi.org/10.1002/j.1538-7305.1969.tb01187.x).

[7] Python Software Foundation, “Python 3 documentation.” Accessed: Dec. 21, 2026. [Online]. Available: https://docs.python.org/3/

[8] NumPy Developers, “NumPy documentation.” Accessed: Dec. 21, 2026.
[Online]. Available: https://numpy.org/doc/stable/

[9] NumPy Developers, “Random Generator,” NumPy documentation. Accessed:
Dec. 21, 2026. [Online]. Available:
https://numpy.org/doc/stable/reference/random/generator.html

[10] OpenCV, “OpenCV 4.x documentation.” Accessed: Dec. 21, 2026. [Online].
Available: https://docs.opencv.org/4.x/

[11] Pillow Contributors, “Pillow documentation.” Accessed: Dec. 21, 2026.
[Online]. Available: https://pillow.readthedocs.io/en/stable/

[12] Pillow Contributors, “GIF,” Pillow documentation. Accessed: Dec. 21, 2026. [Online]. Available:
https://pillow.readthedocs.io/en/stable/handbook/image-file-formats.html#gif

[13] C. da Costa-Luis, “tqdm documentation.” Accessed: Dec. 21, 2026.
[Online]. Available: https://tqdm.github.io/

[14] “Documentation,” FFmpeg. Accessed: Dec. 21, 2026. [Online]. Available:
https://ffmpeg.org/documentation.html

[15] “ffmpeg Documentation,” FFmpeg. Accessed: Dec. 21, 2026. [Online].
Available: https://ffmpeg.org/ffmpeg.html

[16] VideoLAN, “x264.” Accessed: Dec. 21, 2026. [Online]. Available:
https://www.videolan.org/developers/x264.html

[17] World Wide Web Consortium, _Portable Network Graphics (PNG) Specification
(Third Edition)_, W3C Recommendation, Jun. 24, 2025. [Online]. Available:
https://www.w3.org/TR/png-3/

[18] CompuServe Incorporated, _Graphics Interchange Format, Version 89a_,
Jul. 31, 1990. [Online]. Available:
https://www.w3.org/Graphics/GIF/spec-gif89a.txt

[19] International Telecommunication Union, _Advanced video coding for generic
audiovisual services_, ITU-T Recommendation H.264, Jun. 2026. [Online].
Available: https://www.itu.int/rec/T-REC-H.264/en

## Method map

| CLI method            | Python function              | Reference or attribution                         |
| --------------------- | ---------------------------- | ------------------------------------------------ |
| `floyd_steinberg`     | `floyd_steinberg_dither`     | [1]                                              |
| `atkinson`            | `atkinson_dither`            | Bill Atkinson attribution; kernel from [4]       |
| `jarvis_judice_ninke` | `jarvis_judice_ninke_dither` | [2]                                              |
| `sierra`              | `sierra_dither`              | Frankie Sierra attribution; kernel from [4]      |
| `sierra_lite`         | `sierra_lite_dither`         | Frankie Sierra attribution; kernel from [4]      |
| `ordered`             | `ordered_dither`             | [3]; arbitrary-palette extension in this tool    |
| `random`              | `random_dither`              | [9] for the random generator; [5] for background |

All dithering methods are implemented in `video_dithering.py`.
`apply_dithering` dispatches a CLI method name to the matching Python
function.

## Dithering algorithms

### Floyd-Steinberg

`floyd_steinberg_dither` implements the error-diffusion method from [1] and
diffuses quantization error to four neighbors: 7/16 to the pixel on the right,
3/16 down-left, 5/16 directly below, and 1/16 down-right. No DOI was verified
for [1]. Some bibliographies cite an earlier 1975 SID Symposium digest version
(p. 36); this repository cites the 1976 journal article.

### Atkinson

Atkinson dithering is attributed to Bill Atkinson at Apple Computer for early
Macintosh graphics. No formal primary publication was verified.

`atkinson_dither` sends 1/8 of the quantization error to each of six neighbors:
two pixels to the right on the same row, three on the next row, and one on the
row after that. Only 6/8 of the error is diffused; the remaining 2/8 is
discarded. The kernel matches the description in [4].

### Jarvis-Judice-Ninke

`jarvis_judice_ninke_dither` implements the method in [2] and spreads the
quantization error across a 5 × 3 neighborhood with weights that sum to 48. A
pixel updates up to twelve later neighbors, which smooths gradients more than
Floyd-Steinberg at a higher cost per pixel.

### Sierra (Sierra-3)

Sierra dithering is attributed to Frankie Sierra. No formal primary
publication was verified. The secondary source [4] states that Sierra
published the matrices in 1989 and 1990.

`sierra_dither` uses a 5 × 3 kernel with weights that sum to 32: 5/32 and 3/32
to the two pixels on the right, then 2/32, 4/32, 5/32, 4/32, and 2/32 on the
next row, and 2/32, 3/32, and 2/32 on the row after that. The kernel matches
the description in [4].

### Sierra Lite

Sierra Lite is a smaller variant attributed to Frankie Sierra. No formal
primary publication was verified. The kernel matches the description in [4].

`sierra_lite_dither` uses two rows: 2/4 of the quantization error goes to the
pixel on the right, 1/4 down-left, and 1/4 down. It diffuses the full error
with up to three neighbor updates, compared with up to ten for Sierra-3.

### Ordered (Bayer)

`ordered_dither` tiles a 2 × 2, 4 × 4, or 8 × 8 Bayer threshold matrix over
the frame. Bayer [3] defines the threshold matrices for two-level rendition.
For palettes with more than two colors, this repository extends ordered
dithering [3] by adding a Bayer-derived offset to each pixel before
nearest-color matching. Ulichney [5] provides background on halftoning more
broadly. The print edition carries ISBN 0-262-21009-6, and the electronic
edition carries ISBN 978-0-262-29102-6.

### Random threshold

This repository does not cite a single primary paper for random threshold
dithering. `random_dither` draws independent uniform samples from a local
`numpy.random.Generator` created with `numpy.random.default_rng(seed)` [9]. For
grayscale images it compares each pixel with a random threshold around 128; for
color images it adds noise to each channel before nearest-color matching.
Passing the same `seed` reproduces the output for the same input. Ulichney [5]
provides the background on white-noise dithering as a class.

## Secondary technical reference

Helland [4] is a non-peer-reviewed technical blog post. It is cited here for
the Atkinson, Sierra, and Sierra Lite kernel weights because no formal primary
publications for those kernels were verified. The article also states that
Frankie Sierra published the matrices in 1989 and 1990 and describes other
dithering algorithms that this tool does not implement yet.

## Software and libraries

Dependencies are declared in `pyproject.toml`. Each entry below names the
official documentation or project page for the software the tool uses.

- **Python 3** (3.10 or higher) [7]. Language runtime and standard library.
- **NumPy** [8]. Array storage, vectorized pixel operations, and the local
  random generator in `random_dither` [9].
- **OpenCV** (`opencv-python`) [10]. Video frame reading, frame properties,
  color conversion, and PNG frame writing.
- **Pillow** [11]. Palette image handling and streaming GIF encoding through
  `GifImagePlugin` [12].
- **tqdm** [13]. Progress bar for frame processing.
- **FFmpeg** [14]. Direct MP4 export, source audio copying, and the manual
  frame-to-video commands in the README [15].
- **x264** (`libx264`) [16]. H.264/MPEG-4 AVC encoder library that FFmpeg calls
  when `video_dithering.py` requests `-c:v libx264`.

## Format and codec specifications

- **PNG** [17]. Specification for the exported PNG frames.
- **GIF** [18]. Specification for the `--gif` animated output.
- **H.264/AVC** [19]. Specification for direct MP4 export. The ITU page listed
  H.264 (06/26) as the in-force edition on 21 December 2026.

MP4 output uses FFmpeg [14] for muxing, x264 [16] through `libx264` for H.264
encoding, and the `yuv420p` pixel format.

## Background reading

Limb [6] published an early paper on dither waveforms for quantized visual
signals. The paper is not tied to a specific function in `video_dithering.py`;
it is included as background for the signal-processing view of dithering.

## Suggested reading order

The algorithm sections above follow the order of the `--method` option. A
short path through the primary sources starts with Floyd and Steinberg [1] and
Jarvis, Judice, and Ninke [2] for error diffusion, then moves to Bayer [3] for
ordered dithering and Ulichney [5] for the wider halftoning framework. Helland
[4] covers the Atkinson, Sierra, and Sierra Lite kernels, with the caveat that
it is a secondary technical source. Limb [6] gives the earlier
signal-processing background.
