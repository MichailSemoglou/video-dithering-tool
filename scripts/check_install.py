#!/usr/bin/env python3
"""Build or reuse distribution artifacts and check them in a clean environment."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import venv
import zipfile
from collections.abc import Sequence
from email.parser import Parser
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DIST_NAME = 'video-dithering-tool'
WHEEL_REQUIRED_FILES = ('video_dithering.py', 'video_dithering/py.typed')
SDIST_REQUIRED_SUFFIXES = (
    '/video_dithering.py',
    '/video_dithering/py.typed',
    '/tests/test_video_dithering.py',
    '/tests/test_readme_examples.py',
)
PNG_SIGNATURE = b'\x89PNG\r\n\x1a\n'
GIF_SIGNATURES = (b'GIF87a', b'GIF89a')
SMOKE_WIDTH = 32
SMOKE_HEIGHT = 32
SMOKE_FRAMES = '5'


def _run(
    command: Sequence[str | os.PathLike[str]],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    capture_output: bool = False,
) -> subprocess.CompletedProcess[str]:
    """Run a command, echoing it and raising on a non-zero exit status."""
    printable = ' '.join(str(part) for part in command)
    print(f'+ {printable}', flush=True)
    try:
        return subprocess.run(
            [str(part) for part in command],
            cwd=cwd,
            env=env,
            check=True,
            text=True,
            capture_output=capture_output,
        )
    except subprocess.CalledProcessError as exc:
        if exc.stdout:
            print(exc.stdout.strip(), file=sys.stderr)
        if exc.stderr:
            print(exc.stderr.strip(), file=sys.stderr)
        raise


def _build_distribution(dist_dir: Path) -> None:
    """Remove stale artifacts and build a fresh sdist and wheel."""
    if dist_dir.exists():
        # Clear previous local artifacts so the check validates only the fresh build.
        shutil.rmtree(dist_dir)
    dist_dir.mkdir(parents=True)
    _run([sys.executable, '-m', 'build', '--outdir', dist_dir], cwd=REPO_ROOT)


def _find_artifacts(dist_dir: Path) -> tuple[Path, Path]:
    """Return the single wheel and sdist in the distribution directory."""
    wheels = sorted(dist_dir.glob('*.whl'))
    sdists = sorted(dist_dir.glob('*.tar.gz'))
    if len(wheels) != 1 or len(sdists) != 1:
        raise SystemExit(
            f'Error: expected one wheel and one sdist in {dist_dir}, '
            f'found {len(wheels)} wheel(s) and {len(sdists)} sdist(s)'
        )
    return wheels[0], sdists[0]


def _check_wheel(wheel: Path) -> tuple[str, str]:
    """Verify required wheel files and return the package name and version."""
    with zipfile.ZipFile(wheel) as archive:
        names = set(archive.namelist())
        missing = [name for name in WHEEL_REQUIRED_FILES if name not in names]
        if missing:
            raise SystemExit(f'Error: {wheel.name} is missing required files: {", ".join(missing)}')
        metadata_name = next(
            (name for name in names if name.endswith('.dist-info/METADATA')),
            None,
        )
        if metadata_name is None:
            raise SystemExit(f'Error: {wheel.name} has no METADATA file')
        metadata = Parser().parsestr(archive.read(metadata_name).decode('utf-8'))
    name = metadata.get('Name')
    version = metadata.get('Version')
    if not name or not version:
        raise SystemExit(f'Error: {wheel.name} metadata lacks Name or Version')
    return name, version


def _check_sdist(sdist: Path) -> None:
    """Verify that the sdist contains the module, tests, and typing marker."""
    with tarfile.open(sdist, 'r:gz') as archive:
        names = set(archive.getnames())
    missing = [
        suffix[1:]
        for suffix in SDIST_REQUIRED_SUFFIXES
        if not any(name.endswith(suffix) for name in names)
    ]
    if missing:
        raise SystemExit(f'Error: {sdist.name} is missing required files: {", ".join(missing)}')


def _create_venv(work_dir: Path) -> tuple[Path, Path]:
    """Create a fresh virtual environment and return its Python and script directory."""
    venv_dir = work_dir / 'venv'
    venv.EnvBuilder(with_pip=True).create(venv_dir)
    bin_dir = venv_dir / ('Scripts' if os.name == 'nt' else 'bin')
    python_name = 'python.exe' if os.name == 'nt' else 'python'
    return bin_dir / python_name, bin_dir


def _clean_environment() -> dict[str, str]:
    """Return an environment that cannot import the repository checkout."""
    env = os.environ.copy()
    for name in ('PYTHONPATH', 'PYTHONHOME'):
        env.pop(name, None)
    env['PYTHONNOUSERSITE'] = '1'
    env['PIP_DISABLE_PIP_VERSION_CHECK'] = '1'
    env['PIP_NO_INPUT'] = '1'
    return env


def _install_and_verify_package(
    venv_python: Path,
    venv_dir: Path,
    wheel: Path,
    expected_name: str,
    expected_version: str,
    work_dir: Path,
    env: dict[str, str],
) -> None:
    """Install the wheel in the fresh environment and verify metadata and import path."""
    _run(
        [venv_python, '-m', 'pip', 'install', '--disable-pip-version-check', wheel],
        cwd=work_dir,
        env=env,
    )
    code = (
        'import importlib.metadata as metadata, pathlib, video_dithering; '
        f'print(metadata.version({expected_name!r})); '
        'print(pathlib.Path(video_dithering.__file__).resolve())'
    )
    result = _run([venv_python, '-c', code], cwd=work_dir, env=env, capture_output=True)
    lines = result.stdout.strip().splitlines()
    if len(lines) != 2:
        raise SystemExit('Error: installed package probe returned unexpected output')
    installed_version, module_path = lines
    if installed_version != expected_version:
        raise SystemExit(
            f'Error: installed version {installed_version} does not match {expected_version}'
        )
    resolved_module = Path(module_path)
    if not resolved_module.is_relative_to(venv_dir.resolve()):
        raise SystemExit(
            f'Error: video_dithering imported from {resolved_module}, '
            'not from the fresh environment'
        )


def _generate_sample_video(work_dir: Path, env: dict[str, str]) -> Path:
    """Generate a short clip with an audio track for export smoke checks."""
    for tool in ('ffmpeg', 'ffprobe'):
        if shutil.which(tool) is None:
            raise SystemExit(
                f'Error: {tool} must be installed and on PATH for the installation check'
            )
    input_video = work_dir / 'input.mp4'
    _run(
        [
            'ffmpeg',
            '-hide_banner',
            '-loglevel',
            'error',
            '-nostdin',
            '-y',
            '-f',
            'lavfi',
            '-i',
            'testsrc2=size=64x64:rate=10',
            '-f',
            'lavfi',
            '-i',
            'sine=frequency=440:sample_rate=44100',
            '-t',
            '0.5',
            '-c:v',
            'libx264',
            '-pix_fmt',
            'yuv420p',
            '-c:a',
            'aac',
            '-shortest',
            input_video,
        ],
        cwd=work_dir,
        env=env,
        capture_output=True,
    )
    if not input_video.is_file() or input_video.stat().st_size == 0:
        raise SystemExit('Error: failed to generate the sample input video')
    return input_video


def _require_signature(path: Path, signatures: tuple[bytes, ...], label: str) -> None:
    """Verify that an output file is non-empty and starts with a known signature."""
    if not path.is_file() or path.stat().st_size == 0:
        raise SystemExit(f'Error: {label} output is missing or empty: {path}')
    with path.open('rb') as handle:
        header = handle.read(max(len(signature) for signature in signatures))
    if not any(header.startswith(signature) for signature in signatures):
        raise SystemExit(f'Error: {label} output has an unexpected signature: {path}')


def _check_mp4(
    mp4_path: Path,
    width: int,
    height: int,
    work_dir: Path,
    env: dict[str, str],
) -> None:
    """Verify the MP4 container, H.264 video, dimensions, and copied AAC audio."""
    if not mp4_path.is_file() or mp4_path.stat().st_size == 0:
        raise SystemExit(f'Error: MP4 output is missing or empty: {mp4_path}')
    with mp4_path.open('rb') as handle:
        header = handle.read(12)
    if len(header) < 12 or header[4:8] != b'ftyp':
        raise SystemExit(f'Error: MP4 output has an unexpected header: {mp4_path}')
    probe = _run(
        [
            'ffprobe',
            '-v',
            'error',
            '-show_entries',
            'stream=codec_type,codec_name,width,height',
            '-of',
            'json',
            str(mp4_path),
        ],
        cwd=work_dir,
        env=env,
        capture_output=True,
    )
    streams = json.loads(probe.stdout).get('streams', [])
    video = next((stream for stream in streams if stream.get('codec_type') == 'video'), None)
    audio = next((stream for stream in streams if stream.get('codec_type') == 'audio'), None)
    if video is None or video.get('codec_name') != 'h264':
        raise SystemExit('Error: MP4 output does not contain an H.264 video stream')
    if video.get('width') != width or video.get('height') != height:
        raise SystemExit(
            f'Error: MP4 dimensions are {video.get("width")}x{video.get("height")}, '
            f'expected {width}x{height}'
        )
    if audio is None or audio.get('codec_name') != 'aac':
        raise SystemExit('Error: MP4 output does not contain the copied AAC audio stream')


def _run_cli_smoke(
    cli_path: Path,
    input_video: Path,
    work_dir: Path,
    env: dict[str, str],
) -> None:
    """Exercise help and PNG, GIF, and MP4 exports with the installed console script."""
    help_result = _run([cli_path, '--help'], cwd=work_dir, env=env, capture_output=True)
    if 'usage:' not in help_result.stdout.lower():
        raise SystemExit('Error: video-dithering --help did not print usage information')

    png_dir = work_dir / 'frames'
    _run(
        [
            cli_path,
            input_video,
            '-o',
            png_dir,
            '-w',
            str(SMOKE_WIDTH),
            '--height',
            str(SMOKE_HEIGHT),
            '-f',
            SMOKE_FRAMES,
            '-m',
            'ordered',
        ],
        cwd=work_dir,
        env=env,
    )
    png_files = sorted(png_dir.glob('frame_*.png'))
    if not png_files:
        raise SystemExit('Error: PNG export did not write any frames')
    for png_file in png_files:
        _require_signature(png_file, (PNG_SIGNATURE,), 'PNG')

    gif_path = work_dir / 'output.gif'
    _run(
        [
            cli_path,
            input_video,
            '--gif',
            '-o',
            gif_path,
            '-w',
            str(SMOKE_WIDTH),
            '--height',
            str(SMOKE_HEIGHT),
            '-f',
            SMOKE_FRAMES,
            '-m',
            'ordered',
            '--color',
        ],
        cwd=work_dir,
        env=env,
    )
    _require_signature(gif_path, GIF_SIGNATURES, 'GIF')

    mp4_path = work_dir / 'output.mp4'
    _run(
        [
            cli_path,
            input_video,
            '-o',
            mp4_path,
            '-w',
            str(SMOKE_WIDTH),
            '--height',
            str(SMOKE_HEIGHT),
            '-f',
            SMOKE_FRAMES,
            '-m',
            'sierra_lite',
        ],
        cwd=work_dir,
        env=env,
    )
    _check_mp4(mp4_path, SMOKE_WIDTH, SMOKE_HEIGHT, work_dir, env)


def _run_installed_tests(venv_python: Path, work_dir: Path, env: dict[str, str]) -> None:
    """Run a copy of the test suite against the installed wheel."""
    tests_copy = work_dir / 'tests'
    shutil.copytree(
        REPO_ROOT / 'tests',
        tests_copy,
        ignore=shutil.ignore_patterns('__pycache__'),
    )
    shutil.copy2(REPO_ROOT / 'README.md', work_dir / 'README.md')
    _run(
        [venv_python, '-m', 'unittest', 'discover', '-s', 'tests', '-v'],
        cwd=work_dir,
        env=env,
    )


def run_smoke_check(dist_dir: Path | None) -> None:
    """Build or reuse distribution artifacts and verify them in a clean environment."""
    if dist_dir is None:
        dist_dir = REPO_ROOT / 'dist'
        _build_distribution(dist_dir)
    wheel, sdist = _find_artifacts(dist_dir)
    _run(
        [sys.executable, '-m', 'twine', 'check', wheel, sdist],
        cwd=REPO_ROOT,
    )
    package_name, version = _check_wheel(wheel)
    if package_name != DIST_NAME:
        raise SystemExit(f'Error: wheel package name is {package_name}, expected {DIST_NAME}')
    _check_sdist(sdist)
    print(f'Verified artifacts for {package_name} {version} in {dist_dir}')

    with tempfile.TemporaryDirectory(prefix='video-dithering-smoke-') as temp_name:
        work_dir = Path(temp_name)
        venv_python, bin_dir = _create_venv(work_dir)
        env = _clean_environment()
        _install_and_verify_package(
            venv_python,
            work_dir / 'venv',
            wheel,
            package_name,
            version,
            work_dir,
            env,
        )
        cli_name = 'video-dithering.exe' if os.name == 'nt' else 'video-dithering'
        cli_path = bin_dir / cli_name
        if not cli_path.is_file():
            raise SystemExit(f'Error: console script was not installed at {cli_path}')
        input_video = _generate_sample_video(work_dir, env)
        _run_cli_smoke(cli_path, input_video, work_dir, env)
        _run_installed_tests(venv_python, work_dir, env)
    print('Clean-environment installation check passed.')


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line options for the installation check."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--dist-dir',
        type=Path,
        default=None,
        help='reuse existing artifacts in this directory instead of building fresh ones',
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Run the clean-environment installation check."""
    args = parse_args(argv)
    dist_dir = args.dist_dir.resolve() if args.dist_dir is not None else None
    try:
        run_smoke_check(dist_dir)
    except subprocess.CalledProcessError as exc:
        raise SystemExit(exc.returncode) from exc


if __name__ == '__main__':
    main()
