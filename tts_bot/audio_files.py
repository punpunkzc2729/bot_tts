"""
audio_files.py
~~~~~~~~~~~~~~
Low-level audio file utilities: format conversion and duration probing via FFmpeg.

Both functions are async-safe (they spawn subprocesses, not threads) and raise
AudioFileError with user-readable Thai messages on failure.
"""

from __future__ import annotations

import asyncio
import logging
import shutil
from pathlib import Path

logger = logging.getLogger(__name__)


class AudioFileError(RuntimeError):
    """Raised when a registration audio file cannot be validated or converted."""


# ---------------------------------------------------------------------------
# FFmpeg helpers
# ---------------------------------------------------------------------------


async def probe_duration_seconds(audio_path: Path) -> float:
    """Return the duration of *audio_path* in seconds using ffprobe.

    Raises AudioFileError if ffprobe is missing or reports an error.
    """
    if shutil.which("ffprobe") is None:
        raise AudioFileError(
            "ไม่พบ ffprobe ใน PATH – กรุณาติดตั้ง FFmpeg แล้วเพิ่มไว้ใน PATH ก่อนครับ"
        )

    process = await asyncio.create_subprocess_exec(
        "ffprobe",
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(audio_path),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await process.communicate()

    if process.returncode != 0:
        detail = stderr.decode("utf-8", errors="ignore").strip()
        raise AudioFileError(
            f"อ่านระยะเวลาไฟล์เสียงไม่ได้ครับ: {detail or 'ffprobe returned non-zero exit code'}"
        )

    try:
        return float(stdout.decode("utf-8", errors="ignore").strip())
    except ValueError as exc:
        raise AudioFileError(
            "อ่านระยะเวลาไฟล์เสียงไม่ได้ครับ – กรุณาส่งไฟล์เสียงใหม่อีกครั้ง"
        ) from exc


async def convert_to_mono_wav(input_path: Path, output_path: Path) -> None:
    """Convert any audio file to a 24 kHz, mono, 16-bit signed PCM WAV.

    Writes to a temporary path first, then atomically replaces *output_path*
    to avoid partial writes being consumed by downstream code.

    Raises AudioFileError if ffmpeg is missing or conversion fails.
    """
    if shutil.which("ffmpeg") is None:
        raise AudioFileError(
            "ไม่พบ ffmpeg ใน PATH – กรุณาติดตั้ง FFmpeg แล้วเพิ่มไว้ใน PATH ก่อนครับ"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_output = output_path.with_suffix(".converting.wav")
    temp_output.unlink(missing_ok=True)

    try:
        process = await asyncio.create_subprocess_exec(
            "ffmpeg",
            "-hide_banner",
            "-loglevel", "error",
            "-y",                   # overwrite temp output without prompting
            "-i", str(input_path),
            "-vn",                  # strip any video stream
            "-ac", "1",            # mono
            "-ar", "24000",        # 24 kHz (matches OmniVoice output rate)
            "-sample_fmt", "s16",  # 16-bit signed PCM
            str(temp_output),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        _stdout, stderr = await process.communicate()

        if process.returncode != 0:
            detail = stderr.decode("utf-8", errors="ignore").strip()
            raise AudioFileError(
                f"แปลงไฟล์เสียงเป็น WAV ไม่สำเร็จครับ: {detail or 'ffmpeg returned non-zero exit code'}"
            )

        temp_output.replace(output_path)
        logger.debug("Converted '%s' → '%s'", input_path.name, output_path.name)

    except AudioFileError:
        temp_output.unlink(missing_ok=True)
        raise
    except Exception as exc:
        temp_output.unlink(missing_ok=True)
        raise AudioFileError(f"เกิดข้อผิดพลาดระหว่างแปลงไฟล์เสียง: {exc}") from exc
