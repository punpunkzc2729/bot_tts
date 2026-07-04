"""
helpers.py
~~~~~~~~~~
General-purpose helpers shared across the bot's workflows.

These functions are intentionally side-effect free with respect to the bot's
business logic: they deal with Discord plumbing (DM sending, attachment
detection, display-name resolution), file lifecycle (temp paths, deletion)
and audio duration validation. Each takes the context it needs as arguments
rather than holding hidden state.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import discord

from .audio_files import probe_duration_seconds
from .audio_files import AudioFileError
from .config import BotConfig
from .constants import SUPPORTED_AUDIO_EXTENSIONS

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# DM / file plumbing
# ---------------------------------------------------------------------------


async def try_dm(user: discord.User | discord.Member, content: str) -> bool:
    """Send a DM. Returns False silently if the user has DMs closed."""
    try:
        await user.send(content)
        return True
    except discord.Forbidden:
        logger.warning("Cannot DM user %s – DMs are disabled.", user)
    except discord.HTTPException:
        logger.exception("Failed to send DM to user %s.", user)
    return False


def delete_file(path: str | None) -> None:
    """Best-effort delete of a file path; logs (never raises) on OSError."""
    if not path:
        return
    try:
        Path(path).unlink(missing_ok=True)
    except OSError:
        logger.exception("Failed to delete file '%s'.", path)


# ---------------------------------------------------------------------------
# Temp file paths
# ---------------------------------------------------------------------------


def temp_download_path(config: BotConfig, user_id: int, filename: str) -> Path:
    """Build a unique temp path for a freshly downloaded attachment."""
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_AUDIO_EXTENSIONS:
        suffix = ".audio"
    config.temp_dir.mkdir(parents=True, exist_ok=True)
    return config.temp_dir / f"upload_{user_id}_{time.time_ns()}{suffix}"


def temp_converted_path(config: BotConfig, user_id: int) -> Path:
    """Build a unique temp path for the mono-converted WAV."""
    config.temp_dir.mkdir(parents=True, exist_ok=True)
    return config.temp_dir / f"reg_{user_id}_{time.time_ns()}.wav"


# ---------------------------------------------------------------------------
# Audio attachment detection
# ---------------------------------------------------------------------------


def first_audio_attachment(message: discord.Message) -> discord.Attachment | None:
    """Return the first audio attachment in *message*, or None."""
    for attachment in message.attachments:
        suffix = Path(attachment.filename).suffix.lower()
        content_type = (attachment.content_type or "").lower()
        if suffix in SUPPORTED_AUDIO_EXTENSIONS or content_type.startswith("audio/"):
            return attachment
    return None


# ---------------------------------------------------------------------------
# Duration validation
# ---------------------------------------------------------------------------


async def validate_duration(
    audio_path: Path, min_s: float, max_s: float
) -> None:
    """Raise AudioFileError if *audio_path* duration falls outside [min_s, max_s]."""
    duration = await probe_duration_seconds(audio_path)
    if duration < min_s or duration > max_s:
        raise AudioFileError(
            f"ไฟล์เสียงต้องมีความยาวประมาณ **{min_s:g}–{max_s:g} วินาที** ครับ "
            f"(ได้รับ: {duration:.1f} วินาที)"
        )


# ---------------------------------------------------------------------------
# Display-name resolution
# ---------------------------------------------------------------------------


def resolve_display_name(
    user: discord.User | discord.Member,
    pending_display_names: dict[str, str],
    guilds: list[discord.Guild],
) -> str:
    """Return the best available display name for a user.

    Priority:
      1. A pending name stored when the DM workflow was triggered.
      2. The member's server nickname (resolved from shared guilds).
      3. The user's global display_name.
    """
    user_id = str(user.id)
    pending = pending_display_names.get(user_id)
    if pending:
        return pending

    for guild in guilds:
        member = guild.get_member(user.id)
        if member is not None:
            return member.display_name

    return user.display_name
