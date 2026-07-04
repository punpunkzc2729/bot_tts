"""
workflows/dm_registration.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
DM-based workflows for capturing a user's voice:

  - "name"  : a short clip of the user's nickname → name-prefix audio.
  - "clone" : a longer clip of the reference sentence → full voice clone.

The original handler was a single ~50-line try/except. Here it is split into
linear stages, each with its own responsibility:

    handle_dm_message
      ├─ _pick_attachment          (find audio, guard file size)
      ├─ _resolve_workflow         (name vs clone)
      ├─ _download_and_convert     (download → 24 kHz mono WAV)
      ├─ _validate_and_extract     (duration check → speaker embedding)
      └─ _persist_registration     (render name audio → DB + cache → reply)

The outer try/except in handle_dm_message maps stage failures to user-facing
Thai messages, exactly as before, and the finally block always cleans up the
two temp files.
"""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path
from typing import TYPE_CHECKING

import discord

from ..audio_files import AudioFileError, convert_to_mono_wav
from ..constants import (
    CLONE_INSTRUCTION_DM,
    CLONE_MAX_SECONDS,
    CLONE_MIN_SECONDS,
    CLONE_OK_DM,
    CLONE_REFERENCE_TEXT,
    MISSING_AUDIO_DM,
    NAME_MAX_SECONDS,
    NAME_MIN_SECONDS,
    NAME_REGISTRATION_OK_DM,
)
from ..helpers import (
    first_audio_attachment,
    resolve_display_name,
    temp_converted_path,
    temp_download_path,
    validate_duration,
)
from ..omnivoice_tts import SynthesisError
from ..text_cleaner import clean_display_name

if TYPE_CHECKING:
    from ..bot import ThaiTTSBot

logger = logging.getLogger(__name__)


async def handle_dm_message(bot: "ThaiTTSBot", message: discord.Message) -> None:
    """Process a DM – either a name-registration or voice-clone audio."""
    user_id = str(message.author.id)

    # ── Pick a usable audio attachment ────────────────────────────────
    attachment, workflow, download_path, converted_path = await _prepare(
        bot, message, user_id
    )
    if attachment is None:
        return
    assert workflow is not None

    try:
        # ── Download + convert to 24 kHz mono WAV ──────────────────────
        await attachment.save(download_path)
        await convert_to_mono_wav(download_path, converted_path)

        # ── Validate duration + extract speaker embedding ──────────────
        display_name = resolve_display_name(
            message.author, bot.pending_display_names, bot.guilds
        )
        speaker_embedding, ref_text = await _validate_and_extract(
            bot, converted_path, workflow, display_name
        )
        spoken_name = clean_display_name(display_name)

        # ── Render name audio, persist to DB + cache, reply ────────────
        await _persist_registration(
            bot,
            message.author,
            user_id,
            workflow,
            display_name,
            spoken_name,
            ref_text,
            speaker_embedding,
            converted_path,
        )
    except AudioFileError as exc:
        logger.warning("Invalid registration audio from user %s: %s", user_id, exc)
        await bot._try_dm(message.author, str(exc))
    except SynthesisError as exc:
        logger.exception("OmniVoice processing failed for user %s.", user_id)
        await bot._try_dm(message.author, f"ประมวลผลเสียงไม่สำเร็จครับ: {exc}")
    except sqlite3.Error:
        logger.exception("Database error during registration for user %s.", user_id)
        await bot._try_dm(
            message.author,
            "บันทึกข้อมูลลงทะเบียนไม่สำเร็จครับ กรุณาลองใหม่อีกครั้ง",
        )
    except Exception:
        logger.exception("Unexpected registration error for user %s.", user_id)
        await bot._try_dm(
            message.author,
            "เกิดข้อผิดพลาดระหว่างลงทะเบียนเสียงครับ กรุณาลองใหม่อีกครั้ง",
        )
    finally:
        download_path.unlink(missing_ok=True)
        converted_path.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------


async def _prepare(
    bot: "ThaiTTSBot", message: discord.Message, user_id: str
) -> tuple[discord.Attachment | None, str | None, Path, Path]:
    """Resolve the attachment, workflow and temp paths.

    Returns (attachment=None, ...) when the DM should be answered with a hint
    rather than processed.
    """
    attachment = first_audio_attachment(message)
    download_path = temp_download_path(bot.config, message.author.id, message.attachments[0].filename if message.attachments else "audio")
    converted_path = temp_converted_path(bot.config, message.author.id)

    if attachment is None:
        workflow = bot.pending_dm_workflows.get(user_id)
        hint = CLONE_INSTRUCTION_DM if workflow == "clone" else MISSING_AUDIO_DM
        await bot._try_dm(message.author, hint)
        return None, None, download_path, converted_path

    # File size guard
    if attachment.size > bot.config.max_registration_bytes:
        max_mb = max(1, bot.config.max_registration_bytes // (1024 * 1024))
        await bot._try_dm(
            message.author,
            f"ไฟล์เสียงใหญ่เกินไปครับ กรุณาส่งไฟล์ที่มีขนาดไม่เกิน **{max_mb} MB**",
        )
        return None, None, download_path, converted_path

    # Resolve which workflow we're in
    workflow = bot.pending_dm_workflows.get(user_id)
    user = await bot.db.get_user(user_id)
    if workflow is None:
        workflow = "name" if (user is None or user.registration_status != 1) else "clone"

    return attachment, workflow, download_path, converted_path


async def _validate_and_extract(
    bot: "ThaiTTSBot",
    converted_path: Path,
    workflow: str,
    display_name: str,
) -> tuple[object, str]:
    """Validate the clip duration for *workflow* and extract the embedding.

    Returns (speaker_embedding, ref_text).
    """
    if workflow == "clone":
        await validate_duration(converted_path, CLONE_MIN_SECONDS, CLONE_MAX_SECONDS)
        ref_text = CLONE_REFERENCE_TEXT
    else:
        await validate_duration(converted_path, NAME_MIN_SECONDS, NAME_MAX_SECONDS)
        ref_text = clean_display_name(display_name)

    speaker_embedding = await bot.tts.extract_speaker_embedding(
        converted_path, ref_text
    )
    return speaker_embedding, ref_text


async def _persist_registration(
    bot: "ThaiTTSBot",
    author: discord.User | discord.Member,
    user_id: str,
    workflow: str,
    display_name: str,
    spoken_name: str,
    ref_text: str,  # noqa: ARG001 – kept for API symmetry with the original flow
    speaker_embedding: object,
    converted_path: Path,  # noqa: ARG001 – placeholder for future ref-text rendering
) -> None:
    """Render the permanent name-prefix audio, save to DB + cache, and reply."""
    # Render the permanent name-prefix audio file
    name_audio_path = await bot.tts.synthesize_name_prefix_to_file(
        user_id, spoken_name, speaker_embedding
    )

    # Persist to database
    speaker_blob = bot.tts.serialize_embedding(speaker_embedding)
    await bot.db.upsert_registered_user(
        user_id=user_id,
        display_name=display_name,
        name_audio_path=str(name_audio_path.resolve()),
        speaker_embedding=speaker_blob,
    )

    # Update in-memory cache instantly
    bot.speaker_cache[user_id] = speaker_embedding
    bot.pending_dm_workflows.pop(user_id, None)
    bot.pending_display_names.pop(user_id, None)

    reply = CLONE_OK_DM if workflow == "clone" else NAME_REGISTRATION_OK_DM
    await bot._try_dm(author, reply)
    logger.info(
        "User %s completed '%s' registration workflow (display_name=%r).",
        user_id,
        workflow,
        display_name,
    )
