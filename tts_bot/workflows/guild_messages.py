"""
workflows/guild_messages.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~
Chat-TTS playback workflow for messages sent in a guild text channel.

The flow is expressed as a top-to-bottom early-return chain so the order of
checks reads naturally:

    1. Authorised channel?            ── no  → stop
    2. User record loaded.
    3. Registered & has embedding?    ── no  → prompt name registration, stop
    4. Display name unchanged?        ── no  → deactivate + prompt re-reg, stop
    5. TTS enabled by user?           ── no  → stop
    6. User in a voice channel?       ── no  → stop
    7. Message has speakable text?    ── no  → stop
    8. Speaker embedding available?   ── no  → prompt clone, stop
    9. Permanent name-prefix audio exists?
   10. Join → synthesise → stitch → enqueue.

Behaviour is identical to the original inline handler; this module only
re-shapes it for readability.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

import discord

from ..constants import (
    CLONE_INSTRUCTION_DM,
    NAME_CHANGED_DM,
    NAME_REGISTRATION_DM,
)
from ..omnivoice_tts import SynthesisError
from ..text_cleaner import clean_display_name, clean_message_text

if TYPE_CHECKING:
    from ..bot import ThaiTTSBot

logger = logging.getLogger(__name__)


async def handle_guild_message(bot: "ThaiTTSBot", message: discord.Message) -> None:
    """Process a message sent in a guild text channel."""
    # ── 1. Authorised channel ─────────────────────────────────────────
    if not await bot._is_authorized_channel(message):
        return

    assert isinstance(message.author, discord.Member)
    user_id = str(message.author.id)
    user = await bot.db.get_user(user_id)

    # ── 2/3. Not registered yet (or missing embedding) ────────────────
    if user is None or user.registration_status != 1 or user.speaker_embedding is None:
        bot.pending_display_names[user_id] = message.author.display_name
        bot.pending_dm_workflows[user_id] = "name"
        await bot._try_dm(message.author, NAME_REGISTRATION_DM)
        return

    # ── 4. Name-change detection ──────────────────────────────────────
    if message.author.display_name != user.registered_display_name:
        bot.pending_display_names[user_id] = message.author.display_name
        bot.pending_dm_workflows[user_id] = "name"
        bot.speaker_cache.pop(user_id, None)
        await bot.db.deactivate_user(user_id)
        bot._delete_file(user.name_audio_path)
        await bot._try_dm(message.author, NAME_CHANGED_DM)
        return

    # ── 5. TTS disabled by user ───────────────────────────────────────
    if user.tts_enabled != 1:
        return

    # ── 6. User must be in a voice channel ────────────────────────────
    voice_state = message.author.voice
    if voice_state is None or voice_state.channel is None:
        return  # silently skip – not an error

    # ── 7. Clean the message text ─────────────────────────────────────
    cleaned = clean_message_text(message.clean_content, bot.config.max_tts_chars)
    if not cleaned:
        return  # nothing left after stripping (e.g. pure emoji / URL)

    # ── 8. Speaker embedding ──────────────────────────────────────────
    speaker_embedding = await bot._get_cached_embedding(user)
    if speaker_embedding is None:
        # Has status=1 but no embedding – prompt for clone
        bot.pending_dm_workflows[user_id] = "clone"
        await bot.db.deactivate_user(user_id)
        await bot._try_dm(message.author, CLONE_INSTRUCTION_DM)
        return

    # ── 9. Ensure the permanent name audio file exists ────────────────
    name_audio_path = Path(user.name_audio_path) if user.name_audio_path else None
    if name_audio_path is None or not name_audio_path.exists():
        try:
            name_audio_path = await bot._render_and_store_name_audio(
                user, speaker_embedding
            )
        except SynthesisError as exc:
            logger.exception("Could not render name audio for user %s.", user_id)
            await bot._try_dm(
                message.author, f"สร้างไฟล์เสียงชื่อไม่สำเร็จครับ: {exc}"
            )
            return

    # ── 10. Synthesise, stitch, enqueue ───────────────────────────────
    await _synthesize_and_enqueue(
        bot, message, user_id, cleaned, speaker_embedding, name_audio_path
    )


async def _synthesize_and_enqueue(
    bot: "ThaiTTSBot",
    message: discord.Message,
    user_id: str,
    cleaned: str,
    speaker_embedding: object,
    name_audio_path: Path,
) -> None:
    """Join the user's voice channel and queue the stitched name+message audio."""
    assert message.guild is not None
    try:
        # Join the user's voice channel (moves the bot if already connected elsewhere)
        await bot.audio_queue.join(message.guild, message.author.voice.channel)  # type: ignore[arg-type]

        # Synthesise only the cleaned chat text (no name in prompt)
        message_audio_path = await bot.tts.synthesize_message_to_file(
            user_id=user_id,
            text=cleaned,
            speaker_embedding=speaker_embedding,
            ref_text=clean_display_name(
                (await bot.db.get_user(user_id)).registered_display_name
            ),
        )

        # Stitch: [name prefix audio] + [80 ms silence] + [message audio]
        stitched_path = await bot.tts.stitch_audio_files(
            user_id, name_audio_path, message_audio_path
        )

        # Enqueue the stitched file; also schedule intermediate file cleanup
        await bot.audio_queue.enqueue(
            message.guild,
            message.author.voice.channel,  # type: ignore[arg-type]
            stitched_path,
            cleanup_paths=(message_audio_path,),
        )

    except SynthesisError as exc:
        logger.exception("OmniVoice synthesis failed for user %s.", user_id)
        await bot._try_dm(message.author, f"สร้างเสียงอ่านแชทไม่สำเร็จครับ: {exc}")
    except discord.DiscordException:
        logger.exception(
            "Discord voice operation failed in guild %s.", message.guild.id
        )
