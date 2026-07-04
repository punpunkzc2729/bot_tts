"""
workflows/voice_events.py
~~~~~~~~~~~~~~~~~~~~~~~~~
Voice-channel event handlers:

  - handle_voice_state_update: re-evaluates the lonely-disconnect timer and
    triggers a welcome greeting when a member joins the bot's channel.
  - queue_welcome_greeting:    synthesises "{name} เข้ามาในห้องแล้วจ้า" using
    the member's own cloned voice (no name-prefix file, to avoid the name
    being spoken twice).

Both preserve the original gating logic (bots ignored, mute/unmute filtered
out, name-change deactivation re-applied on join).
"""

from __future__ import annotations

import logging
import sqlite3
from typing import TYPE_CHECKING

import discord

from ..constants import NAME_CHANGED_DM
from ..omnivoice_tts import SynthesisError
from ..text_cleaner import clean_display_name

if TYPE_CHECKING:
    from ..bot import ThaiTTSBot

logger = logging.getLogger(__name__)


async def handle_voice_state_update(
    bot: "ThaiTTSBot",
    member: discord.Member,
    before: discord.VoiceState,
    after: discord.VoiceState,
) -> None:
    """Handle voice channel join/leave events."""
    if bot.user is None or member.guild.me is None:
        return

    bot_vc_state = member.guild.me.voice
    bot_channel = bot_vc_state.channel if bot_vc_state else None

    # ── Auto-disconnect scheduling ──────────────────────────────────
    if bot_channel is None:
        # Bot is not in voice – cancel any lingering disconnect task
        bot.audio_queue.cancel_lonely_disconnect(member.guild.id)
    elif before.channel == bot_channel or after.channel == bot_channel:
        # Someone joined or left the bot's channel – re-evaluate loneliness
        bot.audio_queue.schedule_lonely_disconnect(member.guild)

    # Ignore bots for greeting purposes
    if member.bot:
        return

    # ── Welcome greeting: user joined the bot's channel ─────────────
    # Criteria:
    #   - The bot IS in a channel.
    #   - The user's NEW channel is the bot's channel.
    #   - The user was NOT already in the bot's channel (prevents mute/unmute triggers).
    if (
        bot_channel is not None
        and after.channel is not None
        and after.channel.id == bot_channel.id
        and (before.channel is None or before.channel.id != bot_channel.id)
    ):
        try:
            await queue_welcome_greeting(bot, member, bot_channel)
        except sqlite3.Error:
            logger.exception(
                "Database error while preparing welcome greeting for %s.", member.id
            )
        except discord.DiscordException:
            logger.exception(
                "Discord error while queueing welcome greeting for %s.", member.id
            )
        except Exception:
            logger.exception(
                "Unexpected error in welcome greeting for %s.", member.id
            )


async def queue_welcome_greeting(
    bot: "ThaiTTSBot",
    member: discord.Member,
    voice_channel: discord.VoiceChannel | discord.StageChannel,
) -> None:
    """Synthesise and enqueue a welcome greeting for a user who just joined."""
    user_id = str(member.id)
    user = await bot.db.get_user(user_id)

    if user is None or user.registration_status != 1 or user.speaker_embedding is None:
        return  # not registered → no greeting

    # Name-change check
    if member.display_name != user.registered_display_name:
        bot.speaker_cache.pop(user_id, None)
        await bot.db.deactivate_user(user_id)
        bot._delete_file(user.name_audio_path)
        await bot._try_dm(member, NAME_CHANGED_DM)
        return

    speaker_embedding = await bot._get_cached_embedding(user)
    if speaker_embedding is None:
        return

    spoken_name = clean_display_name(user.registered_display_name)
    greeting_text = f"{spoken_name} เข้ามาในห้องแล้วจ้า"

    try:
        greeting_path = await bot.tts.synthesize_message_to_file(
            user_id=user_id,
            text=greeting_text,
            speaker_embedding=speaker_embedding,
            ref_text=spoken_name,
        )
    except SynthesisError:
        logger.exception("Failed to synthesise welcome greeting for user %s.", user_id)
        return

    await bot.audio_queue.enqueue(member.guild, voice_channel, greeting_path)
