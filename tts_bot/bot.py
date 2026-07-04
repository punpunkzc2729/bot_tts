"""
bot.py
~~~~~~
ThaiTTSBot – a thin facade that wires together the bot's services and
delegates all behaviour to dedicated modules:

  - services:     config, database, OmniVoice TTS, audio queue, speaker cache.
  - workflows/:   guild-message TTS, DM registration/clone, voice events.
  - commands/:    slash-command Cogs.

The class itself stays small on purpose: lifecycle hooks (setup_hook,
on_ready), event routing (on_message / on_voice_state_update) and the few
helpers that the workflows need as bot methods (speaker cache, name-audio
rendering, authorised-channel / display-name plumbing).

This module re-exports OmniVoiceTTSService and AudioQueueManager so the
existing patch targets (``tts_bot.bot.OmniVoiceTTSService`` and
``tts_bot.audio_queue.AudioQueueManager``) keep working.
"""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path
from typing import Any

import discord
from discord.ext import commands

from .audio_queue import AudioQueueManager
from .config import BotConfig
from .database import Database, UserRecord
from .helpers import delete_file, resolve_display_name, try_dm
from .omnivoice_tts import OmniVoiceTTSService, SynthesisError
from .text_cleaner import clean_display_name

from .commands.tts_cmds import TTSCommandsCog
from .commands.voice_cmds import VoiceCommandsCog
from .workflows.dm_registration import handle_dm_message
from .workflows.guild_messages import handle_guild_message
from .workflows.voice_events import handle_voice_state_update, queue_welcome_greeting

logger = logging.getLogger(__name__)


class ThaiTTSBot(commands.Bot):
    """Discord TTS Bot with Thai voice cloning via OmniVoice."""

    def __init__(self, config: BotConfig) -> None:
        intents = discord.Intents.default()
        intents.guilds = True
        intents.members = True          # needed to resolve display names on DM
        intents.messages = True
        intents.message_content = True
        intents.voice_states = True

        super().__init__(command_prefix=config.command_prefix, intents=intents)

        self.config = config
        self.db = Database(config.database_path)
        self.tts = OmniVoiceTTSService(config)
        self.audio_queue = AudioQueueManager(
            auto_disconnect_seconds=config.auto_disconnect_seconds
        )

        # RAM cache: user_id → deserialized Torch tensor
        self.speaker_cache: dict[str, Any] = {}

        # Tracks the display name a user had when they triggered a DM workflow
        self.pending_display_names: dict[str, str] = {}
        # Tracks which DM workflow is expected next: "name" | "clone"
        self.pending_dm_workflows: dict[str, str] = {}

    # ------------------------------------------------------------------
    # Lifecycle hooks
    # ------------------------------------------------------------------

    async def setup_hook(self) -> None:
        """Called once by discord.py before the bot connects to the gateway."""
        await self.db.init_schema()

        # Load feature Cogs
        await self.add_cog(VoiceCommandsCog(self))
        await self.add_cog(TTSCommandsCog(self))

        # Sync slash commands
        if self.config.test_guild_id is not None:
            guild_obj = discord.Object(id=self.config.test_guild_id)
            self.tree.copy_global_to(guild=guild_obj)
            synced = await self.tree.sync(guild=guild_obj)
            logger.info(
                "Synced %d application commands to test guild %s.",
                len(synced),
                self.config.test_guild_id,
            )
        else:
            synced = await self.tree.sync()
            logger.info("Synced %d global application commands.", len(synced))

    async def on_ready(self) -> None:
        user_tag = f"{self.user} ({self.user.id})" if self.user else "unknown"
        logger.info("Bot is ready. Logged in as %s.", user_tag)
        await self._load_speaker_cache()

    # ------------------------------------------------------------------
    # Event routing → workflows
    # ------------------------------------------------------------------

    async def on_message(self, message: discord.Message) -> None:
        if message.author.bot:
            return

        try:
            if message.guild is None:
                await self._handle_dm_message(message)
            else:
                await self._handle_guild_message(message)
        except sqlite3.Error:
            logger.exception(
                "Database error while handling message from %s.", message.author
            )
            await self._try_dm(
                message.author, "ฐานข้อมูลมีปัญหาชั่วคราวครับ กรุณาลองใหม่อีกครั้ง"
            )
        except discord.DiscordException:
            logger.exception(
                "Discord API error while handling message from %s.", message.author
            )
        except Exception:
            logger.exception(
                "Unexpected error while handling message from %s.", message.author
            )

    async def on_voice_state_update(
        self,
        member: discord.Member,
        before: discord.VoiceState,
        after: discord.VoiceState,
    ) -> None:
        await handle_voice_state_update(self, member, before, after)

    # ------------------------------------------------------------------
    # Workflow delegation wrappers
    #
    # Kept as instance methods so tests and workflows can call them directly
    # and so the routing above reads naturally.
    # ------------------------------------------------------------------

    async def _handle_guild_message(self, message: discord.Message) -> None:
        await handle_guild_message(self, message)

    async def _handle_dm_message(self, message: discord.Message) -> None:
        await handle_dm_message(self, message)

    async def _queue_welcome_greeting(
        self,
        member: discord.Member,
        voice_channel: discord.VoiceChannel | discord.StageChannel,
    ) -> None:
        await queue_welcome_greeting(self, member, voice_channel)

    # ------------------------------------------------------------------
    # Speaker-cache management
    # ------------------------------------------------------------------

    async def _load_speaker_cache(self) -> None:
        """Load all active users' speaker embeddings from DB into RAM."""
        loaded = 0
        failed = 0
        self.speaker_cache.clear()

        for user in await self.db.get_active_users():
            if not user.speaker_embedding:
                continue
            try:
                self.speaker_cache[user.user_id] = self.tts.deserialize_embedding(
                    user.speaker_embedding
                )
                loaded += 1
            except Exception:
                logger.exception(
                    "Failed to deserialize speaker embedding for user %s.",
                    user.user_id,
                )
                failed += 1

        logger.info(
            "Speaker cache loaded: %d active embeddings in RAM (%d failed).",
            loaded,
            failed,
        )

    async def _get_cached_embedding(self, user: UserRecord) -> Any | None:
        """Return the speaker embedding tensor from cache or deserialise from DB."""
        cached = self.speaker_cache.get(user.user_id)
        if cached is not None:
            return cached
        if not user.speaker_embedding:
            return None
        try:
            tensor = self.tts.deserialize_embedding(user.speaker_embedding)
        except Exception:
            logger.exception(
                "Could not deserialise speaker embedding for user %s.", user.user_id
            )
            return None
        self.speaker_cache[user.user_id] = tensor
        return tensor

    # ------------------------------------------------------------------
    # Helpers used by workflows
    # ------------------------------------------------------------------

    async def _render_and_store_name_audio(
        self, user: UserRecord, speaker_embedding: Any
    ) -> Path:
        """Synthesise + save the permanent name-prefix audio file and update DB."""
        name_audio_path = await self.tts.synthesize_name_prefix_to_file(
            user.user_id,
            clean_display_name(user.registered_display_name),
            speaker_embedding,
        )
        assert user.speaker_embedding is not None
        await self.db.upsert_registered_user(
            user_id=user.user_id,
            display_name=user.registered_display_name,
            name_audio_path=str(name_audio_path.resolve()),
            speaker_embedding=user.speaker_embedding,
        )
        return name_audio_path

    async def _is_authorized_channel(self, message: discord.Message) -> bool:
        """Return True if the message is in the guild's bound channel (or if unbound)."""
        assert message.guild is not None
        settings = await self.db.get_guild_settings(str(message.guild.id))
        return (
            settings.bound_channel_id is None
            or settings.bound_channel_id == str(message.channel.id)
        )

    def _resolve_display_name(self, user: discord.User | discord.Member) -> str:
        """Best available display name for *user* (delegates to helpers)."""
        return resolve_display_name(user, self.pending_display_names, self.guilds)

    def _delete_file(self, path: str | None) -> None:
        delete_file(path)

    async def _try_dm(self, user: discord.User | discord.Member, content: str) -> bool:
        return try_dm(user, content)
