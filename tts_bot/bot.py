"""
bot.py
~~~~~~
ThaiTTSBot – the main discord.py Bot subclass.

Responsibilities:
  - Startup: initialise DB schema, load active speaker embeddings into RAM cache.
  - Guild messages: detect registration state, clean text, synthesise + stitch audio.
  - DM messages: handle registration (name audio) and voice-clone workflows.
  - Voice state events: welcome greeting on join, lonely-disconnect detection.
  - Slash commands: /join, /leave, /clone, /tts-toggle, /tts-bind.
"""

from __future__ import annotations

import logging
import sqlite3
import time
from pathlib import Path
from typing import Any

import discord
from discord import app_commands
from discord.ext import commands

from .audio_files import AudioFileError, convert_to_mono_wav, probe_duration_seconds
from .audio_queue import AudioQueueManager
from .config import BotConfig
from .database import Database, UserRecord
from .omnivoice_tts import OmniVoiceTTSService, SynthesisError
from .text_cleaner import clean_display_name, clean_message_text

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Static DM / notification strings (Thai)
# ---------------------------------------------------------------------------

NAME_REGISTRATION_DM = (
    "คุณยังไม่ได้ลงทะเบียนเสียงชื่อครับ 🎙️\n"
    "กรุณาส่ง Voice Message สั้นๆ ประมาณ **1–6 วินาที** "
    "โดยพูดเฉพาะ **ชื่อเล่น** ของคุณใน DM นี้เพื่อเปิดใช้งานระบบ TTS ครับ"
)

NAME_CHANGED_DM = (
    "ระบบตรวจพบว่าคุณ **เปลี่ยนชื่อ** ใน Discord! 🔄\n"
    "กรุณาส่ง Voice Message ชื่อเล่นใหม่ของคุณใน DM นี้อีกครั้งเพื่อเปิดใช้งาน TTS ครับ"
)

NAME_REGISTRATION_OK_DM = (
    "✅ ลงทะเบียนเสียงชื่อสำเร็จแล้ว!\n"
    "ระบบพร้อมอ่านแชทของคุณด้วยเสียงต้นแบบนี้แล้วครับ "
    "หากต้องการโคลนเสียงเพื่อความแม่นยำสูงขึ้น ใช้คำสั่ง `/clone` ได้เลยครับ 🎉"
)

CLONE_REFERENCE_TEXT = (
    "กรุงเทพมหานครเป็นเมืองหลวงที่มีการจราจรคับคั่ง "
    "ประชาชนส่วนใหญ่ต้องปรับตัวและวางแผนการเดินทางอย่างรอบคอบเพื่อไปปฏิบัติภารกิจประจำวัน"
)

CLONE_INSTRUCTION_DM = (
    "🎤 กรุณาส่ง Voice Message หรือไฟล์เสียง (.mp3, .wav) "
    "โดยพูดประโยคต่อไปนี้อย่างชัดเจนเพื่อทำการ **โคลนเสียง** ให้บอทครับ:\n\n"
    f"*\"{CLONE_REFERENCE_TEXT}\"*"
)

CLONE_OK_DM = (
    "✅ โคลนเสียงสำเร็จแล้ว!\n"
    "ต่อไปนี้บอทจะใช้ **เสียงของคุณ** ในการอ่านแชทใน voice channel ครับ 🎉"
)

MISSING_AUDIO_DM = (
    "กรุณาแนบ **Voice Message** หรือไฟล์เสียง (.mp3, .wav, .ogg …) "
    "เพื่อให้บอทประมวลผลเสียงของคุณครับ"
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SUPPORTED_AUDIO_EXTENSIONS = {
    ".mp3", ".wav", ".m4a", ".ogg", ".oga", ".opus",
    ".webm", ".flac", ".aac", ".wma",
}

NAME_MIN_SECONDS = 1.0
NAME_MAX_SECONDS = 6.0
CLONE_MIN_SECONDS = 5.0
CLONE_MAX_SECONDS = 60.0


# ---------------------------------------------------------------------------
# Bot class
# ---------------------------------------------------------------------------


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

        self._register_commands()

    # ------------------------------------------------------------------
    # Lifecycle hooks
    # ------------------------------------------------------------------

    async def setup_hook(self) -> None:
        """Called once by discord.py before the bot connects to the gateway."""
        await self.db.init_schema()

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
                    "Failed to deserialize speaker embedding for user %s.", user.user_id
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
    # Event: on_message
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
            logger.exception("Database error while handling message from %s.", message.author)
            await self._try_dm(
                message.author, "ฐานข้อมูลมีปัญหาชั่วคราวครับ กรุณาลองใหม่อีกครั้ง"
            )
        except discord.DiscordException:
            logger.exception("Discord API error while handling message from %s.", message.author)
        except Exception:
            logger.exception("Unexpected error while handling message from %s.", message.author)

    # ------------------------------------------------------------------
    # Guild message handler
    # ------------------------------------------------------------------

    async def _handle_guild_message(self, message: discord.Message) -> None:
        """Process a message sent in a guild text channel."""
        if not await self._is_authorized_channel(message):
            return

        assert isinstance(message.author, discord.Member)
        user_id = str(message.author.id)
        user = await self.db.get_user(user_id)

        # ── Not registered yet ──────────────────────────────────────────
        if user is None or user.registration_status != 1 or user.speaker_embedding is None:
            self.pending_display_names[user_id] = message.author.display_name
            self.pending_dm_workflows[user_id] = "name"
            await self._try_dm(message.author, NAME_REGISTRATION_DM)
            return

        # ── Name-change detection ───────────────────────────────────────
        if message.author.display_name != user.registered_display_name:
            self.pending_display_names[user_id] = message.author.display_name
            self.pending_dm_workflows[user_id] = "name"
            self.speaker_cache.pop(user_id, None)
            await self.db.deactivate_user(user_id)
            self._delete_file(user.name_audio_path)
            await self._try_dm(message.author, NAME_CHANGED_DM)
            return

        # ── TTS disabled by user ────────────────────────────────────────
        if user.tts_enabled != 1:
            return

        # ── User must be in a voice channel ────────────────────────────
        voice_state = message.author.voice
        if voice_state is None or voice_state.channel is None:
            return  # silently skip – not an error

        # ── Clean the message text ──────────────────────────────────────
        cleaned = clean_message_text(message.clean_content, self.config.max_tts_chars)
        if not cleaned:
            return  # nothing left after stripping (e.g. pure emoji / URL)

        # ── Get speaker embedding ───────────────────────────────────────
        speaker_embedding = await self._get_cached_embedding(user)
        if speaker_embedding is None:
            # Has status=1 but no embedding – prompt for clone
            self.pending_dm_workflows[user_id] = "clone"
            await self.db.deactivate_user(user_id)
            await self._try_dm(message.author, CLONE_INSTRUCTION_DM)
            return

        # ── Ensure the permanent name audio file exists ─────────────────
        name_audio_path = Path(user.name_audio_path) if user.name_audio_path else None
        if name_audio_path is None or not name_audio_path.exists():
            try:
                name_audio_path = await self._render_and_store_name_audio(user, speaker_embedding)
            except SynthesisError as exc:
                logger.exception("Could not render name audio for user %s.", user_id)
                await self._try_dm(message.author, f"สร้างไฟล์เสียงชื่อไม่สำเร็จครับ: {exc}")
                return

        # ── Synthesise, stitch, enqueue ─────────────────────────────────
        try:
            # Join the user's voice channel (moves the bot if already connected elsewhere)
            await self.audio_queue.join(message.guild, voice_state.channel)

            # Synthesise only the cleaned chat text (no name in prompt)
            message_audio_path = await self.tts.synthesize_message_to_file(
                user_id=user_id,
                text=cleaned,
                speaker_embedding=speaker_embedding,
                ref_text=clean_display_name(user.registered_display_name),
            )

            # Stitch: [name prefix audio] + [80 ms silence] + [message audio]
            stitched_path = await self.tts.stitch_audio_files(
                user_id, name_audio_path, message_audio_path
            )

            # Enqueue the stitched file; also schedule intermediate file cleanup
            await self.audio_queue.enqueue(
                message.guild,
                voice_state.channel,
                stitched_path,
                cleanup_paths=(message_audio_path,),
            )

        except SynthesisError as exc:
            logger.exception("OmniVoice synthesis failed for user %s.", user_id)
            await self._try_dm(
                message.author, f"สร้างเสียงอ่านแชทไม่สำเร็จครับ: {exc}"
            )
        except discord.DiscordException:
            logger.exception("Discord voice operation failed in guild %s.", message.guild.id)

    # ------------------------------------------------------------------
    # DM message handler
    # ------------------------------------------------------------------

    async def _handle_dm_message(self, message: discord.Message) -> None:
        """Process a DM – either a name-registration or voice-clone audio."""
        user_id = str(message.author.id)

        # Determine which audio attachment (if any) to process
        attachment = self._first_audio_attachment(message)
        if attachment is None:
            workflow = self.pending_dm_workflows.get(user_id)
            hint = CLONE_INSTRUCTION_DM if workflow == "clone" else MISSING_AUDIO_DM
            await self._try_dm(message.author, hint)
            return

        # File size guard
        if attachment.size > self.config.max_registration_bytes:
            max_mb = max(1, self.config.max_registration_bytes // (1024 * 1024))
            await self._try_dm(
                message.author,
                f"ไฟล์เสียงใหญ่เกินไปครับ กรุณาส่งไฟล์ที่มีขนาดไม่เกิน **{max_mb} MB**",
            )
            return

        # Resolve which workflow we're in
        workflow = self.pending_dm_workflows.get(user_id)
        user = await self.db.get_user(user_id)
        if workflow is None:
            workflow = "name" if (user is None or user.registration_status != 1) else "clone"

        download_path = self._temp_download_path(message.author.id, attachment.filename)
        converted_path = self._temp_converted_path(message.author.id)

        try:
            # 1. Download the attachment
            await attachment.save(download_path)

            # 2. Convert to 24 kHz mono WAV (normalised for OmniVoice)
            await convert_to_mono_wav(download_path, converted_path)

            # 3. Validate audio duration
            if workflow == "clone":
                await self._validate_duration(converted_path, CLONE_MIN_SECONDS, CLONE_MAX_SECONDS)
                ref_text = CLONE_REFERENCE_TEXT
            else:
                await self._validate_duration(converted_path, NAME_MIN_SECONDS, NAME_MAX_SECONDS)
                ref_text = clean_display_name(self._resolve_display_name(message.author))

            display_name = self._resolve_display_name(message.author)
            spoken_name = clean_display_name(display_name)

            # 4. Extract speaker embedding tensor
            speaker_embedding = await self.tts.extract_speaker_embedding(converted_path, ref_text)

            # 5. Render the permanent name-prefix audio file
            name_audio_path = await self.tts.synthesize_name_prefix_to_file(
                user_id, spoken_name, speaker_embedding
            )

            # 6. Persist to database
            speaker_blob = self.tts.serialize_embedding(speaker_embedding)
            await self.db.upsert_registered_user(
                user_id=user_id,
                display_name=display_name,
                name_audio_path=str(name_audio_path.resolve()),
                speaker_embedding=speaker_blob,
            )

            # 7. Update in-memory cache instantly
            self.speaker_cache[user_id] = speaker_embedding
            self.pending_dm_workflows.pop(user_id, None)
            self.pending_display_names.pop(user_id, None)

            reply = CLONE_OK_DM if workflow == "clone" else NAME_REGISTRATION_OK_DM
            await self._try_dm(message.author, reply)
            logger.info(
                "User %s completed '%s' registration workflow (display_name=%r).",
                user_id,
                workflow,
                display_name,
            )

        except AudioFileError as exc:
            logger.warning("Invalid registration audio from user %s: %s", user_id, exc)
            await self._try_dm(message.author, str(exc))
        except SynthesisError as exc:
            logger.exception("OmniVoice processing failed for user %s.", user_id)
            await self._try_dm(message.author, f"ประมวลผลเสียงไม่สำเร็จครับ: {exc}")
        except sqlite3.Error:
            logger.exception("Database error during registration for user %s.", user_id)
            await self._try_dm(
                message.author, "บันทึกข้อมูลลงทะเบียนไม่สำเร็จครับ กรุณาลองใหม่อีกครั้ง"
            )
        except Exception:
            logger.exception("Unexpected registration error for user %s.", user_id)
            await self._try_dm(
                message.author, "เกิดข้อผิดพลาดระหว่างลงทะเบียนเสียงครับ กรุณาลองใหม่อีกครั้ง"
            )
        finally:
            download_path.unlink(missing_ok=True)
            converted_path.unlink(missing_ok=True)

    # ------------------------------------------------------------------
    # Event: on_voice_state_update
    # ------------------------------------------------------------------

    async def on_voice_state_update(
        self,
        member: discord.Member,
        before: discord.VoiceState,
        after: discord.VoiceState,
    ) -> None:
        """Handle voice channel join/leave events."""
        if self.user is None or member.guild.me is None:
            return

        bot_vc_state = member.guild.me.voice
        bot_channel = bot_vc_state.channel if bot_vc_state else None

        # ── Auto-disconnect scheduling ──────────────────────────────────
        if bot_channel is None:
            # Bot is not in voice – cancel any lingering disconnect task
            self.audio_queue.cancel_lonely_disconnect(member.guild.id)
        elif before.channel == bot_channel or after.channel == bot_channel:
            # Someone joined or left the bot's channel – re-evaluate loneliness
            self.audio_queue.schedule_lonely_disconnect(member.guild)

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
                await self._queue_welcome_greeting(member, bot_channel)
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

    async def _queue_welcome_greeting(
        self,
        member: discord.Member,
        voice_channel: discord.VoiceChannel | discord.StageChannel,
    ) -> None:
        """Synthesise and enqueue a welcome greeting for a user who just joined."""
        user_id = str(member.id)
        user = await self.db.get_user(user_id)

        if user is None or user.registration_status != 1 or user.speaker_embedding is None:
            return  # not registered → no greeting

        # Name-change check
        if member.display_name != user.registered_display_name:
            self.speaker_cache.pop(user_id, None)
            await self.db.deactivate_user(user_id)
            self._delete_file(user.name_audio_path)
            await self._try_dm(member, NAME_CHANGED_DM)
            return

        speaker_embedding = await self._get_cached_embedding(user)
        if speaker_embedding is None:
            return

        spoken_name = clean_display_name(user.registered_display_name)
        greeting_text = f"{spoken_name} เข้ามาในห้องแล้วจ้า"

        try:
            greeting_path = await self.tts.synthesize_message_to_file(
                user_id=user_id,
                text=greeting_text,
                speaker_embedding=speaker_embedding,
                ref_text=spoken_name,
            )
        except SynthesisError:
            logger.exception("Failed to synthesise welcome greeting for user %s.", user_id)
            return

        await self.audio_queue.enqueue(member.guild, voice_channel, greeting_path)

    # ------------------------------------------------------------------
    # Helpers: name audio rendering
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

    # ------------------------------------------------------------------
    # Helpers: channel & display-name resolution
    # ------------------------------------------------------------------

    async def _is_authorized_channel(self, message: discord.Message) -> bool:
        """Return True if the message is in the guild's bound channel (or if unbound)."""
        assert message.guild is not None
        settings = await self.db.get_guild_settings(str(message.guild.id))
        return (
            settings.bound_channel_id is None
            or settings.bound_channel_id == str(message.channel.id)
        )

    def _resolve_display_name(self, user: discord.User | discord.Member) -> str:
        """Return the best available display name for a user.

        Priority:
          1. A pending name stored when the DM workflow was triggered.
          2. The member's server nickname (resolved from shared guilds).
          3. The user's global display_name.
        """
        user_id = str(user.id)
        pending = self.pending_display_names.get(user_id)
        if pending:
            return pending

        for guild in self.guilds:
            member = guild.get_member(user.id)
            if member is not None:
                return member.display_name

        return user.display_name

    # ------------------------------------------------------------------
    # Helpers: audio attachment detection
    # ------------------------------------------------------------------

    def _first_audio_attachment(
        self, message: discord.Message
    ) -> discord.Attachment | None:
        """Return the first audio attachment in *message*, or None."""
        for attachment in message.attachments:
            suffix = Path(attachment.filename).suffix.lower()
            content_type = (attachment.content_type or "").lower()
            if suffix in SUPPORTED_AUDIO_EXTENSIONS or content_type.startswith("audio/"):
                return attachment
        return None

    # ------------------------------------------------------------------
    # Helpers: temp file paths
    # ------------------------------------------------------------------

    def _temp_download_path(self, user_id: int, filename: str) -> Path:
        suffix = Path(filename).suffix.lower()
        if suffix not in SUPPORTED_AUDIO_EXTENSIONS:
            suffix = ".audio"
        self.config.temp_dir.mkdir(parents=True, exist_ok=True)
        return self.config.temp_dir / f"upload_{user_id}_{time.time_ns()}{suffix}"

    def _temp_converted_path(self, user_id: int) -> Path:
        self.config.temp_dir.mkdir(parents=True, exist_ok=True)
        return self.config.temp_dir / f"reg_{user_id}_{time.time_ns()}.wav"

    # ------------------------------------------------------------------
    # Helpers: misc
    # ------------------------------------------------------------------

    async def _validate_duration(
        self, audio_path: Path, min_s: float, max_s: float
    ) -> None:
        duration = await probe_duration_seconds(audio_path)
        if duration < min_s or duration > max_s:
            raise AudioFileError(
                f"ไฟล์เสียงต้องมีความยาวประมาณ **{min_s:g}–{max_s:g} วินาที** ครับ "
                f"(ได้รับ: {duration:.1f} วินาที)"
            )

    def _delete_file(self, path: str | None) -> None:
        if not path:
            return
        try:
            Path(path).unlink(missing_ok=True)
        except OSError:
            logger.exception("Failed to delete file '%s'.", path)

    async def _try_dm(self, user: discord.User | discord.Member, content: str) -> bool:
        """Send a DM. Returns False silently if the user has DMs closed."""
        try:
            await user.send(content)
            return True
        except discord.Forbidden:
            logger.warning("Cannot DM user %s – DMs are disabled.", user)
        except discord.HTTPException:
            logger.exception("Failed to send DM to user %s.", user)
        return False

    # ------------------------------------------------------------------
    # Slash command registration
    # ------------------------------------------------------------------

    def _register_commands(self) -> None:

        # ── /join ──────────────────────────────────────────────────────
        @app_commands.command(name="join", description="เรียกบอทเข้าห้องเสียงของคุณ")
        async def join(interaction: discord.Interaction) -> None:
            if interaction.guild is None or not isinstance(interaction.user, discord.Member):
                await interaction.response.send_message(
                    "คำสั่งนี้ใช้ได้เฉพาะในเซิร์ฟเวอร์เท่านั้นครับ", ephemeral=True
                )
                return

            voice_state = interaction.user.voice
            if voice_state is None or voice_state.channel is None:
                await interaction.response.send_message(
                    "คุณต้องเข้าห้องเสียงก่อนแล้วค่อยใช้คำสั่งนี้ครับ", ephemeral=True
                )
                return

            await interaction.response.defer(ephemeral=True, thinking=True)
            try:
                await self.audio_queue.join(interaction.guild, voice_state.channel)
                await interaction.followup.send(
                    f"✅ เข้าห้อง {voice_state.channel.mention} แล้วครับ", ephemeral=True
                )
            except discord.DiscordException:
                logger.exception("Join command failed in guild %s.", interaction.guild.id)
                await interaction.followup.send(
                    "เข้าห้องเสียงไม่สำเร็จครับ กรุณาตรวจสอบสิทธิ์ Connect/Speak ของบอท",
                    ephemeral=True,
                )

        # ── /leave ─────────────────────────────────────────────────────
        @app_commands.command(name="leave", description="ให้บอทออกจากห้องเสียงและล้างคิวเสียง")
        async def leave(interaction: discord.Interaction) -> None:
            if interaction.guild is None:
                await interaction.response.send_message(
                    "คำสั่งนี้ใช้ได้เฉพาะในเซิร์ฟเวอร์เท่านั้นครับ", ephemeral=True
                )
                return
            await interaction.response.defer(ephemeral=True, thinking=True)
            await self.audio_queue.leave(interaction.guild)
            await interaction.followup.send(
                "✅ ออกจากห้องเสียงและล้างคิวเสียงแล้วครับ", ephemeral=True
            )

        # ── /clone ─────────────────────────────────────────────────────
        @app_commands.command(
            name="clone",
            description="โคลนเสียงของคุณ หรืออัปเดตเสียงใหม่ สำหรับระบบ TTS",
        )
        async def clone(interaction: discord.Interaction) -> None:
            user_id = str(interaction.user.id)
            if isinstance(interaction.user, discord.Member):
                self.pending_display_names[user_id] = interaction.user.display_name
            self.pending_dm_workflows[user_id] = "clone"

            dm_sent = await self._try_dm(interaction.user, CLONE_INSTRUCTION_DM)
            if dm_sent:
                await interaction.response.send_message(
                    "📩 ส่งขั้นตอนโคลนเสียงไปทาง DM แล้วครับ", ephemeral=True
                )
            else:
                await interaction.response.send_message(
                    "❌ ส่ง DM ไม่ได้ครับ กรุณาเปิด DM แล้วใช้ /clone อีกครั้ง",
                    ephemeral=True,
                )

        # ── /tts-toggle ────────────────────────────────────────────────
        @app_commands.command(
            name="tts-toggle",
            description="เปิด/ปิด การอ่านข้อความของคุณผ่านระบบ TTS",
        )
        async def tts_toggle(interaction: discord.Interaction) -> None:
            user_id = str(interaction.user.id)
            user = await self.db.get_user(user_id)

            if user is None or user.registration_status != 1:
                self.pending_dm_workflows[user_id] = "name"
                if isinstance(interaction.user, discord.Member):
                    self.pending_display_names[user_id] = interaction.user.display_name
                await self._try_dm(interaction.user, NAME_REGISTRATION_DM)
                await interaction.response.send_message(
                    "คุณยังไม่ได้ลงทะเบียนเสียงครับ ผมส่งวิธีลงทะเบียนไปทาง DM แล้ว",
                    ephemeral=True,
                )
                return

            new_value = await self.db.toggle_tts_enabled(user_id)
            status_text = "🔊 เปิด" if new_value == 1 else "🔇 ปิด"
            await interaction.response.send_message(
                f"{status_text} TTS สำหรับข้อความของคุณแล้วครับ", ephemeral=True
            )

        # ── /tts-bind ──────────────────────────────────────────────────
        @app_commands.command(
            name="tts-bind",
            description="[Admin] ผูก/ยกเลิกผูก TTS ให้ทำงานเฉพาะในช่องนี้",
        )
        @app_commands.checks.has_permissions(administrator=True)
        async def tts_bind(interaction: discord.Interaction) -> None:
            if interaction.guild is None or interaction.channel is None:
                await interaction.response.send_message(
                    "คำสั่งนี้ใช้ได้เฉพาะในเซิร์ฟเวอร์เท่านั้นครับ", ephemeral=True
                )
                return

            settings = await self.db.get_guild_settings(str(interaction.guild.id))
            if settings.bound_channel_id is None:
                await self.db.set_bound_channel(
                    str(interaction.guild.id), str(interaction.channel.id)
                )
                await interaction.response.send_message(
                    f"✅ เปิดใช้งาน TTS เฉพาะช่อง {interaction.channel.mention} แล้วครับ",
                    ephemeral=True,
                )
            else:
                await self.db.set_bound_channel(str(interaction.guild.id), None)
                await interaction.response.send_message(
                    "✅ ยกเลิกการผูกช่องแล้วครับ บอทจะอ่านข้อความจากทุกช่องที่เข้าถึงได้",
                    ephemeral=True,
                )

        # ── Global error handler for slash commands ─────────────────────
        @self.tree.error
        async def on_app_command_error(
            interaction: discord.Interaction,
            error: app_commands.AppCommandError,
        ) -> None:
            if isinstance(error, app_commands.MissingPermissions):
                message = "❌ คำสั่งนี้ต้องใช้สิทธิ์ **Administrator** ครับ"
            elif isinstance(error, app_commands.CommandOnCooldown):
                message = f"⏳ คำสั่งนี้ยังอยู่ใน Cooldown อีก {error.retry_after:.1f} วินาทีครับ"
            else:
                logger.exception("Application command error", exc_info=error)
                message = "เกิดข้อผิดพลาดระหว่างทำคำสั่งครับ กรุณาลองใหม่อีกครั้ง"

            try:
                if interaction.response.is_done():
                    await interaction.followup.send(message, ephemeral=True)
                else:
                    await interaction.response.send_message(message, ephemeral=True)
            except discord.HTTPException:
                logger.exception("Failed to send error response to interaction.")

        # Register all commands with the ApplicationCommandTree
        self.tree.add_command(join)
        self.tree.add_command(leave)
        self.tree.add_command(clone)
        self.tree.add_command(tts_toggle)
        self.tree.add_command(tts_bind)
