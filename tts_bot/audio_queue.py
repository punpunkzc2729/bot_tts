"""
audio_queue.py
~~~~~~~~~~~~~~
Per-guild sequential audio playback queue backed by asyncio.Queue.

Design:
  - One GuildAudioState object per guild (created lazily).
  - One persistent "worker" task per guild drains the queue and plays clips
    sequentially via discord.FFmpegPCMAudio.
  - Auto-disconnect if the bot is left alone for AUTO_DISCONNECT_SECONDS.
  - All public methods are safe to call from any coroutine.
"""

from __future__ import annotations

import asyncio
import logging
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Union

import discord

logger = logging.getLogger(__name__)

VoiceLikeChannel = Union[discord.VoiceChannel, discord.StageChannel]

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class AudioJob:
    """A single audio file waiting to be played in a voice channel."""

    guild: discord.Guild
    voice_channel: VoiceLikeChannel
    audio_path: Path
    # Paths deleted AFTER playback (e.g. intermediate temp files)
    cleanup_paths: tuple[Path, ...] = ()


@dataclass(slots=True)
class GuildAudioState:
    """Mutable per-guild playback state."""

    queue: asyncio.Queue[AudioJob] = field(default_factory=asyncio.Queue)
    worker: asyncio.Task[None] | None = None
    lonely_disconnect_task: asyncio.Task[None] | None = None
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


# ---------------------------------------------------------------------------
# Queue manager
# ---------------------------------------------------------------------------


class AudioQueueManager:
    """Manages per-guild TTS audio queues and automatic disconnect logic."""

    def __init__(self, auto_disconnect_seconds: int = 180) -> None:
        self.auto_disconnect_seconds = auto_disconnect_seconds
        self._states: dict[int, GuildAudioState] = {}

    # ------------------------------------------------------------------
    # Public control API
    # ------------------------------------------------------------------

    async def enqueue(
        self,
        guild: discord.Guild,
        voice_channel: VoiceLikeChannel,
        audio_path: Path,
        cleanup_paths: tuple[Path, ...] = (),
    ) -> None:
        """Add an audio job to the guild's playback queue and start the worker."""
        state = self._state_for(guild.id)
        await state.queue.put(
            AudioJob(
                guild=guild,
                voice_channel=voice_channel,
                audio_path=audio_path,
                cleanup_paths=cleanup_paths,
            )
        )
        # A new item means the bot is active – cancel any pending lonely-disconnect
        self.cancel_lonely_disconnect(guild.id)

        async with state.lock:
            if state.worker is None or state.worker.done():
                state.worker = asyncio.create_task(
                    self._worker(state),
                    name=f"tts-audio-worker-{guild.id}",
                )

    async def join(self, guild: discord.Guild, voice_channel: VoiceLikeChannel) -> discord.VoiceClient:
        """Connect or move to *voice_channel* and return the VoiceClient."""
        self.cancel_lonely_disconnect(guild.id)
        return await self._ensure_voice_client(guild, voice_channel)

    async def leave(self, guild: discord.Guild) -> None:
        """Stop playback, clear queue, and disconnect from voice."""
        state = self._states.get(guild.id)
        if state is not None:
            self.cancel_lonely_disconnect(guild.id)
            await self._drain_queue(state)
            if state.worker is not None and not state.worker.done():
                state.worker.cancel()
                with suppress(asyncio.CancelledError):
                    await state.worker

        vc = guild.voice_client
        if vc is not None:
            if vc.is_playing() or vc.is_paused():
                vc.stop()
            if vc.is_connected():
                await vc.disconnect(force=True)

    # ------------------------------------------------------------------
    # Lonely-disconnect logic
    # ------------------------------------------------------------------

    def schedule_lonely_disconnect(self, guild: discord.Guild) -> None:
        """Schedule auto-disconnect if the bot is now alone in its channel."""
        vc = guild.voice_client
        if vc is None or not vc.is_connected() or vc.channel is None:
            return
        if not self._is_lonely(vc.channel):
            self.cancel_lonely_disconnect(guild.id)
            return

        state = self._state_for(guild.id)
        # Don't create a second task if one is already running
        if state.lonely_disconnect_task is not None and not state.lonely_disconnect_task.done():
            return

        state.lonely_disconnect_task = asyncio.create_task(
            self._lonely_disconnect_after_delay(guild),
            name=f"tts-lonely-disconnect-{guild.id}",
        )
        logger.info(
            "Scheduled lonely-disconnect for guild %s in %s s.",
            guild.id,
            self.auto_disconnect_seconds,
        )

    def cancel_lonely_disconnect(self, guild_id: int) -> None:
        """Cancel a pending lonely-disconnect for *guild_id* (if any)."""
        state = self._states.get(guild_id)
        if state is None or state.lonely_disconnect_task is None:
            return
        current = asyncio.current_task()
        if state.lonely_disconnect_task is not current and not state.lonely_disconnect_task.done():
            state.lonely_disconnect_task.cancel()
        state.lonely_disconnect_task = None

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _state_for(self, guild_id: int) -> GuildAudioState:
        return self._states.setdefault(guild_id, GuildAudioState())

    def _is_lonely(self, channel: discord.abc.Connectable) -> bool:
        """Return True if there are no non-bot members in *channel*."""
        members = getattr(channel, "members", [])
        return not any(not m.bot for m in members)

    async def _drain_queue(self, state: GuildAudioState) -> None:
        """Remove and clean up all pending jobs from the queue."""
        while True:
            try:
                job = state.queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            self._cleanup_job(job)
            state.queue.task_done()

    async def _lonely_disconnect_after_delay(self, guild: discord.Guild) -> None:
        try:
            await asyncio.sleep(self.auto_disconnect_seconds)
            vc = guild.voice_client
            if vc is None or vc.channel is None:
                return
            if self._is_lonely(vc.channel):
                logger.info(
                    "Auto-disconnecting from guild %s – bot left alone.", guild.id
                )
                await self.leave(guild)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Error during auto-disconnect in guild %s.", guild.id)

    # ------------------------------------------------------------------
    # Worker
    # ------------------------------------------------------------------

    async def _worker(self, state: GuildAudioState) -> None:
        """Drain the queue, playing each job sequentially."""
        while True:
            job = await state.queue.get()
            try:
                vc = await self._ensure_voice_client(job.guild, job.voice_channel)
                await self._play_file(vc, job.audio_path)

                # Delete extra intermediate files (e.g. raw message audio when
                # we enqueued the stitched version separately)
                for path in job.cleanup_paths:
                    path.unlink(missing_ok=True)

                # Re-evaluate lonely state after each clip
                if vc.channel is not None and self._is_lonely(vc.channel):
                    self.schedule_lonely_disconnect(job.guild)

            except asyncio.CancelledError:
                self._cleanup_job(job)
                raise
            except Exception:
                logger.exception(
                    "Failed to play TTS audio in guild %s (file: %s).",
                    job.guild.id,
                    job.audio_path,
                )
                self._cleanup_job(job)
            finally:
                state.queue.task_done()

    async def _ensure_voice_client(
        self,
        guild: discord.Guild,
        target_channel: VoiceLikeChannel,
    ) -> discord.VoiceClient:
        """Return an active VoiceClient, connecting or moving as needed."""
        vc = guild.voice_client

        if vc is not None and vc.is_connected():
            # Move to the target channel if we're in a different one
            if vc.channel is not None and vc.channel.id != target_channel.id:
                await vc.move_to(target_channel)
            return vc  # type: ignore[return-value]

        try:
            return await target_channel.connect(self_deaf=True)  # type: ignore[return-value]
        except discord.ClientException:
            # Race condition: another coroutine connected first
            vc = guild.voice_client
            if vc is not None and vc.is_connected():
                return vc  # type: ignore[return-value]
            raise

    async def _play_file(self, vc: discord.VoiceClient, audio_path: Path) -> None:
        """Stream *audio_path* through FFmpeg and wait until it finishes.

        The audio_path file is deleted immediately after playback completes
        or if playback fails.
        """
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        # Wait for any currently-playing audio to finish
        while vc.is_playing() or vc.is_paused():
            await asyncio.sleep(0.05)

        loop = asyncio.get_running_loop()
        playback_done: asyncio.Future[None] = loop.create_future()

        def after_play(error: Exception | None) -> None:
            if playback_done.cancelled() or playback_done.done():
                return
            if error is not None:
                loop.call_soon_threadsafe(playback_done.set_exception, error)
            else:
                loop.call_soon_threadsafe(playback_done.set_result, None)

        source = discord.FFmpegPCMAudio(
            str(audio_path),
            before_options="-nostdin",
            options="-vn",
        )
        try:
            vc.play(source, after=after_play)
            await playback_done
        finally:
            source.cleanup()
            audio_path.unlink(missing_ok=True)

    def _cleanup_job(self, job: AudioJob) -> None:
        """Delete all files associated with a job (used when job is discarded)."""
        job.audio_path.unlink(missing_ok=True)
        for path in job.cleanup_paths:
            path.unlink(missing_ok=True)
