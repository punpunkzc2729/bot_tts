"""
commands/tts_cmds.py
~~~~~~~~~~~~~~~~~~~~
TTS-management slash commands:

  - /clone       : trigger the DM voice-clone workflow.
  - /tts-toggle  : enable/disable reading your own messages.
  - /tts-bind    : [Admin] bind/unbind TTS to the current text channel.

Also installs the Cog-level application-command error handler that maps
permission / cooldown errors to Thai messages.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import discord
from discord import app_commands
from discord.ext import commands

from ..constants import (
    CLONE_INSTRUCTION_DM,
    NAME_REGISTRATION_DM,
)

if TYPE_CHECKING:
    from ..bot import ThaiTTSBot

logger = logging.getLogger(__name__)


class TTSCommandsCog(commands.Cog):
    """Slash commands for managing TTS registration and playback scope."""

    def __init__(self, bot: "ThaiTTSBot") -> None:
        self.bot = bot

    # ------------------------------------------------------------------
    # /clone
    # ------------------------------------------------------------------

    @app_commands.command(
        name="clone",
        description="โคลนเสียงของคุณ หรืออัปเดตเสียงใหม่ สำหรับระบบ TTS",
    )
    async def clone(self, interaction: discord.Interaction) -> None:
        user_id = str(interaction.user.id)
        if isinstance(interaction.user, discord.Member):
            self.bot.pending_display_names[user_id] = interaction.user.display_name
        self.bot.pending_dm_workflows[user_id] = "clone"

        dm_sent = await self.bot._try_dm(interaction.user, CLONE_INSTRUCTION_DM)
        if dm_sent:
            await interaction.response.send_message(
                "📩 ส่งขั้นตอนโคลนเสียงไปทาง DM แล้วครับ", ephemeral=True
            )
        else:
            await interaction.response.send_message(
                "❌ ส่ง DM ไม่ได้ครับ กรุณาเปิด DM แล้วใช้ /clone อีกครั้ง",
                ephemeral=True,
            )

    # ------------------------------------------------------------------
    # /tts-toggle
    # ------------------------------------------------------------------

    @app_commands.command(
        name="tts-toggle",
        description="เปิด/ปิด การอ่านข้อความของคุณผ่านระบบ TTS",
    )
    async def tts_toggle(self, interaction: discord.Interaction) -> None:
        user_id = str(interaction.user.id)
        user = await self.bot.db.get_user(user_id)

        if user is None or user.registration_status != 1:
            self.bot.pending_dm_workflows[user_id] = "name"
            if isinstance(interaction.user, discord.Member):
                self.bot.pending_display_names[user_id] = interaction.user.display_name
            await self.bot._try_dm(interaction.user, NAME_REGISTRATION_DM)
            await interaction.response.send_message(
                "คุณยังไม่ได้ลงทะเบียนเสียงครับ ผมส่งวิธีลงทะเบียนไปทาง DM แล้ว",
                ephemeral=True,
            )
            return

        new_value = await self.bot.db.toggle_tts_enabled(user_id)
        status_text = "🔊 เปิด" if new_value == 1 else "🔇 ปิด"
        await interaction.response.send_message(
            f"{status_text} TTS สำหรับข้อความของคุณแล้วครับ", ephemeral=True
        )

    # ------------------------------------------------------------------
    # /tts-bind  (Admin only)
    # ------------------------------------------------------------------

    @app_commands.command(
        name="tts-bind",
        description="[Admin] ผูก/ยกเลิกผูก TTS ให้ทำงานเฉพาะในช่องนี้",
    )
    @app_commands.checks.has_permissions(administrator=True)
    async def tts_bind(self, interaction: discord.Interaction) -> None:
        if interaction.guild is None or interaction.channel is None:
            await interaction.response.send_message(
                "คำสั่งนี้ใช้ได้เฉพาะในเซิร์ฟเวอร์เท่านั้นครับ", ephemeral=True
            )
            return

        settings = await self.bot.db.get_guild_settings(str(interaction.guild.id))
        if settings.bound_channel_id is None:
            await self.bot.db.set_bound_channel(
                str(interaction.guild.id), str(interaction.channel.id)
            )
            await interaction.response.send_message(
                f"✅ เปิดใช้งาน TTS เฉพาะช่อง {interaction.channel.mention} แล้วครับ",
                ephemeral=True,
            )
        else:
            await self.bot.db.set_bound_channel(str(interaction.guild.id), None)
            await interaction.response.send_message(
                "✅ ยกเลิกการผูกช่องแล้วครับ บอทจะอ่านข้อความจากทุกช่องที่เข้าถึงได้",
                ephemeral=True,
            )

    # ------------------------------------------------------------------
    # Cog-level error handler
    # ------------------------------------------------------------------

    async def cog_app_command_error(
        self,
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
