"""
commands/voice_cmds.py
~~~~~~~~~~~~~~~~~~~~~~
Voice-channel slash commands: /join and /leave.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import discord
from discord import app_commands
from discord.ext import commands

if TYPE_CHECKING:
    from ..bot import ThaiTTSBot

logger = logging.getLogger(__name__)


class VoiceCommandsCog(commands.Cog):
    """Slash commands for moving the bot in / out of a voice channel."""

    def __init__(self, bot: "ThaiTTSBot") -> None:
        self.bot = bot

    # ------------------------------------------------------------------
    # /join
    # ------------------------------------------------------------------

    @app_commands.command(name="join", description="เรียกบอทเข้าห้องเสียงของคุณ")
    async def join(self, interaction: discord.Interaction) -> None:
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
            await self.bot.audio_queue.join(interaction.guild, voice_state.channel)
            await interaction.followup.send(
                f"✅ เข้าห้อง {voice_state.channel.mention} แล้วครับ", ephemeral=True
            )
        except discord.DiscordException:
            logger.exception("Join command failed in guild %s.", interaction.guild.id)
            await interaction.followup.send(
                "เข้าห้องเสียงไม่สำเร็จครับ กรุณาตรวจสอบสิทธิ์ Connect/Speak ของบอท",
                ephemeral=True,
            )

    # ------------------------------------------------------------------
    # /leave
    # ------------------------------------------------------------------

    @app_commands.command(
        name="leave", description="ให้บอทออกจากห้องเสียงและล้างคิวเสียง"
    )
    async def leave(self, interaction: discord.Interaction) -> None:
        if interaction.guild is None:
            await interaction.response.send_message(
                "คำสั่งนี้ใช้ได้เฉพาะในเซิร์ฟเวอร์เท่านั้นครับ", ephemeral=True
            )
            return
        await interaction.response.defer(ephemeral=True, thinking=True)
        await self.bot.audio_queue.leave(interaction.guild)
        await interaction.followup.send(
            "✅ ออกจากห้องเสียงและล้างคิวเสียงแล้วครับ", ephemeral=True
        )
