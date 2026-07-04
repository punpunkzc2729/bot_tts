"""
workflows package
~~~~~~~~~~~~~~~~~
High-level bot workflows, grouped by the kind of Discord event they handle.

  - guild_messages:    chat TTS playback in a guild text channel.
  - dm_registration:   DM-based name registration & voice-clone flows.
  - voice_events:      welcome greetings + lonely-disconnect wiring.

Each module exposes free functions that receive the bot instance and the
relevant Discord object; the bot.py facade just routes events to them.
"""

from __future__ import annotations
