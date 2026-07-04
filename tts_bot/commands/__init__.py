"""
commands package
~~~~~~~~~~~~~~~~
Slash-command Cogs, grouped by concern:

  - voice_cmds: /join, /leave   (voice channel plumbing)
  - tts_cmds:   /clone, /tts-toggle, /tts-bind (+ global error handler)

Each Cog keeps a reference to the bot so it can reach the shared services
(db, tts, audio_queue, speaker_cache, …) without re-implementing them.
"""

from __future__ import annotations
