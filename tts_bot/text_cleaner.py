"""
text_cleaner.py
~~~~~~~~~~~~~~~
Cleans Discord message text before sending to OmniVoice TTS.

Pipeline:
  1. Map emotion keywords/emojis → inline OmniVoice emotion tokens.
  2. Strip URLs, Markdown, code blocks, mentions, custom emojis.
  3. Collapse excessive whitespace and truncate to max_chars.
"""

from __future__ import annotations

import re
import unicodedata

# ---------------------------------------------------------------------------
# Compiled patterns
# ---------------------------------------------------------------------------

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
MARKDOWN_LINK_RE = re.compile(r"\[([^\]]+)\]\((?:[^)]+)\)")
DISCORD_CUSTOM_EMOJI_RE = re.compile(r"<a?:[A-Za-z0-9_]+:\d+>")
DISCORD_MENTION_RE = re.compile(r"<(?:@!?|@&|#)\d+>")
CODE_BLOCK_RE = re.compile(r"```.*?```", re.DOTALL)
INLINE_CODE_RE = re.compile(r"`([^`]*)`")

# "555" – must be standalone (not part of a larger number)
LAUGHTER_555_RE = re.compile(r"(?<!\d)5{3,}\+?(?!\d)")

# Repetitive-character noise reduction: 4+ repetitions → 3
REPEATED_CHAR_RE = re.compile(r"([^\W\d_])\1{3,}", re.UNICODE)

# Markdown formatting characters to strip
MARKDOWN_CHARS = str.maketrans("", "", "*_~>|#")

# ---------------------------------------------------------------------------
# Emotion-mapping configuration
# ---------------------------------------------------------------------------

# Each entry: (trigger_patterns, token)
# Triggers are checked IN ORDER; once a trigger matches the token is inserted
# inline at the position of the keyword (replaced in text).
_EMOTION_MAP: list[tuple[list[str], str]] = [
    # Laughter
    (["ฮ่าๆ", "😂"], "[laughter]"),
    # Angry
    (["😡", "[โกรธ]"], "[angry]"),
    # Sigh / sad
    (["😮\u200d💨", "เฮ้อ", "😮💨"], "[sigh]"),
    (["[เศร้า]"], "[sad]"),
    # Surprise
    (["😮", "ตกใจ", "[ตกใจ]"], "[surprise-ah]"),
]

# Flat set of all trigger strings for final cleanup pass
_ALL_TRIGGERS: set[str] = {t for triggers, _ in _EMOTION_MAP for t in triggers}


def _apply_emotion_tokens(text: str) -> str:
    """Replace emotion trigger strings with OmniVoice inline emotion tokens."""
    for triggers, token in _EMOTION_MAP:
        for trigger in triggers:
            if trigger in text:
                text = text.replace(trigger, f" {token} ")
    return text


def _strip_symbol_emoji(text: str) -> str:
    """Remove Unicode symbol/other-format emoji characters that were not mapped."""
    output: list[str] = []
    for char in text:
        cat = unicodedata.category(char)
        # So = Symbol, other  |  Sk = Symbol, modifier
        # Also strip Variation Selectors (Mn class, code points 0xFE00-0xFE0F)
        if cat in {"So", "Sk"}:
            continue
        cp = ord(char)
        if 0xFE00 <= cp <= 0xFE0F:  # variation selectors
            continue
        output.append(char)
    return "".join(output)


def _strip_laughter_555(text: str) -> str:
    """Replace '555…' laughter sequences (already mapped) with a space."""
    return LAUGHTER_555_RE.sub(" ", text)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def clean_message_text(text: str, max_chars: int = 350) -> str:
    """Full cleaning pipeline for a Discord chat message.

    Returns a string suitable for passing to OmniVoice, potentially prefixed
    with inline emotion tokens, or an empty string if nothing useful remains.
    """
    # 1. Apply emotion token mapping (inline replacement)
    text = _apply_emotion_tokens(text)

    # 2. Remove code blocks first (they may contain misleading patterns)
    text = CODE_BLOCK_RE.sub(" ", text)
    text = INLINE_CODE_RE.sub(r"\1", text)

    # 3. Unwrap Markdown links → keep anchor text
    text = MARKDOWN_LINK_RE.sub(r"\1", text)

    # 4. Remove URLs entirely
    text = URL_RE.sub(" ", text)

    # 5. Remove Discord custom emojis and mentions
    text = DISCORD_CUSTOM_EMOJI_RE.sub(" ", text)
    text = DISCORD_MENTION_RE.sub(" ", text)

    # 6. Remove raw "555" laughter (already replaced above with token if matched,
    #    but standalone digits that weren't caught need cleanup)
    text = _strip_laughter_555(text)

    # 7. Strip Markdown formatting characters
    text = text.translate(MARKDOWN_CHARS)

    # 8. Strip unmapped symbol emojis
    text = _strip_symbol_emoji(text)

    # 9. Collapse repeated characters (aaaaa → aaa)
    text = REPEATED_CHAR_RE.sub(r"\1\1\1", text)

    # 10. Normalise whitespace
    text = re.sub(r"[ \t\r\f\v]+", " ", text)  # collapse horizontal whitespace
    text = re.sub(r"\n{3,}", "\n\n", text)       # limit newlines
    text = re.sub(r" *\n *", " ", text)           # newlines → space for TTS
    text = text.strip()

    # 11. Truncate
    if max_chars > 0 and len(text) > max_chars:
        text = text[:max_chars].rstrip()

    return text


def clean_display_name(display_name: str) -> str:
    """Clean a Discord display name for use in spoken TTS prefixes."""
    cleaned = URL_RE.sub(" ", display_name)
    cleaned = DISCORD_CUSTOM_EMOJI_RE.sub(" ", cleaned)
    cleaned = cleaned.translate(MARKDOWN_CHARS)
    cleaned = _strip_symbol_emoji(cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned or "ผู้ใช้"
