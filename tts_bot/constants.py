"""
constants.py
~~~~~~~~~~~~
Static DM / notification strings (Thai), reference texts and numeric
thresholds used across the bot's workflows.

Centralising these here keeps the workflow modules focused on control flow
and makes it easy to tweak wording / limits in one place.
"""

from __future__ import annotations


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
# Numeric thresholds
# ---------------------------------------------------------------------------

NAME_MIN_SECONDS = 1.0
NAME_MAX_SECONDS = 6.0
CLONE_MIN_SECONDS = 5.0
CLONE_MAX_SECONDS = 60.0


# ---------------------------------------------------------------------------
# Supported audio attachment extensions
# ---------------------------------------------------------------------------

SUPPORTED_AUDIO_EXTENSIONS = {
    ".mp3", ".wav", ".m4a", ".ogg", ".oga", ".opus",
    ".webm", ".flac", ".aac", ".wma",
}
