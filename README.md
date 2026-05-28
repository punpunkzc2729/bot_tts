# Thai Discord TTS Bot 🎙️

A production-ready **voice-cloning TTS bot** for Discord servers, built with `discord.py` v2.x and the [OmniVoice](https://github.com/k2-fsa/OmniVoice) model running locally on CUDA — **no external paid APIs required**.

---

## ✨ Features

| Feature | Description |
|---|---|
| **Voice Cloning** | Each user's messages are read in their own cloned voice via OmniVoice |
| **Thai Language** | Native Thai TTS with proper emotion token support |
| **Emotion Detection** | Maps emojis and Thai keywords to OmniVoice emotion tokens (`[laughter]`, `[angry]`, `[sigh]`, `[surprise-ah]`) |
| **Name Pre-rendering** | Pre-renders a permanent `"{name} พูดว่า:"` prefix audio file per user |
| **Audio Stitching** | Seamlessly stitches name prefix + message audio before playback |
| **Welcome Greetings** | Greets users in their own voice when they join the voice channel |
| **Name-Change Detection** | Detects Discord nickname changes and prompts re-registration |
| **Persistent DB** | SQLite3 with `CREATE TABLE IF NOT EXISTS` — data is never lost on restart |
| **In-Memory Cache** | Speaker embeddings loaded to RAM on startup for zero-latency synthesis |
| **Auto-Disconnect** | Leaves the voice channel after 3 minutes of being alone |
| **Slash Commands** | `/join`, `/leave`, `/clone`, `/tts-toggle`, `/tts-bind` |

---

## 📋 Requirements

- Python 3.10+
- **FFmpeg** (must be on your `PATH`)
- **NVIDIA GPU** with CUDA (for OmniVoice inference)
- PyTorch (CUDA build — installed separately, see below)

---

## 🚀 Setup

### 1. Clone / download the project

```
git clone <your-repo-url>
cd Bot_tts
```

### 2. Install PyTorch (CUDA)

Visit https://pytorch.org/get-started/locally/ to find the exact command for your CUDA version.  
Example for **CUDA 12.1**:

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### 3. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 4. Install FFmpeg

- **Windows**: Download from https://ffmpeg.org/download.html and add `bin/` to your PATH.
- **Linux**: `sudo apt install ffmpeg`
- **macOS**: `brew install ffmpeg`

### 5. Configure the bot

Copy `.env.example` to `.env` and fill in your Discord bot token:

```bash
cp .env.example .env
```

Edit `.env`:

```env
DISCORD_TOKEN=your-actual-discord-bot-token-here
OMNIVOICE_DEVICE=cuda   # or cpu if no GPU
```

### 6. Discord Developer Portal settings

In the [Discord Developer Portal](https://discord.com/developers/applications), enable these **Privileged Intents**:
- ✅ **Server Members Intent**
- ✅ **Message Content Intent**

And add these **Bot Permissions** when generating the invite URL:
- Connect, Speak, Use Voice Activity
- Read Messages, Send Messages
- Send Messages in Threads (optional)

### 7. Run the bot

```bash
python main.py
```

---

## 📁 File Structure

```
Bot_tts/
├── main.py                  # Entry point
├── .env                     # Your config (never commit this!)
├── .env.example             # Config template
├── requirements.txt
├── data/
│   ├── database.db          # SQLite3 database (auto-created)
│   └── storage/
│       ├── names/           # Permanent per-user name prefix audio files
│       └── temp/            # Temporary synthesis files (auto-cleaned)
└── tts_bot/
    ├── __init__.py
    ├── bot.py               # Main Bot class + event handlers + slash commands
    ├── config.py            # .env → BotConfig dataclass
    ├── database.py          # SQLite3 async-safe DB layer
    ├── omnivoice_tts.py     # OmniVoice TTS + embedding + stitching
    ├── audio_queue.py       # Per-guild sequential playback queue
    ├── audio_files.py       # FFmpeg conversion + duration probing
    └── text_cleaner.py      # Message cleaning + emotion token injection
```

---

## 🎮 Slash Commands

| Command | Permission | Description |
|---|---|---|
| `/join` | Everyone | Bot joins your current voice channel |
| `/leave` | Everyone | Bot leaves and clears the audio queue |
| `/clone` | Everyone | Register or refresh your voice clone |
| `/tts-toggle` | Everyone | Toggle your personal TTS on/off |
| `/tts-bind` | **Admin** | Bind/unbind TTS to the current text channel |

---

## 🔄 User Workflow

```
1. User types in a guild text channel
   └─► Bot detects no registration → DMs: "Send a 1–6s voice clip of your name"

2. User sends name voice clip in DM
   └─► Bot extracts speaker embedding
   └─► Synthesises "[Name] พูดว่า:" audio → saves permanently
   └─► Saves embedding as BLOB to SQLite
   └─► Status = 1 (active)

3. (Optional) User runs /clone
   └─► Bot DMs the reference sentence
   └─► User sends a 5–60s voice clip
   └─► Bot re-extracts embedding with better reference text
   └─► Re-renders name audio with new voice
   └─► Updates DB + cache

4. User types a message
   └─► Bot cleans text + injects emotion tokens
   └─► Synthesises message audio (temp file)
   └─► Stitches: [name_prefix.wav] + [80ms silence] + [message.wav]
   └─► Queues stitched audio for playback
   └─► Deletes temp files after playing

5. Registered user joins bot's voice channel
   └─► Bot synthesises: "[Name] เข้ามาในห้องแล้วจ้า"
   └─► Plays greeting directly from the queue
```

---

## 🎭 Emotion Token Mapping

| Input | OmniVoice Token |
|---|---|
| `555`, `ฮ่าๆ`, `😂` | `[laughter]` |
| `😡`, `[โกรธ]` | `[angry]` |
| `😮💨`, `เฮ้อ` | `[sigh]` |
| `[เศร้า]` | `[sad]` |
| `😮`, `ตกใจ`, `[ตกใจ]` | `[surprise-ah]` |

---

## ⚙️ Environment Variables

| Variable | Default | Description |
|---|---|---|
| `DISCORD_TOKEN` | *(required)* | Your Discord bot token |
| `OMNIVOICE_MODEL_PATH` | `k2-fsa/OmniVoice` | HuggingFace model ID or local path |
| `OMNIVOICE_DEVICE` | `cuda` | `cuda` or `cpu` |
| `OMNIVOICE_SPEED` | `1.0` | Speech speed multiplier |
| `OMNIVOICE_TEMPERATURE` | `0.7` | Generation temperature |
| `OMNIVOICE_TOP_P` | `0.9` | Top-p sampling parameter |
| `DATABASE_PATH` | `data/database.db` | SQLite3 file path |
| `TEMP_DIR` | `data/storage/temp` | Temporary audio file directory |
| `NAME_STORAGE_DIR` | `data/storage/names` | Permanent name audio file directory |
| `MAX_TTS_CHARS` | `350` | Max characters per TTS message |
| `MAX_REGISTRATION_BYTES` | `15728640` | Max upload size (15 MB) |
| `AUTO_DISCONNECT_SECONDS` | `180` | Seconds alone before auto-disconnect |
| `DISCORD_TEST_GUILD_ID` | *(unset)* | Guild ID for instant slash command sync during dev |
