"""
config.py
~~~~~~~~~
Loads all bot configuration from environment variables (populated via .env).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


# ---------------------------------------------------------------------------
# Helper: typed env-var readers
# ---------------------------------------------------------------------------


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    try:
        return float(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a float, got {value!r}") from exc


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {value!r}") from exc


# ---------------------------------------------------------------------------
# Config dataclass
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BotConfig:
    discord_token: str

    # OmniVoice / PyTorch
    omnivoice_model_path: str
    omnivoice_device: str       # "cuda" | "cpu"
    omnivoice_speed: float
    omnivoice_temperature: float
    omnivoice_top_p: float

    # Filesystem layout
    database_path: Path         # e.g. data/database.db
    temp_dir: Path              # e.g. data/storage/temp
    name_storage_dir: Path      # e.g. data/storage/names

    # Behaviour
    max_tts_chars: int
    max_registration_bytes: int
    auto_disconnect_seconds: int

    # Bot internals
    command_prefix: str
    test_guild_id: int | None

    # ---------------------------------------------------------------------------
    # Derived helpers
    # ---------------------------------------------------------------------------

    @property
    def omnivoice_dtype(self) -> str:
        """Return the torch dtype string appropriate for the selected device."""
        return "float16" if self.omnivoice_device.startswith("cuda") else "float32"

    # ---------------------------------------------------------------------------
    # Factory
    # ---------------------------------------------------------------------------

    @classmethod
    def from_env(cls) -> "BotConfig":
        token = os.getenv("DISCORD_TOKEN", "").strip()
        if not token:
            raise RuntimeError(
                "DISCORD_TOKEN is required. Set it in your .env file or process environment."
            )

        device = os.getenv("OMNIVOICE_DEVICE", "cuda").strip().lower() or "cuda"
        if device not in {"cuda", "cpu"}:
            raise ValueError("OMNIVOICE_DEVICE must be either 'cuda' or 'cpu'.")

        test_guild_raw = os.getenv("DISCORD_TEST_GUILD_ID", "").strip()
        test_guild_id = int(test_guild_raw) if test_guild_raw else None

        # Paths – expand ~ and normalise separators
        database_path = Path(
            os.getenv("DATABASE_PATH", "data/database.db")
        ).expanduser()

        # temp_dir and name_storage_dir must NOT overlap to avoid accidental deletion
        temp_dir = Path(
            os.getenv("TEMP_DIR", "data/storage/temp")
        ).expanduser()

        name_storage_dir = Path(
            os.getenv("NAME_STORAGE_DIR", "data/storage/names")
        ).expanduser()

        return cls(
            discord_token=token,
            omnivoice_model_path=(
                os.getenv("OMNIVOICE_MODEL_PATH", "k2-fsa/OmniVoice").strip()
                or "k2-fsa/OmniVoice"
            ),
            omnivoice_device=device,
            omnivoice_speed=_env_float("OMNIVOICE_SPEED", 1.0),
            omnivoice_temperature=_env_float("OMNIVOICE_TEMPERATURE", 0.7),
            omnivoice_top_p=_env_float("OMNIVOICE_TOP_P", 0.9),
            database_path=database_path,
            temp_dir=temp_dir,
            name_storage_dir=name_storage_dir,
            max_tts_chars=_env_int("MAX_TTS_CHARS", 350),
            max_registration_bytes=_env_int("MAX_REGISTRATION_BYTES", 15 * 1024 * 1024),
            auto_disconnect_seconds=_env_int("AUTO_DISCONNECT_SECONDS", 180),
            command_prefix=os.getenv("COMMAND_PREFIX", "!"),
            test_guild_id=test_guild_id,
        )
