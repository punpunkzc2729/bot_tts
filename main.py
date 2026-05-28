"""
main.py
~~~~~~~
Entry point for the Thai Discord TTS Bot.

Usage:
    python main.py

All configuration is read from the .env file (or from process environment
variables if running in a container / systemd service).
"""

from __future__ import annotations

import logging
import sys

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None  # type: ignore[assignment]

from tts_bot.bot import ThaiTTSBot
from tts_bot.config import BotConfig


def configure_logging() -> None:
    """Set up root logger with a timestamp + level + module format."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)-30s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    # Silence noisy third-party loggers
    logging.getLogger("discord").setLevel(logging.WARNING)
    logging.getLogger("discord.http").setLevel(logging.WARNING)
    logging.getLogger("discord.gateway").setLevel(logging.WARNING)


def main() -> None:
    configure_logging()

    if load_dotenv is not None:
        load_dotenv(override=False)  # don't overwrite already-set env vars
        logging.getLogger(__name__).info("Loaded environment variables from .env file.")
    else:
        logging.getLogger(__name__).warning(
            "python-dotenv is not installed; reading config from process environment only."
        )

    try:
        config = BotConfig.from_env()
    except (RuntimeError, ValueError) as exc:
        logging.getLogger(__name__).critical("Configuration error: %s", exc)
        sys.exit(1)

    bot = ThaiTTSBot(config)
    bot.run(config.discord_token, log_handler=None)  # we configure logging ourselves


if __name__ == "__main__":
    main()
