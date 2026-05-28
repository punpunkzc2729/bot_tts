"""
omnivoice_tts.py
~~~~~~~~~~~~~~~~
Async-safe wrapper around the OmniVoice TTS model.

All heavy (blocking) work is dispatched to a thread executor via
asyncio.to_thread so the Discord event loop is never blocked.

A single asyncio.Lock serialises model calls to avoid concurrent CUDA
memory pressure; OmniVoice is not re-entrant safe across threads.
"""

from __future__ import annotations

import asyncio
import io
import logging
import time
from pathlib import Path
from typing import Any

from .config import BotConfig

logger = logging.getLogger(__name__)


class SynthesisError(RuntimeError):
    """Raised when OmniVoice cannot extract or synthesise audio."""


class OmniVoiceTTSService:
    """Thread-safe, async-safe OmniVoice TTS service."""

    def __init__(self, config: BotConfig) -> None:
        self.config = config
        # Create required directories at startup
        self.config.temp_dir.mkdir(parents=True, exist_ok=True)
        self.config.name_storage_dir.mkdir(parents=True, exist_ok=True)

        # Lazily-loaded model components (loaded on first synthesis call)
        self._model: Any | None = None
        self._torch: Any | None = None
        self._voice_prompt_cls: Any | None = None

        # Serialise all model I/O to prevent concurrent CUDA issues
        self._lock = asyncio.Lock()

    # ------------------------------------------------------------------
    # Public async API
    # ------------------------------------------------------------------

    async def extract_speaker_embedding(self, audio_path: Path, ref_text: str) -> Any:
        """Extract a VoiceClonePrompt reference-audio tensor from *audio_path*.

        The returned object is a CPU Torch tensor suitable for serialisation
        and caching in self.speaker_cache.
        """
        async with self._lock:
            return await asyncio.to_thread(
                self._extract_speaker_embedding_sync, audio_path, ref_text
            )

    async def synthesize_message_to_file(
        self,
        user_id: str,
        text: str,
        speaker_embedding: Any,
        ref_text: str,
    ) -> Path:
        """Synthesise *text* with the given speaker embedding.

        Saves the result to a timestamped temp file and returns its Path.
        The caller is responsible for deleting the file when done.
        """
        output_path = self.config.temp_dir / f"temp_msg_{time.time_ns()}.wav"
        async with self._lock:
            return await asyncio.to_thread(
                self._synthesize_with_embedding_sync,
                user_id,
                text,
                speaker_embedding,
                ref_text,
                "temp_msg",
                self.config.temp_dir,
                output_path,
            )

    async def synthesize_name_prefix_to_file(
        self,
        user_id: str,
        display_name: str,
        speaker_embedding: Any,
    ) -> Path:
        """Synthesise the permanent name-prefix audio: "{display_name} พูดว่า:".

        Saves to data/storage/names/{user_id}.wav (permanent, overwrites).
        """
        output_dir = self.config.name_storage_dir
        output_path = output_dir / f"{user_id}.wav"
        name_text = f"{display_name} พูดว่า:"
        async with self._lock:
            return await asyncio.to_thread(
                self._synthesize_with_embedding_sync,
                user_id,
                name_text,
                speaker_embedding,
                display_name,   # ref_text for VoiceClonePrompt (short reference)
                "name_prefix",
                output_dir,
                output_path,
            )

    async def stitch_audio_files(
        self,
        user_id: str,
        name_audio_path: Path,
        message_audio_path: Path,
    ) -> Path:
        """Concatenate name prefix audio and message audio with a tiny silence gap.

        Returns the path to the stitched WAV file. The caller is responsible
        for eventually deleting both input files and the returned output file.
        """
        return await asyncio.to_thread(
            self._stitch_audio_files_sync, user_id, name_audio_path, message_audio_path
        )

    # ------------------------------------------------------------------
    # Embedding serialisation (synchronous, torch-only, no model needed
    # for deserialisation)
    # ------------------------------------------------------------------

    def serialize_embedding(self, speaker_embedding: Any) -> bytes:
        """Serialise a Torch tensor to raw bytes for SQLite BLOB storage."""
        torch = self._ensure_torch()
        buffer = io.BytesIO()
        torch.save(speaker_embedding.detach().cpu().contiguous(), buffer)
        return buffer.getvalue()

    def deserialize_embedding(self, payload: bytes) -> Any:
        """Deserialise a Torch tensor from raw bytes (as stored in SQLite BLOB)."""
        torch = self._ensure_torch()
        buffer = io.BytesIO(payload)
        try:
            # weights_only=True is the safe modern default (torch ≥ 2.0)
            tensor = torch.load(buffer, map_location="cpu", weights_only=True)
        except TypeError:
            # Fallback for older torch versions that don't accept weights_only
            buffer.seek(0)
            tensor = torch.load(buffer, map_location="cpu")  # noqa: S614
        if not hasattr(tensor, "detach"):
            raise SynthesisError("speaker_embedding BLOB is not a Torch tensor.")
        return tensor.detach().cpu().contiguous()

    # ------------------------------------------------------------------
    # Internal lazy initialisation
    # ------------------------------------------------------------------

    def _ensure_torch(self) -> Any:
        if self._torch is not None:
            return self._torch
        try:
            import torch  # noqa: PLC0415
        except ImportError as exc:
            raise SynthesisError(
                "PyTorch is not installed. Install the CUDA build of PyTorch first."
            ) from exc
        self._torch = torch
        return torch

    def _load_model_sync(self) -> Any:
        """Load OmniVoice model if not yet loaded. Must be called inside the lock."""
        if self._model is not None:
            return self._model

        torch = self._ensure_torch()
        try:
            from omnivoice import OmniVoice  # noqa: PLC0415
            from omnivoice.models.omnivoice import VoiceClonePrompt  # noqa: PLC0415
        except ImportError as exc:
            raise SynthesisError(
                "omnivoice is not installed. Run: pip install -r requirements.txt"
            ) from exc

        if self.config.omnivoice_device == "cuda" and not torch.cuda.is_available():
            raise SynthesisError(
                "OMNIVOICE_DEVICE=cuda but CUDA is not available. "
                "Check your NVIDIA driver and PyTorch installation."
            )

        dtype = torch.float16 if self.config.omnivoice_device == "cuda" else torch.float32
        logger.info(
            "Loading OmniVoice model '%s' on %s (dtype=%s) …",
            self.config.omnivoice_model_path,
            self.config.omnivoice_device,
            self.config.omnivoice_dtype,
        )

        try:
            self._model = OmniVoice.from_pretrained(
                self.config.omnivoice_model_path,
                device_map=self.config.omnivoice_device,
                dtype=dtype,
            )
        except torch.cuda.OutOfMemoryError as exc:
            torch.cuda.empty_cache()
            raise SynthesisError("CUDA ran out of memory while loading OmniVoice.") from exc
        except Exception as exc:
            raise SynthesisError(f"Failed to load OmniVoice: {exc}") from exc

        self._voice_prompt_cls = VoiceClonePrompt
        logger.info("OmniVoice model loaded successfully.")
        return self._model

    # ------------------------------------------------------------------
    # Synchronous (blocking) worker methods – must run in a thread
    # ------------------------------------------------------------------

    def _extract_speaker_embedding_sync(self, audio_path: Path, ref_text: str) -> Any:
        """Extract speaker reference-audio tokens from *audio_path*."""
        if not audio_path.exists():
            raise SynthesisError(f"Registration audio not found: {audio_path}")

        model = self._load_model_sync()
        torch = self._ensure_torch()

        try:
            with torch.inference_mode():
                prompt = model.create_voice_clone_prompt(
                    ref_audio=str(audio_path),
                    ref_text=ref_text,
                    preprocess_prompt=True,
                )
            # Store the reference audio tokens as a CPU tensor
            return prompt.ref_audio_tokens.detach().cpu().contiguous()

        except torch.cuda.OutOfMemoryError as exc:
            torch.cuda.empty_cache()
            raise SynthesisError(
                "CUDA ran out of memory while extracting the speaker embedding."
            ) from exc
        except Exception as exc:
            raise SynthesisError(f"Failed to extract speaker embedding: {exc}") from exc

    def _synthesize_with_embedding_sync(
        self,
        user_id: str,
        text: str,
        speaker_embedding: Any,
        ref_text: str,
        prefix: str,
        output_dir: Path,
        fixed_output_path: Path | None = None,
    ) -> Path:
        """Synthesise *text* and write the WAV to disk.

        Uses an atomic temp-file pattern to avoid partial writes being read
        by the audio queue consumer.
        """
        model = self._load_model_sync()
        torch = self._ensure_torch()
        voice_prompt_cls = self._voice_prompt_cls
        if voice_prompt_cls is None:
            raise SynthesisError("OmniVoice VoiceClonePrompt class is not loaded.")

        try:
            import soundfile as sf  # noqa: PLC0415
        except ImportError as exc:
            raise SynthesisError(
                "soundfile is required. Run: pip install -r requirements.txt"
            ) from exc

        output_dir.mkdir(parents=True, exist_ok=True)
        safe_uid = "".join(ch for ch in user_id if ch.isdigit()) or "unknown"
        output_path = fixed_output_path or (
            output_dir / f"{prefix}_{safe_uid}_{time.time_ns()}.wav"
        )
        temp_path = output_path.with_suffix(".writing.wav")
        temp_path.unlink(missing_ok=True)

        try:
            # Move the speaker embedding tensor to the target device for inference
            device = self.config.omnivoice_device
            embedding_on_device = speaker_embedding.to(device)

            prompt = voice_prompt_cls(
                ref_audio_tokens=embedding_on_device,
                ref_text=ref_text,
                ref_rms=0.1,
            )

            with torch.inference_mode():
                audios = model.generate(
                    text=text,
                    language="th",
                    voice_clone_prompt=prompt,
                    speed=self.config.omnivoice_speed,
                    class_temperature=self.config.omnivoice_temperature,
                    top_p=self.config.omnivoice_top_p,
                    postprocess_output=True,
                )

            sampling_rate = int(getattr(model, "sampling_rate", 24000))
            audio_array = audios[0]
            # Ensure the audio is on CPU as a NumPy array before writing
            if hasattr(audio_array, "cpu"):
                audio_array = audio_array.cpu().numpy()

            sf.write(str(temp_path), audio_array, sampling_rate)
            temp_path.replace(output_path)
            logger.debug("Synthesised '%s' → %s", text[:60], output_path.name)

        except torch.cuda.OutOfMemoryError as exc:
            temp_path.unlink(missing_ok=True)
            torch.cuda.empty_cache()
            raise SynthesisError("CUDA ran out of memory while synthesising speech.") from exc
        except SynthesisError:
            temp_path.unlink(missing_ok=True)
            raise
        except Exception as exc:
            temp_path.unlink(missing_ok=True)
            raise SynthesisError(f"OmniVoice synthesis failed: {exc}") from exc

        return output_path

    def _stitch_audio_files_sync(
        self,
        user_id: str,
        name_audio_path: Path,
        message_audio_path: Path,
    ) -> Path:
        """Concatenate two WAV files with an 80 ms silence gap between them."""
        if not name_audio_path.exists():
            raise SynthesisError(f"Name prefix audio not found: {name_audio_path}")
        if not message_audio_path.exists():
            raise SynthesisError(f"Message audio not found: {message_audio_path}")

        try:
            import numpy as np  # noqa: PLC0415
            import soundfile as sf  # noqa: PLC0415
        except ImportError as exc:
            raise SynthesisError(
                "numpy and soundfile are required for audio stitching. "
                "Run: pip install -r requirements.txt"
            ) from exc

        safe_uid = "".join(ch for ch in user_id if ch.isdigit()) or "unknown"
        output_path = self.config.temp_dir / f"stitched_{safe_uid}_{time.time_ns()}.wav"
        temp_path = output_path.with_suffix(".stitching.wav")
        temp_path.unlink(missing_ok=True)

        try:
            name_audio, name_sr = sf.read(str(name_audio_path), dtype="float32", always_2d=True)
            msg_audio, msg_sr = sf.read(str(message_audio_path), dtype="float32", always_2d=True)

            # Resample message audio if sample rates differ (shouldn't happen
            # when both come from the same model, but defend against it)
            if name_sr != msg_sr:
                raise SynthesisError(
                    f"Audio sample rate mismatch ({name_sr} Hz vs {msg_sr} Hz); "
                    "cannot stitch safely."
                )

            # Normalise channel counts – make both mono if they differ
            if name_audio.shape[1] != msg_audio.shape[1]:
                name_audio = name_audio.mean(axis=1, keepdims=True)
                msg_audio = msg_audio.mean(axis=1, keepdims=True)

            # 80 ms silence gap
            gap_samples = int(name_sr * 0.08)
            silence = np.zeros((gap_samples, name_audio.shape[1]), dtype="float32")

            stitched = np.concatenate([name_audio, silence, msg_audio], axis=0)
            sf.write(str(temp_path), stitched, name_sr)
            temp_path.replace(output_path)

        except SynthesisError:
            temp_path.unlink(missing_ok=True)
            raise
        except Exception as exc:
            temp_path.unlink(missing_ok=True)
            raise SynthesisError(f"Failed to stitch audio files: {exc}") from exc

        return output_path
