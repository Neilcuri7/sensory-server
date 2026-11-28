"""Sherpa-ONNX Whisper STT Engine Adapter consuming raw 16-bit linear PCM frames."""
from __future__ import annotations

import asyncio
import logging
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Optional

import numpy as np

from domain.ports.speech_to_text import ISpeechToTextEngine, TranscriptionResult

try:
    import sherpa_onnx
except ImportError:
    sherpa_onnx = None  # type: ignore[assignment]

logger = logging.getLogger("Sensory.SherpaWhisper")

_RYLAI_MISSPELLINGS_REGEX = re.compile(
    r"\b(rilai|rilay|railai|raily|rylay|relai)\b",
    re.IGNORECASE,
)

DEFAULT_WHISPER_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "models",
    "sherpa-onnx-whisper-base",
)
DEFAULT_ENCODER = os.path.join(DEFAULT_WHISPER_DIR, "base-encoder.int8.onnx")
DEFAULT_DECODER = os.path.join(DEFAULT_WHISPER_DIR, "base-decoder.int8.onnx")
DEFAULT_TOKENS = os.path.join(DEFAULT_WHISPER_DIR, "base-tokens.txt")

MAX_SINGLE_PASS_SECONDS = 28.0
CHUNK_SEARCH_START_SECONDS = 22.0
CHUNK_FRAME_SECONDS = 0.02
CHUNK_PAUSE_RMS_THRESHOLD = 0.02
CHUNK_OVERLAP_SECONDS = 0.5
SILENCE_RMS_FLOOR = 0.003


def _apply_domain_lexicon_corrections(text: str) -> str:
    """Correct frequent Spanish phonetic misspellings of the companion name 'Rylai'."""
    if not text:
        return ""
    return _RYLAI_MISSPELLINGS_REGEX.sub("Rylai", text)


class SherpaWhisperAdapter(ISpeechToTextEngine):
    """
    ISpeechToTextEngine adapter wrapping sherpa_onnx.OfflineRecognizer with:
    - Direct ingestion of raw 16-bit linear PCM frames (zero WAV container overhead).
    - Hardware thread budget pinned to 2 intra-op threads.
    - Fast numpy linear resampling to 16 kHz.
    - Thread-safe decoding stream management.
    """

    def __init__(
        self,
        encoder_path: str | Path | None = None,
        decoder_path: str | Path | None = None,
        tokens_path: str | Path | None = None,
        num_threads: int = 2,
        language: str = "es",
        task: str = "transcribe",
        provider: str = "cpu",
        recognizer: Optional[Any] = None,
    ) -> None:
        self._num_threads = num_threads
        self._language = language
        self._task = task
        self._provider = provider
        self._lock = threading.Lock()

        if recognizer is not None:
            self._recognizer = recognizer
            return

        resolved_encoder = str(encoder_path) if encoder_path else DEFAULT_ENCODER
        resolved_decoder = str(decoder_path) if decoder_path else DEFAULT_DECODER
        resolved_tokens = str(tokens_path) if tokens_path else DEFAULT_TOKENS

        self._recognizer = None
        if (
            os.path.exists(resolved_encoder)
            and os.path.exists(resolved_decoder)
            and os.path.exists(resolved_tokens)
        ):
            self._load_recognizer(resolved_encoder, resolved_decoder, resolved_tokens)
        else:
            logger.warning(
                "Sherpa Whisper models not found in %s. Engine marked not ready.",
                DEFAULT_WHISPER_DIR,
            )

    def _load_recognizer(self, encoder: str, decoder: str, tokens: str) -> None:
        """Initialize sherpa_onnx.OfflineRecognizer pinned to num_threads."""
        if sherpa_onnx is None:
            logger.error("sherpa-onnx package is not installed.")
            return

        try:
            self._recognizer = sherpa_onnx.OfflineRecognizer.from_whisper(
                encoder=encoder,
                decoder=decoder,
                tokens=tokens,
                num_threads=self._num_threads,
                language=self._language,
                task=self._task,
                debug=False,
                provider=self._provider,
            )
            logger.info(
                "SherpaWhisperAdapter loaded successfully (threads=%d, provider=%s, lang=%s).",
                self._num_threads,
                self._provider,
                self._language,
            )
        except Exception as exc:
            logger.error("Failed to load Sherpa Whisper recognizer: %s", exc, exc_info=True)
            self._recognizer = None

    def is_ready(self) -> bool:
        """Return True if recognizer is loaded and ready for transcription."""
        return self._recognizer is not None

    @staticmethod
    def _preprocess_audio(
        audio_bytes: bytes, sample_rate: int
    ) -> tuple[np.ndarray, int, float]:
        """Convert raw 16-bit PCM to normalized float32 @ 16 kHz outside the decode lock."""
        if len(audio_bytes) % 2 != 0:
            audio_bytes = audio_bytes[:-1]
        if not audio_bytes:
            return np.empty(0, dtype=np.float32), sample_rate, 0.0

        samples = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        raw_duration_ms = (
            (len(samples) / float(sample_rate)) * 1000.0 if sample_rate > 0 else 0.0
        )

        target_sample_rate = sample_rate
        if sample_rate != 16000 and sample_rate > 0 and len(samples) > 0:
            target_len = max(1, int(round(len(samples) * 16000.0 / float(sample_rate))))
            orig_idx = np.linspace(0.0, len(samples) - 1, target_len, dtype=np.float32)
            samples = np.interp(
                orig_idx, np.arange(len(samples), dtype=np.float32), samples
            ).astype(np.float32)
            target_sample_rate = 16000

        if len(samples) > 0:
            samples = samples - float(np.mean(samples))
            peak = float(np.max(np.abs(samples)))
            if 0.015 <= peak < 0.85:
                samples = (samples * (0.89 / peak)).astype(np.float32)

        return samples, target_sample_rate, raw_duration_ms

    @staticmethod
    def _split_audio_chunks(samples: np.ndarray, sample_rate: int) -> list[np.ndarray]:
        """Split audio longer than 28s into <=28s chunks, preferring low-RMS pauses in [22s, 28s]."""
        max_chunk = int(MAX_SINGLE_PASS_SECONDS * sample_rate)
        if sample_rate <= 0 or len(samples) <= max_chunk:
            return [samples]

        min_search = int(CHUNK_SEARCH_START_SECONDS * sample_rate)
        frame_len = max(1, int(CHUNK_FRAME_SECONDS * sample_rate))
        overlap = int(CHUNK_OVERLAP_SECONDS * sample_rate)

        chunks: list[np.ndarray] = []
        start = 0
        total = len(samples)

        while start < total:
            remaining = total - start
            if remaining <= max_chunk:
                chunks.append(samples[start:])
                break

            search_start = start + min_search
            search_end = start + max_chunk
            best_rms = float("inf")
            best_cut = search_end

            for pos in range(search_start, search_end - frame_len + 1, frame_len):
                frame = samples[pos : pos + frame_len]
                rms = float(np.sqrt(np.mean(frame * frame)))
                if rms < best_rms:
                    best_rms = rms
                    best_cut = pos + frame_len

            if best_rms < CHUNK_PAUSE_RMS_THRESHOLD:
                chunks.append(samples[start:best_cut])
                start = best_cut
            else:
                chunks.append(samples[start:search_end])
                start = max(start + 1, search_end - overlap)

        return chunks

    def _sync_decode(self, samples: np.ndarray, sample_rate: int) -> str:
        """Execute synchronous stream decoding under lock."""
        with self._lock:
            stream = self._recognizer.create_stream()
            stream.accept_waveform(sample_rate, samples)
            self._recognizer.decode_stream(stream)
            return stream.result.text.strip()

    async def transcribe(
        self, audio_bytes: bytes, sample_rate: int = 16000
    ) -> TranscriptionResult:
        """
        Transcribe raw 16-bit linear PCM audio bytes directly without intermediate WAV headers.
        """
        if not self.is_ready():
            raise RuntimeError("Sherpa Whisper STT engine is not loaded or ready")

        if not audio_bytes:
            return TranscriptionResult(text="", confidence=0.0, duration_ms=0.0)

        # Offload PCM decoding, resampling, and normalization outside self._lock
        samples, target_sample_rate, raw_duration_ms = await asyncio.to_thread(
            self._preprocess_audio, audio_bytes, sample_rate
        )
        if len(samples) == 0:
            return TranscriptionResult(text="", confidence=0.0, duration_ms=0.0)

        max_single_pass = int(MAX_SINGLE_PASS_SECONDS * target_sample_rate)
        if target_sample_rate <= 0 or len(samples) <= max_single_pass:
            raw_text = await asyncio.to_thread(
                self._sync_decode, samples, target_sample_rate
            )
            text = _apply_domain_lexicon_corrections(raw_text)
        else:
            chunks = self._split_audio_chunks(samples, target_sample_rate)
            parts: list[str] = []
            for chunk in chunks:
                if len(chunk) == 0:
                    continue
                rms = float(np.sqrt(np.mean(chunk * chunk)))
                if rms < SILENCE_RMS_FLOOR:
                    continue
                part = await asyncio.to_thread(
                    self._sync_decode, chunk, target_sample_rate
                )
                if part:
                    parts.append(part)
            text = _apply_domain_lexicon_corrections(" ".join(parts))

        return TranscriptionResult(
            text=text,
            confidence=1.0 if text else 0.0,
            duration_ms=raw_duration_ms,
        )


SherpaWhisperEngine = SherpaWhisperAdapter
