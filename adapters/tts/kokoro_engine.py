"""Optional Kokoro ONNX Text-to-Speech Engine Adapter (24 kHz Anime Voice Blend)."""
from __future__ import annotations

import asyncio
import importlib.util
import logging
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Optional

import numpy as np
import onnxruntime as ort

from domain.ports.text_to_speech import ITextToSpeechEngine, SynthesisResult

logger = logging.getLogger("Sensory.KokoroEngine")

_VRM_TAG_RE = re.compile(r"\[(expr|gesture):[a-zA-Z0-9_\-]+\]", re.IGNORECASE)
_synth_lock = threading.Lock()

DEFAULT_MODEL_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "models",
    "kokoro",
)
DEFAULT_MODEL_PATH = os.path.join(DEFAULT_MODEL_DIR, "kokoro-v1.0.int8.onnx")
DEFAULT_VOICES_PATH = os.path.join(DEFAULT_MODEL_DIR, "voices-v1.0.bin")

DEFAULT_SAMPLE_RATE = 24000
DEFAULT_LANG = "es"
DEFAULT_VOICE_BLEND: tuple[tuple[str, float], ...] = (
    ("ef_dora", 0.7),
    ("jf_alpha", 0.3),
)
MIN_SPEED = 0.5
MAX_SPEED = 2.0
MAX_INTRA_OP_THREADS = 4


def resolve_kokoro_threads() -> int:
    """Resolve ONNX Runtime intra_op_num_threads respecting SENSORY_CPU_THREADS, capped to 1..4."""
    default_threads = min(2, os.cpu_count() or 2)
    raw = os.getenv("SENSORY_CPU_THREADS")
    if raw is None or not raw.strip():
        return max(1, min(default_threads, MAX_INTRA_OP_THREADS))
    try:
        parsed = int(raw.strip())
    except ValueError:
        logger.warning(
            "Invalid SENSORY_CPU_THREADS=%r for KokoroEngine; falling back to %d",
            raw,
            default_threads,
        )
        return max(1, min(default_threads, MAX_INTRA_OP_THREADS))
    return max(1, min(parsed, MAX_INTRA_OP_THREADS))


def _strip_vrm_tags(text: str) -> str:
    """Strip complete VRM [expr:...]/[gesture:...] tags and collapse whitespace."""
    return re.sub(r"\s+", " ", _VRM_TAG_RE.sub(" ", text)).strip()


class KokoroEngine(ITextToSpeechEngine):
    """
    Optional ITextToSpeechEngine adapter wrapping kokoro_onnx.Kokoro:
    - Lazy-imports kokoro_onnx so Piper-only installs never break.
    - Blends 70% ef_dora + 30% jf_alpha for a soft Spanish anime voice at 24 kHz.
    - Caps ONNX Runtime intra_op_num_threads so STT is never starved.
    - Strips VRM tags (defense-in-depth) and clamps speed to [0.5, 2.0].
    - Supports cooperative cancellation via abort(generation_id).
    """

    def __init__(
        self,
        model_path: str | Path | None = None,
        voices_path: str | Path | None = None,
        kokoro: Optional[Any] = None,
        lang: str = DEFAULT_LANG,
        voice_blend: tuple[tuple[str, float], ...] = DEFAULT_VOICE_BLEND,
        intra_op_threads: int | None = None,
        inter_op_threads: int = 1,
    ) -> None:
        self._lang = lang
        self._voice_blend = voice_blend
        self._intra_op_threads = (
            max(1, min(int(intra_op_threads), MAX_INTRA_OP_THREADS))
            if intra_op_threads is not None
            else resolve_kokoro_threads()
        )
        self._inter_op_threads = max(1, int(inter_op_threads))
        self._active_tasks: dict[str, list[asyncio.Task[Any]]] = {}
        self._aborted_generations: set[str] = set()
        self._kokoro: Any = None
        self._blended_voice: Optional[np.ndarray] = None

        if kokoro is not None:
            self._kokoro = kokoro
            self._blended_voice = self._build_blended_voice(kokoro)
            return

        resolved_model = str(model_path) if model_path else DEFAULT_MODEL_PATH
        resolved_voices = str(voices_path) if voices_path else DEFAULT_VOICES_PATH

        if os.path.exists(resolved_model) and os.path.exists(resolved_voices):
            self._load_model(resolved_model, resolved_voices)
        else:
            logger.warning(
                "Kokoro assets not found at (%s, %s). Engine marked not ready.",
                resolved_model,
                resolved_voices,
            )

    @staticmethod
    def is_available(
        model_path: str | Path | None = None,
        voices_path: str | Path | None = None,
    ) -> bool:
        """Return True if Kokoro model files exist on disk and kokoro_onnx is importable."""
        resolved_model = str(model_path) if model_path else DEFAULT_MODEL_PATH
        resolved_voices = str(voices_path) if voices_path else DEFAULT_VOICES_PATH
        if not (os.path.isfile(resolved_model) and os.path.isfile(resolved_voices)):
            return False
        return importlib.util.find_spec("kokoro_onnx") is not None

    def _build_blended_voice(self, kokoro: Any) -> np.ndarray:
        """Compute weighted voice style blend (default: 70% ef_dora + 30% jf_alpha)."""
        blended: Optional[np.ndarray] = None
        for voice_name, weight in self._voice_blend:
            style = np.asarray(kokoro.get_voice_style(voice_name), dtype=np.float32)
            weighted = style * float(weight)
            blended = weighted if blended is None else (blended + weighted)
        if blended is None:
            raise ValueError("Kokoro voice_blend must contain at least one voice")
        return blended.astype(np.float32, copy=False)

    def _load_model(self, model_path: str, voices_path: str) -> None:
        """Lazy-import kokoro_onnx and initialize ONNX InferenceSession with capped CPU threads."""
        try:
            from kokoro_onnx import Kokoro
            from kokoro_onnx.config import EspeakConfig
        except ImportError:
            logger.warning("kokoro_onnx package is not installed; KokoroEngine unavailable.")
            self._kokoro = None
            return

        try:
            sess_options = ort.SessionOptions()
            sess_options.intra_op_num_threads = self._intra_op_threads
            sess_options.inter_op_num_threads = self._inter_op_threads
            sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

            session = ort.InferenceSession(
                model_path,
                sess_options=sess_options,
                providers=["CPUExecutionProvider"],
            )

            espeak_data_dir = os.environ.get("ESPEAK_DATA_PATH")
            espeak_config = (
                EspeakConfig(data_path=espeak_data_dir)
                if espeak_data_dir and os.path.exists(espeak_data_dir)
                else None
            )

            kokoro = Kokoro.from_session(
                session=session,
                voices_path=voices_path,
                espeak_config=espeak_config,
            )
            self._blended_voice = self._build_blended_voice(kokoro)
            self._kokoro = kokoro
            logger.info(
                "KokoroEngine loaded successfully (intra=%d, inter=%d, lang=%s, sample_rate=%d).",
                self._intra_op_threads,
                self._inter_op_threads,
                self._lang,
                DEFAULT_SAMPLE_RATE,
            )
        except Exception as exc:
            logger.error("Failed to load Kokoro ONNX model: %s", exc, exc_info=True)
            self._kokoro = None
            self._blended_voice = None

    def is_ready(self) -> bool:
        """Return True if Kokoro ONNX session and blended voice style are loaded."""
        return self._kokoro is not None and self._blended_voice is not None

    def _run_synthesis(self, clean_text: str, clamped_speed: float) -> tuple[bytes, int]:
        """Execute Kokoro phonemization + ONNX inference and convert to 16-bit mono PCM."""
        with _synth_lock:
            audio, sample_rate = self._kokoro.create(
                clean_text,
                voice=self._blended_voice,
                speed=clamped_speed,
                lang=self._lang,
            )
        audio_arr = np.asarray(audio, dtype=np.float32)
        int16_audio = np.clip(audio_arr * 32767.0, -32768, 32767).astype(np.int16)
        resolved_sr = int(sample_rate) if sample_rate else DEFAULT_SAMPLE_RATE
        return int16_audio.tobytes(), resolved_sr

    async def synthesize(
        self,
        text: str,
        speed: float = 1.0,
        generation_id: str | None = None,
    ) -> SynthesisResult:
        """Synthesize text into 16-bit linear mono PCM at 24,000 Hz."""
        if not self.is_ready():
            raise RuntimeError("Kokoro TTS engine is not loaded or ready")

        clean_text = _strip_vrm_tags(text or "")
        if not clean_text:
            return SynthesisResult(
                pcm_bytes=b"",
                sample_rate=DEFAULT_SAMPLE_RATE,
                duration_ms=0.0,
                latency_metrics={
                    "inference_ms": 0.0,
                    "total_ms": 0.0,
                    "rtf": 0.0,
                },
            )

        clamped_speed = max(MIN_SPEED, min(MAX_SPEED, float(speed) if speed else 1.0))

        current_task = asyncio.current_task()
        if generation_id and current_task:
            self._active_tasks.setdefault(generation_id, []).append(current_task)

        try:
            if generation_id and generation_id in self._aborted_generations:
                raise asyncio.CancelledError(f"Generation '{generation_id}' was aborted.")

            t_start = time.perf_counter()
            pcm_bytes, sample_rate = await asyncio.to_thread(
                self._run_synthesis, clean_text, clamped_speed
            )
            inference_ms = (time.perf_counter() - t_start) * 1000.0

            if generation_id and generation_id in self._aborted_generations:
                raise asyncio.CancelledError(f"Generation '{generation_id}' was aborted.")

            total_ms = (time.perf_counter() - t_start) * 1000.0
            duration_ms = (
                (len(pcm_bytes) / (sample_rate * 2)) * 1000.0 if sample_rate > 0 else 0.0
            )
            rtf = (total_ms / duration_ms) if duration_ms > 0 else 0.0

            return SynthesisResult(
                pcm_bytes=pcm_bytes,
                sample_rate=sample_rate,
                duration_ms=duration_ms,
                latency_metrics={
                    "inference_ms": inference_ms,
                    "total_ms": total_ms,
                    "rtf": rtf,
                },
            )
        finally:
            if generation_id and current_task:
                tasks = self._active_tasks.get(generation_id)
                if tasks and current_task in tasks:
                    tasks.remove(current_task)
                    if not tasks:
                        self._active_tasks.pop(generation_id, None)
                if generation_id not in self._active_tasks:
                    self._aborted_generations.discard(generation_id)

    async def abort(self, generation_id: str) -> None:
        """Cancel in-flight synthesis tasks matching generation_id immediately."""
        self._aborted_generations.add(generation_id)
        tasks = self._active_tasks.pop(generation_id, [])
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.sleep(0)
