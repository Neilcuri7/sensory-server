"""
TTS Router: High-performance Text-to-Speech router delegating to ITextToSpeechEngine.
Supports Piper ONNX (default, 22,050 Hz) and optional lazy-loaded Kokoro ONNX (24,000 Hz).
"""
from __future__ import annotations

import asyncio
import logging
import threading
from typing import Optional

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel

from adapters.tts.kokoro_engine import DEFAULT_SAMPLE_RATE as KOKORO_SAMPLE_RATE, KokoroEngine
from adapters.tts.piper_engine import PiperEngine
from domain.ports.text_to_speech import ITextToSpeechEngine

logger = logging.getLogger("Sensory.TTS")
router = APIRouter()

_default_engine: Optional[ITextToSpeechEngine] = None
_kokoro_engine: Optional[ITextToSpeechEngine] = None
_kokoro_load_lock = threading.Lock()

KOKORO_VOICE_IDS = frozenset({"kokoro_anime", "kokoro"})


def is_kokoro_voice(voice: Optional[str]) -> bool:
    """Return True if the requested voice ID routes to KokoroEngine."""
    return (voice or "").strip().lower() in KOKORO_VOICE_IDS


def get_tts_engine(app=None) -> ITextToSpeechEngine:
    """Retrieve active default (Piper) TTS engine from app state or fallback singleton."""
    global _default_engine
    if app and hasattr(app, "state") and getattr(app.state, "tts_engine", None):
        return app.state.tts_engine
    if _default_engine is None:
        _default_engine = PiperEngine()
    return _default_engine


def set_tts_engine(engine: ITextToSpeechEngine) -> None:
    """Explicitly set or override active default (Piper) TTS engine."""
    global _default_engine
    _default_engine = engine


def get_loaded_kokoro_engine(app=None) -> Optional[ITextToSpeechEngine]:
    """Return already-loaded KokoroEngine without triggering lazy initialization."""
    if app and hasattr(app, "state") and getattr(app.state, "kokoro_engine", None):
        return app.state.kokoro_engine
    return _kokoro_engine


def set_kokoro_engine(engine: Optional[ITextToSpeechEngine]) -> None:
    """Explicitly set or reset the lazy KokoroEngine singleton (e.g. for testing)."""
    global _kokoro_engine
    _kokoro_engine = engine


def _load_kokoro_sync(app=None) -> Optional[ITextToSpeechEngine]:
    """Thread-safe double-checked lazy loader for KokoroEngine."""
    global _kokoro_engine
    existing = get_loaded_kokoro_engine(app)
    if existing is not None:
        return existing

    with _kokoro_load_lock:
        existing = get_loaded_kokoro_engine(app)
        if existing is not None:
            return existing
        if not KokoroEngine.is_available():
            return None
        try:
            engine = KokoroEngine()
        except Exception as exc:
            logger.warning("Failed to initialize KokoroEngine: %s", exc)
            return None
        if not engine.is_ready():
            logger.warning("KokoroEngine initialized but is not ready.")
            return None
        _kokoro_engine = engine
        if app and hasattr(app, "state"):
            app.state.kokoro_engine = engine
        return engine


async def get_or_load_kokoro_engine(app=None) -> Optional[ITextToSpeechEngine]:
    """Lazily load KokoroEngine off the event loop with thread-safe locking."""
    existing = get_loaded_kokoro_engine(app)
    if existing is not None:
        return existing
    return await asyncio.to_thread(_load_kokoro_sync, app)


class SpeechRequest(BaseModel):
    model_config = {"extra": "ignore"}

    input: Optional[str] = None
    text: Optional[str] = None
    model: Optional[str] = None
    voice: Optional[str] = "piper_f"
    speed: Optional[float] = 1.05
    generation_id: Optional[str] = None


class AbortRequest(BaseModel):
    model_config = {"extra": "ignore"}

    generation_id: Optional[str] = None


@router.post(
    "/v1/audio/speech",
    tags=["Audio V1"],
    summary="Synthesize Speech (Linear PCM)",
    description="Synthesize 16-bit linear PCM audio using Piper (default, 22,050 Hz) or optional Kokoro (24,000 Hz).",
)
@router.post(
    "/tts",
    deprecated=True,
    tags=["Legacy (Deprecated)"],
    summary="Synthesize Speech (Deprecated)",
    description="Deprecated alias for /v1/audio/speech. Maintained for backward compatibility.",
)
async def generate_speech(req: SpeechRequest, request: Request):
    """Synthesize speech returning pure 16-bit linear PCM with dynamic sample rate."""
    text = (req.input or req.text or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="Texto de entrada vacío.")

    requested_voice = (req.voice or "piper_f").strip() or "piper_f"
    speed = float(req.speed) if req.speed is not None else 1.05

    result = None
    active_engine_name = "piper"
    active_voice = requested_voice
    wants_kokoro = is_kokoro_voice(requested_voice)

    if wants_kokoro:
        kokoro_engine = await get_or_load_kokoro_engine(request.app)
        if kokoro_engine is not None and kokoro_engine.is_ready():
            try:
                result = await kokoro_engine.synthesize(
                    text=text,
                    speed=speed,
                    generation_id=req.generation_id,
                )
                active_engine_name = "kokoro"
            except asyncio.CancelledError:
                raise HTTPException(status_code=499, detail="Client closed request or task aborted")
            except Exception as exc:
                logger.warning(
                    "Kokoro synthesis failed for voice '%s' (%s); falling back to PiperEngine.",
                    requested_voice,
                    exc,
                )
        else:
            logger.warning(
                "Kokoro voice '%s' requested but KokoroEngine is unavailable; falling back to PiperEngine.",
                requested_voice,
            )

    if result is None:
        engine = get_tts_engine(request.app)
        if not engine.is_ready():
            raise HTTPException(status_code=503, detail="TTS engine not ready")

        try:
            result = await engine.synthesize(
                text=text,
                speed=speed,
                generation_id=req.generation_id,
            )
        except asyncio.CancelledError:
            raise HTTPException(status_code=499, detail="Client closed request or task aborted")
        except Exception as exc:
            logger.error(f"TTS synthesis failed: {exc}", exc_info=True)
            raise HTTPException(status_code=500, detail=str(exc))

        active_engine_name = "piper"
        if wants_kokoro:
            active_voice = "piper_f"

    media_type = f"audio/pcm; rate={result.sample_rate}"
    return Response(
        content=result.pcm_bytes,
        media_type=media_type,
        headers={
            "Content-Type": media_type,
            "X-TTS-Engine": active_engine_name,
            "X-TTS-Voice": active_voice,
            "X-TTS-Sample-Rate": str(result.sample_rate),
            "X-TTS-Duration-Ms": str(int(result.duration_ms)),
        },
    )


@router.post(
    "/v1/audio/speech/abort",
    tags=["Audio V1"],
    summary="Abort Speech Synthesis",
    description="Abort in-flight or queued synthesis tasks matching generation_id.",
)
@router.post(
    "/tts/abort",
    deprecated=True,
    tags=["Legacy (Deprecated)"],
    summary="Abort Speech Synthesis (Deprecated)",
    description="Deprecated alias for /v1/audio/speech/abort. Maintained for backward compatibility.",
)
async def abort_speech(
    request: Request,
    req: Optional[AbortRequest] = None,
    generation_id: Optional[str] = None,
):
    """Abort in-flight or queued synthesis tasks matching generation_id."""
    gen_id = (req.generation_id if req and req.generation_id else generation_id) or ""
    if not gen_id:
        return {"status": "ok", "message": "No generation_id provided"}

    engine = get_tts_engine(request.app)
    await engine.abort(gen_id)

    kokoro_engine = get_loaded_kokoro_engine(request.app)
    if kokoro_engine is not None:
        await kokoro_engine.abort(gen_id)

    return {"status": "ok", "aborted": gen_id}


@router.get(
    "/v1/audio/voices",
    tags=["Audio V1"],
    summary="List Voice Catalog",
    description="Return voice catalog and active TTS synthesis engine.",
)
@router.get(
    "/tts/voices",
    deprecated=True,
    tags=["Legacy (Deprecated)"],
    summary="List Voice Catalog (Deprecated)",
    description="Deprecated alias for /v1/audio/voices. Maintained for backward compatibility.",
)
async def list_voices():
    """List available voices and default synthesis engine."""
    voices = [
        {
            "id": "piper_f",
            "name": "Piper Voice (Spanish Female - CPU)",
            "engine": "piper",
            "sample_rate": 22050,
        }
    ]
    if KokoroEngine.is_available():
        voices.append(
            {
                "id": "kokoro_anime",
                "name": "Kokoro Anime (Suave, 24 kHz)",
                "engine": "kokoro",
                "sample_rate": KOKORO_SAMPLE_RATE,
            }
        )
    return {
        "voices": voices,
        "default_engine": "piper",
        "default_voice": "piper_f",
    }
