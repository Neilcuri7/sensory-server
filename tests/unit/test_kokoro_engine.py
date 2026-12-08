"""Unit tests for KokoroEngine and dual-engine TTS routing (Piper default + optional Kokoro)."""
from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient
import numpy as np
import pytest

from adapters.tts.kokoro_engine import (
    DEFAULT_SAMPLE_RATE,
    KokoroEngine,
    resolve_kokoro_threads,
)
from app import app
from domain.ports.text_to_speech import ITextToSpeechEngine, SynthesisResult
import routers.tts_router as tts_router


# ---------------------------------------------------------------------------
# KokoroEngine unit tests (mocked Kokoro backend)
# ---------------------------------------------------------------------------


def _make_mock_kokoro(sample_rate: int = 24000) -> MagicMock:
    mock_kokoro = MagicMock()
    dora = np.full((510, 1, 256), 1.0, dtype=np.float32)
    alpha = np.full((510, 1, 256), 2.0, dtype=np.float32)

    def _get_voice_style(name: str) -> np.ndarray:
        if name == "ef_dora":
            return dora
        if name == "jf_alpha":
            return alpha
        raise ValueError(f"Unknown voice {name}")

    mock_kokoro.get_voice_style.side_effect = _get_voice_style
    # 0.1s of 24kHz float32 audio
    audio = np.linspace(-0.5, 0.5, int(sample_rate * 0.1), dtype=np.float32)
    mock_kokoro.create.return_value = (audio, sample_rate)
    return mock_kokoro


def test_kokoro_is_available_checks_files_and_module(tmp_path: Path) -> None:
    model_file = tmp_path / "kokoro-v1.0.int8.onnx"
    voices_file = tmp_path / "voices-v1.0.bin"

    # Missing files -> False
    assert KokoroEngine.is_available(model_path=model_file, voices_path=voices_file) is False

    model_file.write_bytes(b"onnx")
    assert KokoroEngine.is_available(model_path=model_file, voices_path=voices_file) is False

    voices_file.write_bytes(b"voices")
    with patch("adapters.tts.kokoro_engine.importlib.util.find_spec", return_value=object()):
        assert KokoroEngine.is_available(model_path=model_file, voices_path=voices_file) is True

    with patch("adapters.tts.kokoro_engine.importlib.util.find_spec", return_value=None):
        assert KokoroEngine.is_available(model_path=model_file, voices_path=voices_file) is False


def test_kokoro_engine_satisfies_protocol_and_blends_voices() -> None:
    mock_kokoro = _make_mock_kokoro()
    engine = KokoroEngine(kokoro=mock_kokoro)

    assert isinstance(engine, ITextToSpeechEngine)
    assert engine.is_ready() is True

    async def _run() -> None:
        result = await engine.synthesize("Hola Rylai.", speed=1.0)
        assert isinstance(result, SynthesisResult)
        assert result.sample_rate == DEFAULT_SAMPLE_RATE == 24000
        assert len(result.pcm_bytes) == int(24000 * 0.1) * 2
        assert len(result.pcm_bytes) % 2 == 0
        assert not result.pcm_bytes.startswith(b"RIFF")
        assert abs(result.duration_ms - 100.0) < 1e-2
        assert "inference_ms" in result.latency_metrics
        assert "total_ms" in result.latency_metrics
        assert "rtf" in result.latency_metrics

        mock_kokoro.create.assert_called_once()
        call_args = mock_kokoro.create.call_args
        assert call_args.args[0] == "Hola Rylai."
        assert call_args.kwargs["lang"] == "es"
        assert call_args.kwargs["speed"] == pytest.approx(1.0)
        blended = call_args.kwargs["voice"]
        # 0.7 * 1.0 + 0.3 * 2.0 == 1.3
        assert np.allclose(blended, 1.3, atol=1e-5)

    asyncio.run(_run())


def test_kokoro_engine_strips_vrm_tags_and_skips_tag_only_text() -> None:
    mock_kokoro = _make_mock_kokoro()
    engine = KokoroEngine(kokoro=mock_kokoro)

    async def _run() -> None:
        await engine.synthesize("[expr:happy] Hola [gesture:wave] mundo.")
        assert mock_kokoro.create.call_args.args[0] == "Hola mundo."

        mock_kokoro.create.reset_mock()
        empty = await engine.synthesize("[expr:sad] [gesture:nod]")
        assert empty.pcm_bytes == b""
        assert empty.sample_rate == 24000
        assert empty.duration_ms == 0.0
        mock_kokoro.create.assert_not_called()

    asyncio.run(_run())


def test_kokoro_engine_clamps_speed_to_valid_range() -> None:
    mock_kokoro = _make_mock_kokoro()
    engine = KokoroEngine(kokoro=mock_kokoro)

    async def _run() -> None:
        await engine.synthesize("Lento.", speed=0.1)
        assert mock_kokoro.create.call_args.kwargs["speed"] == pytest.approx(0.5)

        await engine.synthesize("Rápido.", speed=4.0)
        assert mock_kokoro.create.call_args.kwargs["speed"] == pytest.approx(2.0)

        await engine.synthesize("Normal.", speed=1.15)
        assert mock_kokoro.create.call_args.kwargs["speed"] == pytest.approx(1.15)

    asyncio.run(_run())


def test_resolve_kokoro_threads_respects_env_and_caps(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SENSORY_CPU_THREADS", "2")
    assert resolve_kokoro_threads() == 2

    monkeypatch.setenv("SENSORY_CPU_THREADS", "16")
    assert resolve_kokoro_threads() == 4

    monkeypatch.setenv("SENSORY_CPU_THREADS", "0")
    assert resolve_kokoro_threads() == 1

    monkeypatch.setenv("SENSORY_CPU_THREADS", "invalid")
    assert 1 <= resolve_kokoro_threads() <= 4


def test_kokoro_engine_abort_cancels_in_flight_task() -> None:
    mock_kokoro = _make_mock_kokoro()

    def _slow_create(*args, **kwargs):
        import time

        time.sleep(0.2)
        return np.zeros(2400, dtype=np.float32), 24000

    mock_kokoro.create.side_effect = _slow_create
    engine = KokoroEngine(kokoro=mock_kokoro)

    async def _run() -> None:
        task = asyncio.create_task(engine.synthesize("Prueba larga.", generation_id="gen-k-1"))
        await asyncio.sleep(0.01)
        await engine.abort("gen-k-1")
        with pytest.raises(asyncio.CancelledError):
            await task
        assert "gen-k-1" not in engine._active_tasks

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# Dual-Engine Routing Tests (tts_router + app)
# ---------------------------------------------------------------------------


def test_voices_endpoint_lists_kokoro_when_available() -> None:
    client = TestClient(app)
    with patch.object(KokoroEngine, "is_available", return_value=True):
        resp = client.get("/v1/audio/voices")
        assert resp.status_code == 200
        data = resp.json()
        assert data["default_engine"] == "piper"
        assert data["default_voice"] == "piper_f"
        voices_by_id = {v["id"]: v for v in data["voices"]}
        assert "piper_f" in voices_by_id
        assert "kokoro_anime" in voices_by_id
        assert voices_by_id["kokoro_anime"]["engine"] == "kokoro"
        assert voices_by_id["kokoro_anime"]["sample_rate"] == 24000
        assert "Kokoro Anime" in voices_by_id["kokoro_anime"]["name"]


def test_voices_endpoint_hides_kokoro_when_unavailable() -> None:
    client = TestClient(app)
    with patch.object(KokoroEngine, "is_available", return_value=False):
        resp = client.get("/v1/audio/voices")
        assert resp.status_code == 200
        data = resp.json()
        voice_ids = [v["id"] for v in data["voices"]]
        assert voice_ids == ["piper_f"]


def test_speech_routes_kokoro_anime_and_emits_24khz_headers() -> None:
    client = TestClient(app)
    kokoro_pcm = (np.ones(2400, dtype=np.int16) * 100).tobytes()
    mock_kokoro_engine = MagicMock(spec=ITextToSpeechEngine)
    mock_kokoro_engine.is_ready.return_value = True
    mock_kokoro_engine.synthesize = AsyncMock(
        return_value=SynthesisResult(pcm_bytes=kokoro_pcm, sample_rate=24000, duration_ms=100.0)
    )

    mock_piper_engine = MagicMock(spec=ITextToSpeechEngine)
    mock_piper_engine.is_ready.return_value = True

    with (
        patch.object(tts_router, "get_tts_engine", return_value=mock_piper_engine),
        patch.object(tts_router, "get_or_load_kokoro_engine", new=AsyncMock(return_value=mock_kokoro_engine)),
    ):
        resp = client.post(
            "/v1/audio/speech",
            json={"input": "Hola Kokoro", "voice": "kokoro_anime", "speed": 1.0},
        )
        assert resp.status_code == 200
        assert resp.headers.get("Content-Type") == "audio/pcm; rate=24000"
        assert resp.headers.get("X-TTS-Engine") == "kokoro"
        assert resp.headers.get("X-TTS-Sample-Rate") == "24000"
        assert resp.headers.get("X-TTS-Voice") == "kokoro_anime"
        assert resp.content == kokoro_pcm
        mock_kokoro_engine.synthesize.assert_awaited_once()
        mock_piper_engine.synthesize.assert_not_called()


def test_speech_kokoro_failure_falls_back_cleanly_to_piper() -> None:
    client = TestClient(app)
    piper_pcm = (np.ones(2205, dtype=np.int16) * 50).tobytes()
    mock_piper_engine = MagicMock(spec=ITextToSpeechEngine)
    mock_piper_engine.is_ready.return_value = True
    mock_piper_engine.synthesize = AsyncMock(
        return_value=SynthesisResult(pcm_bytes=piper_pcm, sample_rate=22050, duration_ms=100.0)
    )

    failing_kokoro = MagicMock(spec=ITextToSpeechEngine)
    failing_kokoro.is_ready.return_value = True
    failing_kokoro.synthesize = AsyncMock(side_effect=RuntimeError("ONNX failure"))

    with (
        patch.object(tts_router, "get_tts_engine", return_value=mock_piper_engine),
        patch.object(tts_router, "get_or_load_kokoro_engine", new=AsyncMock(return_value=failing_kokoro)),
    ):
        resp = client.post(
            "/v1/audio/speech",
            json={"input": "Fallback test", "voice": "kokoro_anime", "speed": 1.05},
        )
        assert resp.status_code == 200
        assert resp.headers.get("Content-Type") == "audio/pcm; rate=22050"
        assert resp.headers.get("X-TTS-Engine") == "piper"
        assert resp.headers.get("X-TTS-Sample-Rate") == "22050"
        assert resp.content == piper_pcm
        mock_piper_engine.synthesize.assert_awaited_once()


def test_speech_kokoro_unavailable_falls_back_to_piper() -> None:
    client = TestClient(app)
    piper_pcm = (np.ones(1102, dtype=np.int16) * 42).tobytes()
    mock_piper_engine = MagicMock(spec=ITextToSpeechEngine)
    mock_piper_engine.is_ready.return_value = True
    mock_piper_engine.synthesize = AsyncMock(
        return_value=SynthesisResult(pcm_bytes=piper_pcm, sample_rate=22050, duration_ms=50.0)
    )

    with (
        patch.object(tts_router, "get_tts_engine", return_value=mock_piper_engine),
        patch.object(tts_router, "get_or_load_kokoro_engine", new=AsyncMock(return_value=None)),
    ):
        resp = client.post(
            "/v1/audio/speech",
            json={"input": "Fallback when missing", "voice": "kokoro"},
        )
        assert resp.status_code == 200
        assert resp.headers.get("X-TTS-Engine") == "piper"
        assert resp.headers.get("Content-Type") == "audio/pcm; rate=22050"
        assert resp.content == piper_pcm


def test_abort_aborts_both_piper_and_loaded_kokoro() -> None:
    client = TestClient(app)
    mock_piper = MagicMock(spec=ITextToSpeechEngine)
    mock_piper.abort = AsyncMock()
    mock_kokoro = MagicMock(spec=ITextToSpeechEngine)
    mock_kokoro.abort = AsyncMock()

    with (
        patch.object(tts_router, "get_tts_engine", return_value=mock_piper),
        patch.object(tts_router, "get_loaded_kokoro_engine", return_value=mock_kokoro),
    ):
        resp = client.post("/v1/audio/speech/abort", json={"generation_id": "gen-both"})
        assert resp.status_code == 200
        mock_piper.abort.assert_awaited_once_with("gen-both")
        mock_kokoro.abort.assert_awaited_once_with("gen-both")


# ---------------------------------------------------------------------------
# Real CPU Smoke Test (only runs if on-disk Kokoro assets + kokoro_onnx exist)
# ---------------------------------------------------------------------------


def test_kokoro_real_cpu_smoke_synthesis() -> None:
    if not KokoroEngine.is_available():
        pytest.skip("Kokoro ONNX assets or kokoro_onnx package not available")

    engine = KokoroEngine()
    assert engine.is_ready() is True

    async def _run() -> None:
        result = await engine.synthesize("Hola Rylai, ¿cómo estás?", speed=1.0)
        assert result.sample_rate == 24000
        assert len(result.pcm_bytes) > 0
        assert len(result.pcm_bytes) % 2 == 0
        assert not result.pcm_bytes.startswith(b"RIFF")
        assert result.duration_ms > 200.0
        assert result.latency_metrics["total_ms"] > 0.0

    asyncio.run(_run())
