"""Unit tests for SherpaWhisperAdapter."""
import asyncio
import numpy as np
import pytest

from adapters.stt.sherpa_whisper import SherpaWhisperAdapter
from domain.ports.speech_to_text import ISpeechToTextEngine, TranscriptionResult


@pytest.fixture
def sherpa_adapter() -> SherpaWhisperAdapter:
    """Fixture initializing SherpaWhisperAdapter with local models."""
    adapter = SherpaWhisperAdapter()
    if not adapter.is_ready():
        pytest.skip("Sherpa whisper models not available on disk")
    return adapter


def test_sherpa_whisper_satisfies_protocol(sherpa_adapter: SherpaWhisperAdapter):
    """Verify SherpaWhisperAdapter satisfies ISpeechToTextEngine protocol."""
    assert isinstance(sherpa_adapter, ISpeechToTextEngine)
    assert sherpa_adapter.is_ready() is True


def test_sherpa_whisper_empty_audio(sherpa_adapter: SherpaWhisperAdapter):
    """Verify empty audio bytes return empty TranscriptionResult immediately."""
    async def _test():
        result = await sherpa_adapter.transcribe(b"", sample_rate=16000)
        assert isinstance(result, TranscriptionResult)
        assert result.text == ""
        assert result.confidence == 0.0
        assert result.duration_ms == 0.0

    asyncio.run(_test())


def test_sherpa_whisper_ingests_raw_linear_pcm(sherpa_adapter: SherpaWhisperAdapter):
    """Verify raw 16-bit linear PCM frames are directly transcribed without WAV containers."""
    async def _test():
        # 0.5s of silence as pure 16-bit linear PCM
        silence_pcm = np.zeros(8000, dtype=np.int16).tobytes()
        result = await sherpa_adapter.transcribe(silence_pcm, sample_rate=16000)

        assert isinstance(result, TranscriptionResult)
        assert abs(result.duration_ms - 500.0) < 1e-2

    asyncio.run(_test())


class _FakeStream:
    def __init__(self, text: str = ""):
        self.sample_rate = None
        self.samples = None
        self.result = type("Result", (), {"text": text})()

    def accept_waveform(self, sample_rate: int, samples: np.ndarray) -> None:
        self.sample_rate = sample_rate
        self.samples = samples


class _FakeRecognizer:
    def __init__(self, responses: list[str] | None = None):
        self.responses = list(responses or ["ok"])
        self.decoded_chunks: list[np.ndarray] = []

    def create_stream(self) -> _FakeStream:
        idx = len(self.decoded_chunks)
        text = self.responses[idx] if idx < len(self.responses) else self.responses[-1]
        return _FakeStream(text=text)

    def decode_stream(self, stream: _FakeStream) -> None:
        self.decoded_chunks.append(stream.samples)


def _tone_pcm(duration_sec: float, sample_rate: int = 16000, amplitude: int = 12000) -> bytes:
    """Generate a non-silent 16-bit PCM sine wave."""
    t = np.arange(int(duration_sec * sample_rate), dtype=np.float32) / float(sample_rate)
    wave = (np.sin(2.0 * np.pi * 440.0 * t) * amplitude).astype(np.int16)
    return wave.tobytes()


def test_sherpa_whisper_odd_byte_length_pcm():
    """Odd-length PCM bytes must be truncated safely without raising ValueError."""
    fake = _FakeRecognizer(["hola"])
    adapter = SherpaWhisperAdapter(recognizer=fake)

    async def _test():
        # 1 byte -> empty after truncation
        res_one = await adapter.transcribe(b"\x01", sample_rate=16000)
        assert res_one.text == ""
        assert res_one.duration_ms == 0.0
        assert len(fake.decoded_chunks) == 0

        # Odd length > 1 byte
        pcm = _tone_pcm(0.2) + b"\x7f"
        assert len(pcm) % 2 == 1
        res = await adapter.transcribe(pcm, sample_rate=16000)
        assert res.text == "hola"
        assert abs(res.duration_ms - 200.0) < 1e-2
        assert len(fake.decoded_chunks) == 1

    asyncio.run(_test())


def test_sherpa_whisper_30s_audio_triggers_chunking():
    """30s audio exceeds the 28s threshold and is decoded in chunks <= 28s."""
    fake = _FakeRecognizer(["parte uno", "parte dos"])
    adapter = SherpaWhisperAdapter(recognizer=fake)

    async def _test():
        pcm = _tone_pcm(30.0)
        res = await adapter.transcribe(pcm, sample_rate=16000)
        assert res.text == "parte uno parte dos"
        assert len(fake.decoded_chunks) == 2
        assert all(len(c) <= 28 * 16000 for c in fake.decoded_chunks)

    asyncio.run(_test())


def test_sherpa_whisper_long_audio_chunking_and_lexicon():
    """Audio > 28s (e.g. 38s with a pause at 25s) is split, decoded, joined, and lexicon-corrected."""
    fake = _FakeRecognizer(["hola rilai", "como estas"])
    adapter = SherpaWhisperAdapter(recognizer=fake)

    async def _test():
        # 24.5s speech + 1.0s silence pause + 12.5s speech = 38.0s
        part1 = _tone_pcm(24.5)
        pause = np.zeros(int(1.0 * 16000), dtype=np.int16).tobytes()
        part2 = _tone_pcm(12.5)
        pcm = part1 + pause + part2

        res = await adapter.transcribe(pcm, sample_rate=16000)
        assert res.text == "hola Rylai como estas"
        assert len(fake.decoded_chunks) == 2
        assert abs(res.duration_ms - 38000.0) < 1.0

    asyncio.run(_test())


def test_sherpa_whisper_skips_silent_chunks():
    """Silent chunks (RMS < 0.003) are skipped to prevent Whisper hallucinations."""
    fake = _FakeRecognizer(["solo primera parte"])
    adapter = SherpaWhisperAdapter(recognizer=fake)

    async def _test():
        # 24s speech + 12s complete silence = 36s
        speech = _tone_pcm(24.0)
        silence = np.zeros(int(12.0 * 16000), dtype=np.int16).tobytes()
        pcm = speech + silence

        res = await adapter.transcribe(pcm, sample_rate=16000)
        assert res.text == "solo primera parte"
        assert len(fake.decoded_chunks) == 1
        assert len(fake.decoded_chunks[0]) <= 28 * 16000

    asyncio.run(_test())


def test_resolve_cpu_threads_and_adapter_num_threads(monkeypatch):
    """SENSORY_CPU_THREADS is parsed safely, clamped >= 1, and passed to SherpaWhisperAdapter."""
    from app import resolve_cpu_threads

    monkeypatch.setenv("SENSORY_CPU_THREADS", "6")
    assert resolve_cpu_threads() == 6

    monkeypatch.setenv("SENSORY_CPU_THREADS", "0")
    assert resolve_cpu_threads() == 1

    monkeypatch.setenv("SENSORY_CPU_THREADS", "-3")
    assert resolve_cpu_threads() == 1

    monkeypatch.setenv("SENSORY_CPU_THREADS", "not-a-number")
    expected_default = min(4, __import__("os").cpu_count() or 2)
    assert resolve_cpu_threads() == expected_default

    monkeypatch.delenv("SENSORY_CPU_THREADS", raising=False)
    assert resolve_cpu_threads() == expected_default

    adapter = SherpaWhisperAdapter(num_threads=3, recognizer=_FakeRecognizer())
    assert adapter._num_threads == 3


def test_stt_router_rejects_audio_over_90s():
    """Audio exceeding 90.0s must be rejected with HTTP 413."""
    import base64
    from fastapi.testclient import TestClient
    from app import app
    from routers.stt_router import set_stt_engine

    fake_adapter = SherpaWhisperAdapter(recognizer=_FakeRecognizer(["ok"]))
    set_stt_engine(fake_adapter)
    app.state.stt_engine = fake_adapter

    client = TestClient(app)
    # 91 seconds of 16kHz 16-bit mono PCM
    over_90s_pcm = np.zeros(91 * 16000, dtype=np.int16).tobytes()

    resp_mp = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("long.pcm", over_90s_pcm, "application/octet-stream")},
    )
    assert resp_mp.status_code == 413

    b64_audio = base64.b64encode(over_90s_pcm).decode("ascii")
    resp_json = client.post(
        "/v1/audio/transcribe-json",
        json={"audio_base64": b64_audio, "sample_rate": 16000},
    )
    assert resp_json.status_code == 413
