"""External models ("shell models") — service, routes, adapters, and seams.

Every litellm call is monkeypatched, so these run offline. The seam tests
(models/status injection, stt routing, engine factory) prove the shell-model
wiring without touching the network.
"""

import asyncio
import io
import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend.database import Base, ExternalModel as DBExternalModel, get_db
from backend.services import external_models as ext_service

# ── fixtures ────────────────────────────────────────────────────────────


@pytest.fixture
def session_factory():
    temp_dir = tempfile.mkdtemp()
    engine = create_engine(
        f"sqlite:///{Path(temp_dir) / 'test.db'}",
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(bind=engine)
    factory = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    yield factory
    engine.dispose()
    shutil.rmtree(temp_dir)


@pytest.fixture
def db(session_factory):
    session = session_factory()
    try:
        yield session
    finally:
        session.close()


@pytest.fixture
def client(session_factory):
    from backend.routes.external_models import router as external_router
    from backend.routes.models import router as models_router

    app = FastAPI()
    app.include_router(external_router)
    app.include_router(models_router)

    def override():
        session = session_factory()
        try:
            yield session
        finally:
            session.close()

    app.dependency_overrides[get_db] = override
    return TestClient(app)


def _wav_bytes(seconds: float = 0.1, rate: int = 24000) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, np.zeros(int(rate * seconds), dtype=np.float32), rate, format="WAV")
    return buf.getvalue()


@pytest.fixture
def litellm_stub(monkeypatch):
    """Record litellm kwargs and return canned responses."""
    import litellm

    calls: dict[str, list[dict]] = {"aspeech": [], "atranscription": [], "acompletion": []}

    async def fake_aspeech(**kwargs):
        calls["aspeech"].append(kwargs)
        return SimpleNamespace(audio=_wav_bytes())

    async def fake_atranscription(**kwargs):
        calls["atranscription"].append(kwargs)
        return SimpleNamespace(
            text="hello world",
            segments=[{"start": 0.0, "end": 1.0, "text": "hello world"}],
            words=[{"word": "hello", "start": 0.0, "end": 0.5}],
            language="en",
            duration=1.0,
        )

    async def fake_acompletion(**kwargs):
        calls["acompletion"].append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="pong"))])

    monkeypatch.setattr(litellm, "aspeech", fake_aspeech)
    monkeypatch.setattr(litellm, "atranscription", fake_atranscription)
    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    return calls


# ── routes + service ────────────────────────────────────────────────────


def test_crud_round_trip_masks_api_key(client, db):
    r = client.post(
        "/external-models",
        json={
            "capability": "tts",
            "label": "Cloud TTS",
            "base_url": "https://api.example.com/v1",
            "model": "tts-1",
            "api_key": "sk-secret",
            "voice": "alloy",
        },
    )
    assert r.status_code == 201
    row = r.json()
    assert row["api_key_configured"] is True
    assert "api_key" not in row
    assert row["label"] == "Cloud TTS"

    listed = client.get("/external-models").json()
    assert len(listed) == 1
    assert listed[0]["label"] == "Cloud TTS"

    updated = client.put(f"/external-models/{row['id']}", json={"model": "tts-1-hd", "is_default": True}).json()
    assert updated["model"] == "tts-1-hd"
    assert updated["is_default"] is True

    assert client.delete(f"/external-models/{row['id']}").json() == {"deleted": True}
    assert client.get("/external-models").json() == []


def test_default_uniqueness_per_capability(client, db):
    client.post(
        "/external-models",
        json={"capability": "stt", "base_url": "http://a/v1", "model": "m1", "is_default": True},
    ).json()
    b = client.post(
        "/external-models",
        json={"capability": "stt", "base_url": "http://b/v1", "model": "m2", "is_default": True},
    ).json()
    assert client.get("/external-models").json()[0]["is_default"] is False  # a demoted
    assert next(m for m in client.get("/external-models").json() if m["id"] == b["id"])["is_default"] is True
    # a second capability keeps its own default slot
    c = client.post(
        "/external-models",
        json={"capability": "llm", "base_url": "http://c/v1", "model": "m3", "is_default": True},
    ).json()
    assert c["is_default"] is True


def test_test_probe_reports_round_trip(client, db, litellm_stub):
    row_id = client.post(
        "/external-models",
        json={"capability": "tts", "base_url": "http://x/v1", "model": "tts-1", "voice": "alloy"},
    ).json()["id"]
    result = client.post(f"/external-models/{row_id}/test").json()
    assert result["ok"] is True
    assert "bytes" in result["detail"]
    assert litellm_stub["aspeech"][0]["voice"] == "alloy"
    assert litellm_stub["aspeech"][0]["api_base"] == "http://x/v1"


def test_models_status_injects_remote_entries(client, db):
    client.post(
        "/external-models",
        json={"capability": "tts", "label": "Shell TTS", "base_url": "http://x/v1", "model": "tts-1"},
    )
    statuses = {m["model_name"]: m for m in client.get("/models/status").json()["models"]}
    entry = next(k for k in statuses if k.startswith("external:tts:"))
    assert statuses[entry]["remote"] is True
    assert statuses[entry]["downloaded"] is True
    assert statuses[entry]["display_name"] == "Shell TTS"


# ── service: cache, invalidation, custom_llm view ───────────────────────


def test_cache_and_invalidation(db):
    row = ext_service.create_row(
        db,
        {"capability": "tts", "base_url": "http://x/v1", "model": "tts-1", "voice": "alloy"},
    )
    snap = ext_service.get_row(row.id)
    assert snap is not None
    assert snap.model == "tts-1"

    from backend.backends import get_tts_backend_for_engine

    backend = get_tts_backend_for_engine(f"external:tts:{row.id}")
    assert backend.model_size == "tts-1"

    ext_service.update_row(db, row, {"model": "tts-2", "voice": None})
    from backend.backends import invalidate_external_backends

    invalidate_external_backends()
    backend2 = get_tts_backend_for_engine(f"external:tts:{row.id}")
    assert backend2.row.model == "tts-2"
    assert backend2.row.voice is None


def test_custom_llm_migration_and_view(db):
    from backend.database import CaptureSettings as DBCaptureSettings

    cap = DBCaptureSettings(id=1, stt_model="turbo", language="auto")
    cap.custom_llm_endpoint = "http://llm/v1"
    cap.custom_llm_model = "llama3"
    cap.custom_llm_api_key = "sk-llm"
    db.add(cap)
    db.commit()

    ext_service.migrate_custom_llm_columns(db)
    llm_rows = db.query(DBExternalModel).filter(DBExternalModel.capability == "llm").all()
    assert len(llm_rows) == 1
    assert llm_rows[0].is_default

    # idempotent: a second run creates nothing
    ext_service.migrate_custom_llm_columns(db)
    assert len(db.query(DBExternalModel).filter(DBExternalModel.capability == "llm").all()) == 1

    # write-through from capture settings updates the row
    from backend.services.settings import update_capture_settings

    update_capture_settings(db, {"custom_llm_model": "llama4"})
    row = ext_service.custom_llm_view(db)
    assert row.model == "llama4"


# ── adapters ────────────────────────────────────────────────────────────


def test_tts_adapter_maps_litellm_kwargs(litellm_stub, db):
    from backend.backends.external_backend import ExternalTTSBackend

    row = ext_service.create_row(
        db,
        {"capability": "tts", "base_url": "http://x/v1", "model": "tts-1", "voice": "nova"},
    )
    backend = ExternalTTSBackend(ext_service.get_row(row.id))
    audio, sr = asyncio.run(backend.generate("hi", {}, language="zh", seed=7, instruct="be calm"))
    assert sr == 24000
    assert audio.ndim == 1
    kwargs = litellm_stub["aspeech"][0]
    assert kwargs["model"] == "openai/tts-1"  # bare names get the openai prefix
    assert kwargs["voice"] == "nova"
    assert kwargs["api_base"] == "http://x/v1"
    assert kwargs["instructions"] == "be calm"
    assert kwargs["response_format"] == "wav"


def test_stt_adapter_timed_transcript(litellm_stub, db):
    from backend.backends.external_backend import ExternalSTTBackend

    row = ext_service.create_row(db, {"capability": "stt", "base_url": "http://x/v1", "model": "whisper-1"})
    backend = ExternalSTTBackend(ext_service.get_row(row.id))
    wav = Path(tempfile.mkdtemp()) / "a.wav"
    sf.write(wav, np.zeros(2400, dtype=np.float32), 24000)
    text = asyncio.run(backend.transcribe(str(wav), language="en"))
    assert text == "hello world"
    timed = asyncio.run(backend.transcribe_timed(str(wav), word_timestamps=True))
    assert timed.segments[0].text == "hello world"
    assert timed.segments[0].words[0].word == "hello"
    assert litellm_stub["atranscription"][1]["timestamp_granularities"] == ["word"]


def test_llm_adapter_uses_acompletion(litellm_stub, db):
    from backend.backends.external_backend import ExternalLLMBackend

    row = ext_service.create_row(
        db, {"capability": "llm", "base_url": "http://x/v1", "model": "llama3", "api_key": "sk"}
    )
    backend = ExternalLLMBackend(ext_service.get_row(row.id))
    assert backend.model_size == "llama3"
    assert backend._is_model_cached() is True
    assert asyncio.run(backend.generate("ping", system="s", examples=[("a", "b")])) == "pong"
    kwargs = litellm_stub["acompletion"][0]
    assert kwargs["model"] == "openai/llama3"
    assert kwargs["messages"][0] == {"role": "system", "content": "s"}


# ── stt router + regex seam ─────────────────────────────────────────────


def test_stt_router_dispatches_external(litellm_stub, db):
    from backend.backends.external_backend import ExternalSTTBackend
    from backend.backends.stt_router import EXTERNAL, STTRouter, stt_engine

    row = ext_service.create_row(db, {"capability": "stt", "base_url": "http://x/v1", "model": "whisper-1"})
    model_id = f"external:stt:{row.id}"
    assert stt_engine(model_id) == EXTERNAL

    class FakeWhisper:
        model_size = "turbo"

        def is_loaded(self):
            return False

        def _is_model_cached(self, ms=None):
            return True

        def unload_model(self):
            pass

    router = STTRouter(
        FakeWhisper(),
        lambda: FakeWhisper(),
        external_factory=lambda ms: ExternalSTTBackend(ext_service.get_row(int(ms.rsplit(":", 1)[-1]))),
    )
    wav = Path(tempfile.mkdtemp()) / "a.wav"
    sf.write(wav, np.zeros(2400, dtype=np.float32), 24000)
    assert asyncio.run(router.transcribe(str(wav), language="zh", model_size=model_id)) == "hello world"


def test_stt_model_pattern_accepts_external_ids():
    from backend.models import CaptureSettingsResponse, CaptureSettingsUpdate

    ok = CaptureSettingsUpdate(stt_model="external:stt:3")
    assert ok.stt_model == "external:stt:3"
    with pytest.raises(ValidationError):
        CaptureSettingsUpdate(stt_model="external:stt:abc")
    with pytest.raises(ValidationError):
        CaptureSettingsResponse.model_validate(
            {
                "stt_model": "external:stt:x",
                "language": "auto",
                "auto_refine": True,
                "llm_model": "0.6B",
                "smart_cleanup": True,
                "self_correction": True,
                "preserve_technical": True,
                "allow_auto_paste": True,
                "chord_push_to_talk_keys": [],
                "chord_toggle_to_talk_keys": [],
            }
        )


def test_delete_heals_capture_stt_pointer(db):
    from backend.database import CaptureSettings as DBCaptureSettings

    a = ext_service.create_row(db, {"capability": "stt", "base_url": "http://a/v1", "model": "asr-a"})
    b = ext_service.create_row(db, {"capability": "stt", "base_url": "http://b/v1", "model": "asr-b"})
    cap = DBCaptureSettings(id=1, stt_model=f"external:stt:{a.id}", language="auto")
    db.add(cap)
    db.commit()

    ext_service.delete_row(db, a)
    db.refresh(cap)
    assert cap.stt_model == f"external:stt:{b.id}"

    ext_service.delete_row(db, b)
    db.refresh(cap)
    assert cap.stt_model == "turbo"


def test_default_flip_propagates_stt_pointer(db):
    from backend.database import CaptureSettings as DBCaptureSettings

    a = ext_service.create_row(db, {"capability": "stt", "base_url": "http://a/v1", "model": "asr-a"})
    b = ext_service.create_row(db, {"capability": "stt", "base_url": "http://b/v1", "model": "asr-b"})
    cap = DBCaptureSettings(id=1, stt_model="turbo", language="auto")
    db.add(cap)
    db.commit()

    ext_service.update_row(db, a, {"is_default": True})
    db.refresh(cap)
    assert cap.stt_model == f"external:stt:{a.id}"

    ext_service.update_row(db, b, {"is_default": True})
    db.refresh(cap)
    assert cap.stt_model == f"external:stt:{b.id}"
