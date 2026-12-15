"""External model endpoints — the "shell model" registry.

``GET /external-models`` lists the remote models the app can delegate to;
``POST /{id}/test`` probes one through its own capability so the UI's test
button shows a real round-trip instead of a reachability guess.
"""

from __future__ import annotations

import io
import logging
import wave

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from .. import models
from ..database import get_db
from ..services import external_models as external_service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/external-models", tags=["external-models"])


def _silent_wav(seconds: float = 0.2, rate: int = 8000) -> bytes:
    """In-memory silence for the STT probe — no asset file needed."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x00\x00" * int(rate * seconds))
    return buf.getvalue()


def _silent_wav_file() -> io.BytesIO:
    """Silence for the STT probe, with a name hint for the multipart format."""
    buf = io.BytesIO(_silent_wav())
    buf.name = "audio.wav"
    return buf


async def _probe(snap) -> models.ExternalModelTestResponse:
    """Round-trip one external row through its capability's litellm call."""
    import litellm

    common = {"api_base": snap.base_url, "api_key": snap.api_key or "EMPTY", "timeout": 60}
    try:
        model = snap.model if "/" in snap.model else f"openai/{snap.model}"
        if snap.capability == "tts":
            result = await litellm.aspeech(
                model=model,
                input="ping",
                voice=snap.voice or "alloy",
                response_format="pcm",
                **common,
            )
            audio = getattr(result, "content", None) or getattr(result, "audio", None) or b""
            return models.ExternalModelTestResponse(ok=len(audio) > 0, detail=f"{len(audio)} bytes")
        if snap.capability == "stt":
            result = await litellm.atranscription(
                model=model,
                file=_silent_wav_file(),
                **common,
            )
            text = (getattr(result, "text", None) or "").strip()
            return models.ExternalModelTestResponse(ok=True, detail=text or "(empty transcript)")
        result = await litellm.acompletion(
            model=model,
            messages=[{"role": "user", "content": "ping"}],
            # Reasoning models burn the budget on reasoning_content before
            # saying anything — give the probe enough tokens to reach content.
            max_tokens=256,
            **common,
        )
        message = result.choices[0].message
        content = (getattr(message, "content", None) or "").strip()
        if not content:
            # Reasoning-only reply: show what it thought instead of "(empty)".
            content = (getattr(message, "reasoning_content", None) or "").strip()
        # A probe reply is one word at most — truncate so the card stays tidy.
        return models.ExternalModelTestResponse(
            ok=True, detail=content[:60] or "(empty)"
        )
    except Exception as e:
        return models.ExternalModelTestResponse(ok=False, detail=str(e)[:300])


@router.get("", response_model=list[models.ExternalModelResponse])
async def list_external_models(db: Session = Depends(get_db)):
    return external_service.list_rows(db)


@router.post("", response_model=models.ExternalModelResponse, status_code=201)
async def create_external_model(body: models.ExternalModelCreate, db: Session = Depends(get_db)):
    return external_service.create_row(db, body.model_dump())


@router.put("/{row_id}", response_model=models.ExternalModelResponse)
async def update_external_model(row_id: int, body: models.ExternalModelUpdate, db: Session = Depends(get_db)):
    row = external_service.get_db_row(db, row_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"No external model {row_id}")
    return external_service.update_row(db, row, body.model_dump(exclude_unset=True))


@router.delete("/{row_id}")
async def delete_external_model(row_id: int, db: Session = Depends(get_db)):
    row = external_service.get_db_row(db, row_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"No external model {row_id}")
    external_service.delete_row(db, row)
    return {"deleted": True}


@router.post("/{row_id}/test", response_model=models.ExternalModelTestResponse)
async def test_external_model(row_id: int, db: Session = Depends(get_db)):
    row = external_service.get_db_row(db, row_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"No external model {row_id}")
    snap = external_service.get_row(row_id) or external_service.ExternalRow(
        id=row.id,
        capability=row.capability,
        label=row.label,
        base_url=row.base_url,
        model=row.model,
        api_key=row.api_key,
        voice=row.voice,
        is_default=row.is_default,
    )
    return await _probe(snap)
