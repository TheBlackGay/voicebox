"""
Server-side user settings — singleton rows persisted in SQLite so every
client window, API consumer, and headless flow reads the same preferences.

Two domains live here: capture/refine defaults and long-form generation
defaults. Each has a ``get_*`` that lazily creates the row with defaults and
an ``update_*`` that accepts a partial payload.
"""

import logging
from typing import Any

from sqlalchemy.orm import Session

from ..database import CaptureSettings as DBCaptureSettings, GenerationSettings as DBGenerationSettings
from ..utils.capture_chords import (
    default_push_to_talk_chord,
    default_toggle_to_talk_chord,
)

logger = logging.getLogger(__name__)

SINGLETON_ID = 1


def _get_or_create_capture_row(db: Session) -> DBCaptureSettings:
    """Fetch the singleton capture-settings row, lazily creating it on first read.

    Every setter path is a partial update against this row, so callers
    can assume the returned object exists and holds the schema defaults
    for any field the user hasn't customised yet.
    """
    row = db.query(DBCaptureSettings).filter(DBCaptureSettings.id == SINGLETON_ID).first()
    if row is None:
        row = DBCaptureSettings(
            id=SINGLETON_ID,
            chord_push_to_talk_keys=default_push_to_talk_chord(),
            chord_toggle_to_talk_keys=default_toggle_to_talk_chord(),
        )
        db.add(row)
        db.commit()
        db.refresh(row)
    return row


def _get_or_create_generation_row(db: Session) -> DBGenerationSettings:
    """Fetch the singleton generation-settings row, lazily creating it on first read.

    Symmetric counterpart to :func:`_get_or_create_capture_row` for the
    long-form generation defaults (chunk sizer, crossfade, normalize).
    """
    row = db.query(DBGenerationSettings).filter(DBGenerationSettings.id == SINGLETON_ID).first()
    if row is None:
        row = DBGenerationSettings(id=SINGLETON_ID)
        db.add(row)
        db.commit()
        db.refresh(row)
    return row


def _apply_patch(row: Any, patch: dict[str, Any]) -> None:
    """Apply a partial update to a settings row.

    Values explicitly set to ``None`` are honored only for columns where the
    schema allows it — clearing ``default_playback_voice_id`` works, but a
    ``None`` for a non-nullable field is dropped rather than crashing the
    request. Unknown keys are ignored.
    """
    columns = type(row).__table__.columns
    for key, value in patch.items():
        col = columns.get(key)
        if col is None:
            continue
        if value is None and not col.nullable:
            continue
        setattr(row, key, value)


def get_capture_settings(db: Session) -> DBCaptureSettings:
    """Return the capture settings row, creating it with defaults if missing."""
    row = _get_or_create_capture_row(db)
    # The external-models table is the source of truth for the custom-LLM
    # fields; overlay the default LLM row so the API reports what the Models
    # page shows (the legacy columns stay as a rollback copy).
    from .external_models import custom_llm_view

    llm_row = custom_llm_view(db)
    if llm_row is not None:
        row.custom_llm_endpoint = llm_row.base_url
        row.custom_llm_model = llm_row.model
        row.custom_llm_api_key = llm_row.api_key
    return row


def update_capture_settings(db: Session, patch: dict[str, Any]) -> DBCaptureSettings:
    """Apply a partial update to the capture-settings singleton and persist it.

    After the commit, propagates the (possibly changed) custom-LLM
    endpoint into the backend module state via
    :func:`_sync_llm_backend_config` so subsequent refinement /
    personality calls route to the new URL without needing a restart.
    """
    row = _get_or_create_capture_row(db)
    _apply_patch(row, patch)
    db.commit()
    db.refresh(row)
    if {"custom_llm_endpoint", "custom_llm_model", "custom_llm_api_key"} & set(patch):
        # Write-through: the external LLM row is the source of truth.
        from .external_models import apply_custom_llm_update, custom_llm_view

        apply_custom_llm_update(db, row.custom_llm_endpoint, row.custom_llm_model, row.custom_llm_api_key)
        llm_row = custom_llm_view(db)
        if llm_row is not None:
            row.custom_llm_endpoint = llm_row.base_url
            row.custom_llm_model = llm_row.model
            row.custom_llm_api_key = llm_row.api_key
            db.commit()
            db.refresh(row)
    _sync_llm_backend_config(row.custom_llm_endpoint, row.custom_llm_model, row.custom_llm_api_key)
    return row


def _sync_llm_backend_config(endpoint: str | None, model: str | None, api_key: str | None) -> None:
    """Push the custom-LLM endpoint triple into the backend module state.

    Called after every capture-settings write, after external-model CRUD,
    and once on startup from ``bootstrap_llm_backend_config``. Keeps the
    runtime dispatch in ``backends.get_llm_backend()`` in sync so the user's
    next refinement / personality call routes to the new URL without a
    restart.
    """
    # Imported inline to avoid a circular import at module load — the
    # backends package pulls in HF patches that in turn import services.
    from .. import backends

    backends.set_llm_config(endpoint=endpoint, model=model, api_key=api_key)


def bootstrap_llm_backend_config(db: Session) -> None:
    """Seed the backend LLM config from the persisted row on server startup."""
    from .external_models import custom_llm_view

    llm_row = custom_llm_view(db)
    if llm_row is not None:
        _sync_llm_backend_config(llm_row.base_url, llm_row.model, llm_row.api_key)
        return
    row = _get_or_create_capture_row(db)
    _sync_llm_backend_config(row.custom_llm_endpoint, row.custom_llm_model, row.custom_llm_api_key)


def get_generation_settings(db: Session) -> DBGenerationSettings:
    """Return the generation settings row, creating it with defaults if missing."""
    return _get_or_create_generation_row(db)


def update_generation_settings(db: Session, patch: dict[str, Any]) -> DBGenerationSettings:
    """Apply a partial update to the generation-settings singleton and persist it.

    Unlike :func:`update_capture_settings`, no runtime state depends on
    these values — the fields flow directly into the next
    ``run_generation`` invocation via ``GenerationSettings`` — so the
    commit is enough. The one exception is ``device_preference``, which is
    pushed to the accelerator service so the next model load honours it.
    """
    from . import accelerator

    previous_device = accelerator.get_preference()[0]
    row = _get_or_create_generation_row(db)
    _apply_patch(row, patch)
    db.commit()
    db.refresh(row)
    if "device_preference" in patch:
        accelerator.set_settings_preference(row.device_preference)
        if accelerator.get_preference()[0] != previous_device:
            _unload_models_for_device_change()
    return row


def _unload_models_for_device_change() -> None:
    """Unload loaded models off the request thread so the next load lands on the new device.

    The sweep waits until no model call (load, generate, transcribe, voice
    prompt) is running, so an in-flight request finishes on the old device.
    It can also touch the GPU driver, which a running self-test may hold, so
    it never runs on the event loop.
    """
    import threading

    def sweep() -> None:
        from ..backends import unload_all_loaded_models

        unloaded = unload_all_loaded_models()
        if unloaded:
            logger.info("Unloaded %s after a device preference change", ", ".join(unloaded))

    threading.Thread(target=sweep, name="device-change-unload", daemon=True).start()
