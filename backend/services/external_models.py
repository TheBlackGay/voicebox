"""External model registry — CRUD, default bookkeeping, and the row cache.

External models are the "shell models" the UI lists next to local models:
TTS / STT / chat calls are delegated to their OpenAI-compatible endpoints via
litellm (``backend/backends/external_backend.py``).

The in-memory row cache exists because the engine factory
(``get_tts_backend_for_engine``) and the STT router resolve rows
synchronously with no DB session. Startup populates it, every CRUD write
refreshes it, and edits/deletes notify ``backends.invalidate_external_backends()``
so cached backend instances never serve stale config.

Design: docs/superpowers/specs/2026-12-14-external-models-design.md
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass

from sqlalchemy.orm import Session

from ..database import ExternalModel as DBExternalModel

logger = logging.getLogger(__name__)

CAPABILITIES = ("tts", "stt", "llm")


@dataclass(frozen=True)
class ExternalRow:
    """Snapshot of an ``external_models`` row, safe to hand to backends."""

    id: int
    capability: str
    label: str | None
    base_url: str
    model: str
    api_key: str | None
    voice: str | None
    is_default: bool

    @property
    def display_name(self) -> str:
        return (self.label or self.model).strip() or self.model


# Process-wide cache; populated by refresh_cache() and read by the sync
# engine factory / STT router. Lock-guarded because CRUD happens on request
# threads while generation threads may read concurrently.
_rows_cache: dict[int, ExternalRow] = {}
_default_by_capability: dict[str, ExternalRow] = {}
_lock = threading.Lock()


def _snapshot(row: DBExternalModel) -> ExternalRow:
    return ExternalRow(
        id=row.id,
        capability=row.capability,
        label=row.label,
        base_url=row.base_url,
        model=row.model,
        api_key=row.api_key,
        voice=row.voice,
        is_default=row.is_default,
    )


def refresh_cache(db: Session) -> None:
    """Rebuild the row cache from the DB (startup + after every CRUD write)."""
    rows = db.query(DBExternalModel).order_by(DBExternalModel.id).all()
    snapshots = {r.id: _snapshot(r) for r in rows}
    defaults: dict[str, ExternalRow] = {}
    for snap in snapshots.values():
        if snap.is_default:
            defaults[snap.capability] = snap
    with _lock:
        _rows_cache.clear()
        _rows_cache.update(snapshots)
        _default_by_capability.clear()
        _default_by_capability.update(defaults)


def get_row(row_id: int) -> ExternalRow | None:
    with _lock:
        return _rows_cache.get(row_id)


def default_row(capability: str) -> ExternalRow | None:
    with _lock:
        return _default_by_capability.get(capability)


def list_rows(db: Session) -> list[DBExternalModel]:
    return db.query(DBExternalModel).order_by(DBExternalModel.capability, DBExternalModel.id).all()


def all_rows() -> list[ExternalRow]:
    """Every cached row, newest capability first — no DB session needed."""
    with _lock:
        return sorted(_rows_cache.values(), key=lambda r: (r.capability, r.id))


def get_db_row(db: Session, row_id: int) -> DBExternalModel | None:
    return db.query(DBExternalModel).filter(DBExternalModel.id == row_id).one_or_none()


def _enforce_default(db: Session, row: DBExternalModel) -> None:
    """At most one default per capability — demote the previous one."""
    if not row.is_default:
        return
    others = (
        db.query(DBExternalModel)
        .filter(
            DBExternalModel.capability == row.capability,
            DBExternalModel.id != row.id,
            DBExternalModel.is_default.is_(True),
        )
        .all()
    )
    for other in others:
        other.is_default = False


def _notify_backends() -> None:
    """Drop cached backend instances so edits take effect immediately."""
    # Imported inline: the backends package pulls in HF patches that in turn
    # import services, so a module-level import would cycle.
    from .. import backends

    backends.invalidate_external_backends()


def _sync_llm_from_view(db: Session) -> None:
    """Keep ``backends.get_llm_backend()`` in sync with the default LLM row.

    No default row (cleared, or demoted on the Models page) falls the
    dispatch back to the built-in Qwen backend.
    """
    view = custom_llm_view(db)
    from .. import backends

    if view is None:
        backends.set_llm_config(endpoint=None, model=None, api_key=None)
    else:
        backends.set_llm_config(endpoint=view.base_url, model=view.model, api_key=view.api_key)


def create_row(db: Session, data: dict) -> DBExternalModel:
    row = DBExternalModel(
        capability=data["capability"],
        label=data.get("label") or None,
        base_url=(data["base_url"] or "").strip(),
        model=(data["model"] or "").strip(),
        api_key=(data.get("api_key") or None) or None,
        voice=(data.get("voice") or None) or None,
        is_default=bool(data.get("is_default", False)),
    )
    db.add(row)
    db.flush()
    _enforce_default(db, row)
    db.commit()
    db.refresh(row)
    refresh_cache(db)
    _notify_backends()
    _sync_llm_from_view(db)
    _propagate_stt_default(db, row)
    logger.info("External model created: %s (%s #%s)", row.display_name, row.capability, row.id)
    return row


def update_row(db: Session, row: DBExternalModel, data: dict) -> DBExternalModel:
    for field in ("label", "base_url", "model", "api_key", "voice"):
        if field not in data:
            continue
        value = (data[field] or "").strip() or None
        if value is None and field in ("base_url", "model"):
            continue  # required fields keep their old value when blanked
        # Explicit None (or "") clears the optional fields.
        setattr(row, field, value)
    if "is_default" in data and data["is_default"] is not None:
        row.is_default = bool(data["is_default"])
    db.flush()
    _enforce_default(db, row)
    db.commit()
    db.refresh(row)
    refresh_cache(db)
    _notify_backends()
    _sync_llm_from_view(db)
    _propagate_stt_default(db, row)
    return row


def delete_row(db: Session, row: DBExternalModel) -> None:
    capability = row.capability
    db.delete(row)
    db.commit()
    refresh_cache(db)
    _notify_backends()
    _sync_llm_from_view(db)
    if capability == "stt":
        _heal_stt_pointer(db, row.id)
    logger.info("External model deleted: #%s (%s)", row.id, capability)


def _propagate_stt_default(db: Session, row: DBExternalModel) -> None:
    """A row that just became the STT default is what dictation/transcription
    use until the user switches the model on the Captures page."""
    if row.capability != "stt" or not row.is_default:
        return
    from .settings import _get_or_create_capture_row

    cap = _get_or_create_capture_row(db)
    cap.stt_model = f"external:stt:{row.id}"
    db.commit()


def _heal_stt_pointer(db: Session, deleted_id: int) -> None:
    """Re-point capture settings off a deleted external STT row.

    Without this the readiness checklist keeps naming the vanished row
    ("needs setup") until the user notices and picks another model.
    """
    from .settings import _get_or_create_capture_row

    cap = _get_or_create_capture_row(db)
    if cap.stt_model != f"external:stt:{deleted_id}":
        return
    remaining = db.query(DBExternalModel).filter(DBExternalModel.capability == "stt").order_by(DBExternalModel.id).all()
    cap.stt_model = f"external:stt:{remaining[0].id}" if remaining else "turbo"
    db.commit()
    logger.info(
        "Re-pointed capture stt_model off deleted external row %s -> %s",
        deleted_id,
        cap.stt_model,
    )


# -- custom_llm_* view (capture settings) ----------------------------------


def custom_llm_view(db: Session) -> DBExternalModel | None:
    """The default LLM row backing CaptureSettings' ``custom_llm_*`` fields."""
    return (
        db.query(DBExternalModel)
        .filter(
            DBExternalModel.capability == "llm",
            DBExternalModel.is_default.is_(True),
        )
        .one_or_none()
    )


def apply_custom_llm_update(db: Session, endpoint: str | None, model: str | None, api_key: str | None) -> None:
    """Write-through from capture settings into the default LLM row."""
    row = (
        db.query(DBExternalModel)
        .filter(
            DBExternalModel.capability == "llm",
            DBExternalModel.is_default.is_(True),
        )
        .one_or_none()
    )
    if row is None:
        if not endpoint or not model:
            return
        row = DBExternalModel(
            capability="llm",
            label=None,
            base_url=endpoint.strip(),
            model=model.strip(),
            api_key=api_key or None,
            is_default=True,
        )
        db.add(row)
    else:
        if endpoint is not None:
            row.base_url = endpoint.strip()
        else:
            # Capture settings cleared the endpoint: demote the row so the
            # view (and the LLM dispatch) falls back to the built-in backend.
            row.is_default = False
        if model is not None:
            row.model = model.strip()
        if api_key is not None:
            row.api_key = api_key or None
    db.flush()
    db.commit()
    db.refresh(row)
    refresh_cache(db)
    _notify_backends()
    _sync_llm_from_view(db)


def migrate_custom_llm_columns(db: Session) -> None:
    """One-time migration: old custom_llm_* columns → a default LLM row.

    Idempotent — only fires when the capture row carries a custom endpoint
    and no LLM row exists yet (i.e. the pre-external-models world).
    """
    from .settings import _get_or_create_capture_row

    cap = _get_or_create_capture_row(db)
    if not cap.custom_llm_endpoint or not cap.custom_llm_model:
        return
    existing = db.query(DBExternalModel).filter(DBExternalModel.capability == "llm").one_or_none()
    if existing is not None:
        return
    row = DBExternalModel(
        capability="llm",
        label=None,
        base_url=cap.custom_llm_endpoint.strip(),
        model=cap.custom_llm_model.strip(),
        api_key=cap.custom_llm_api_key or None,
        is_default=True,
    )
    db.add(row)
    db.commit()
    refresh_cache(db)
    logger.info("Migrated custom_llm_* settings into an external LLM row")
