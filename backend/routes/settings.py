"""User settings endpoints — capture/refine and generation defaults."""

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from .. import models
from ..database import get_db
from ..services import settings as settings_service

router = APIRouter(prefix="/settings", tags=["settings"])


@router.get("/config-file")
async def get_config_file_endpoint():
    """Path to the per-user config file, outside the read-only app bundle."""
    from ..config import get_config_file

    return {"path": str(get_config_file())}


@router.get("/huggingface", response_model=models.HfSettingsResponse)
async def get_hf_settings_endpoint():
    """HuggingFace download accelerator settings (mirror URL + token).

    Read from the per-user config file's ``env`` map, falling back to the
    process environment so shell-exported values still show up.
    """
    from ..config import get_hf_settings

    return get_hf_settings()


@router.put("/huggingface", response_model=models.HfSettingsResponse)
async def update_hf_settings_endpoint(patch: models.HfSettingsUpdate):
    """Persist ``HF_ENDPOINT`` / ``HF_TOKEN`` into the per-user config file.

    Also applies them to ``os.environ`` and an already-imported
    ``huggingface_hub`` so the next download uses them without a restart.
    """
    from ..config import set_hf_settings

    return set_hf_settings(patch.endpoint, patch.token)


@router.get("/captures", response_model=models.CaptureSettingsResponse)
async def get_capture_settings_endpoint(db: Session = Depends(get_db)):
    return settings_service.get_capture_settings(db)


@router.put("/captures", response_model=models.CaptureSettingsResponse)
async def update_capture_settings_endpoint(
    patch: models.CaptureSettingsUpdate,
    db: Session = Depends(get_db),
):
    from ..backends import stt_language_error

    changes = patch.model_dump(exclude_unset=True)
    if "stt_model" in changes or "language" in changes:
        saved = settings_service.get_capture_settings(db)
        problem = stt_language_error(
            changes.get("stt_model") or saved.stt_model,
            changes["language"] if "language" in changes else saved.language,
        )
        if problem:
            raise HTTPException(status_code=400, detail=problem)
    return settings_service.update_capture_settings(db, changes)


@router.get("/generation", response_model=models.GenerationSettingsResponse)
async def get_generation_settings_endpoint(db: Session = Depends(get_db)):
    return settings_service.get_generation_settings(db)


@router.put("/generation", response_model=models.GenerationSettingsResponse)
async def update_generation_settings_endpoint(
    patch: models.GenerationSettingsUpdate,
    db: Session = Depends(get_db),
):
    return settings_service.update_generation_settings(db, patch.model_dump(exclude_unset=True))
