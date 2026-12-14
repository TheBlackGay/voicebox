"""
Configuration module for voicebox backend.

Handles data directory configuration for production bundling.
"""

import json
import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)

# Allow users to override the HuggingFace model download directory.
# Set VOICEBOX_MODELS_DIR to an absolute path before starting the server.
# This sets HF_HUB_CACHE so all huggingface_hub downloads go to that path.
_custom_models_dir = os.environ.get("VOICEBOX_MODELS_DIR")
if _custom_models_dir:
    os.environ["HF_HUB_CACHE"] = _custom_models_dir
    logger.info("Model download path set to: %s", _custom_models_dir)

# Default data directory (used in development)
_data_dir = Path("data").resolve()


def _path_relative_to_any_data_dir(path: Path) -> Path | None:
    """Extract the path within a data dir from an absolute or relative path."""
    parts = path.parts
    for idx, part in enumerate(parts):
        if part != "data":
            continue

        tail = parts[idx + 1 :]
        if tail:
            return Path(*tail)
        return Path()

    return None


def set_data_dir(path: str | Path):
    """
    Set the data directory path.

    Args:
        path: Path to the data directory
    """
    global _data_dir
    _data_dir = Path(path).resolve()
    _data_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Data directory set to: %s", _data_dir)


def get_data_dir() -> Path:
    """
    Get the data directory path.

    Returns:
        Path to the data directory
    """
    return _data_dir


def get_config_file() -> Path:
    """Path to the per-user config file (``~/.voicebox/config.json``).

    ``VOICEBOX_CONFIG_FILE`` overrides the location (used by tests and dev).
    """
    override = os.environ.get("VOICEBOX_CONFIG_FILE")
    if override:
        return Path(override).expanduser()
    return Path.home() / ".voicebox" / "config.json"


def load_user_config() -> None:
    """Load the per-user config file into ``os.environ``.

    The file lives at ``~/.voicebox/config.json`` — outside the read-only app
    bundle — and holds an ``env`` map applied as environment variables, e.g.::

        {"env": {"HF_TOKEN": "hf_xxx", "HF_ENDPOINT": "https://hf-mirror.com"}}

    These are applied before torch / huggingface_hub initialize so download
    acceleration (HF_TOKEN / HF_ENDPOINT) works from the packaged app.
    """
    config_file = get_config_file()
    if not config_file.exists():
        return
    try:
        with open(config_file, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError) as e:
        logger.warning("Failed to read user config %s: %s", config_file, e)
        return
    env_map = data.get("env") if isinstance(data, dict) else None
    if not isinstance(env_map, dict):
        logger.warning("User config %s has no 'env' object", config_file)
        return
    for key, value in env_map.items():
        if isinstance(value, str) and value:
            os.environ[key] = value
    logger.info("Loaded user config from: %s", config_file)


# HuggingFace download accelerator. ``HF_ENDPOINT`` points huggingface_hub at
# a mirror (e.g. https://hf-mirror.com) and ``HF_TOKEN`` authenticates gated
# models. Both live in the same per-user config file ``env`` map that
# :func:`load_user_config` applies at startup; the Settings UI reads and
# writes them through :func:`get_hf_settings` / :func:`set_hf_settings`.
HF_ENDPOINT_DEFAULT = "https://huggingface.co"


def _read_config_data() -> dict:
    """Read the per-user config JSON, returning ``{}`` when missing/broken."""
    config_file = get_config_file()
    if not config_file.exists():
        return {}
    try:
        with open(config_file, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError) as e:
        logger.warning("Failed to read user config %s: %s", config_file, e)
        return {}
    return data if isinstance(data, dict) else {}


def _write_config_data(data: dict) -> None:
    """Atomically write the per-user config JSON."""
    config_file = get_config_file()
    config_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = config_file.with_name(config_file.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.write("\n")
    tmp.replace(config_file)


def get_hf_settings() -> dict:
    """Current HuggingFace accelerator settings: ``{"endpoint": ..., "token": ...}``.

    The config file (``~/.voicebox/config.json`` ``env`` map) wins; falling
    back to the process environment so shell-exported values still show up.
    """
    env_map = _read_config_data().get("env")
    env_map = env_map if isinstance(env_map, dict) else {}
    return {
        "endpoint": str(env_map.get("HF_ENDPOINT") or os.environ.get("HF_ENDPOINT") or ""),
        "token": str(env_map.get("HF_TOKEN") or os.environ.get("HF_TOKEN") or ""),
    }


def set_hf_settings(endpoint: str | None, token: str | None) -> dict:
    """Persist ``HF_ENDPOINT`` / ``HF_TOKEN`` into the per-user config file.

    ``None`` or an empty string clears the value (restoring the default
    huggingface.co endpoint and no token). The new values also go into
    ``os.environ`` immediately, and when huggingface_hub is already imported
    its module constants are updated too, so the next download picks them up
    without an app restart.
    """
    data = _read_config_data()
    env_map = data.get("env")
    env_map = dict(env_map) if isinstance(env_map, dict) else {}
    for key, value in (("HF_ENDPOINT", endpoint), ("HF_TOKEN", token)):
        value = (value or "").strip()
        if value:
            env_map[key] = value
            os.environ[key] = value
        else:
            env_map.pop(key, None)
            os.environ.pop(key, None)
    data["env"] = env_map
    _write_config_data(data)
    _apply_hf_settings_to_hub()
    logger.info("Saved HuggingFace settings to %s", get_config_file())
    return get_hf_settings()


# Shape of huggingface_hub's resolve-URL template; the host prefix is what
# the accelerator settings swap out.
_HF_URL_TEMPLATE_SUFFIX = "/{repo_id}/resolve/{revision}/{filename}"


def _apply_hf_settings_to_hub() -> None:
    """Push the new endpoint/token into an already-imported huggingface_hub.

    ``huggingface_hub.constants`` builds ``ENDPOINT`` and
    ``HUGGINGFACE_CO_URL_TEMPLATE`` from ``HF_ENDPOINT`` at import time, and
    ``file_download`` (plus the package top level) binds the template name
    locally — patching only ``constants.ENDPOINT`` would leave download URLs
    pointing at the old host. Refresh every binding so a running server picks
    the change up without a restart. The token needs no patching: hf_hub 0.36
    reads ``HF_TOKEN`` from the environment per request.
    """
    try:
        import huggingface_hub
        from huggingface_hub import constants as hf_constants, file_download as hf_file_download
    except ImportError:
        return
    endpoint = (os.environ.get("HF_ENDPOINT") or HF_ENDPOINT_DEFAULT).rstrip("/")
    template = endpoint + _HF_URL_TEMPLATE_SUFFIX
    hf_constants.ENDPOINT = endpoint
    hf_constants.HUGGINGFACE_CO_URL_TEMPLATE = template
    hf_file_download.HUGGINGFACE_CO_URL_TEMPLATE = template
    huggingface_hub.HUGGINGFACE_CO_URL_TEMPLATE = template
    hf_constants.HF_TOKEN = os.environ.get("HF_TOKEN") or None


def to_storage_path(path: str | Path) -> str:
    """Convert a filesystem path to a DB-safe path relative to the data dir."""
    resolved_path = Path(path).resolve()

    try:
        return str(resolved_path.relative_to(_data_dir))
    except ValueError:
        pass

    relative_to_any_data_dir = _path_relative_to_any_data_dir(resolved_path)
    if relative_to_any_data_dir is not None:
        return str(relative_to_any_data_dir)

    return str(resolved_path)


def resolve_storage_path(path: str | Path | None) -> Path | None:
    """Resolve a DB-stored path against the configured data dir."""
    if path is None:
        return None

    stored_path = Path(path)
    # Empty paths (e.g. failed generations) must not resolve to the data
    # dir itself, which exists and would defeat the callers' 404 guards.
    # Path("") is truthy, so check parts rather than the raw value.
    if not stored_path.parts:
        return None
    if stored_path.is_absolute():
        rebased_path = _path_relative_to_any_data_dir(stored_path)
        if rebased_path is not None:
            candidate = (_data_dir / rebased_path).resolve()
            if candidate.exists() or not stored_path.exists():
                return candidate

        return stored_path

    # 0.3.0 records sometimes stored relative paths with the data-dir name
    # baked in (e.g. "data/profiles/..."). Joining those directly with
    # _data_dir produces a spurious "<data_dir>/data/profiles/..." nest.
    if stored_path.parts and stored_path.parts[0] == "data":
        stored_path = Path(*stored_path.parts[1:]) if len(stored_path.parts) > 1 else Path()

    return (_data_dir / stored_path).resolve()


def get_db_path() -> Path:
    """Get database file path."""
    return _data_dir / "voicebox.db"


def get_profiles_dir() -> Path:
    """Get profiles directory path."""
    path = _data_dir / "profiles"
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_generations_dir() -> Path:
    """Get generations directory path."""
    path = _data_dir / "generations"
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_captures_dir() -> Path:
    """Get captures directory path."""
    path = _data_dir / "captures"
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_cache_dir() -> Path:
    """Get cache directory path."""
    path = _data_dir / "cache"
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_models_dir() -> Path:
    """Get models directory path."""
    path = _data_dir / "models"
    path.mkdir(parents=True, exist_ok=True)
    return path


# Voicebox Cloud (backup & sync). Two hosts: the web app owns auth + device
# pairing (voicebox.sh), the API owns sync + account endpoints
# (api.voicebox.sh). Override both for local development, e.g.
# VOICEBOX_CLOUD_URL=http://localhost:17592 VOICEBOX_CLOUD_API_URL=http://localhost:17593
def get_cloud_web_url() -> str:
    """Base URL of the Voicebox Cloud web app (auth + /connect + exchange)."""
    return os.environ.get("VOICEBOX_CLOUD_URL", "https://voicebox.sh").rstrip("/")


def get_cloud_api_url() -> str:
    """Base URL of the Voicebox Cloud API (bearer-authenticated sync/account)."""
    return os.environ.get("VOICEBOX_CLOUD_API_URL", "https://api.voicebox.sh").rstrip("/")


# Cloud is off by default until the service is deployed. VOICEBOX_CLOUD_ENABLED=1
# (or true/yes/on) turns on the /cloud routes and the Settings → General section;
# the desktop sidecar inherits the launcher's environment, so the same variable
# works for a shipped build without a rebuild. Read per request, not at import,
# so a test or a long-lived process sees the current value.
def is_cloud_enabled() -> bool:
    """Whether Voicebox Cloud login/sync is enabled for this backend."""
    return os.environ.get("VOICEBOX_CLOUD_ENABLED", "").strip().lower() in ("1", "true", "yes", "on")


# Engines still under evaluation stay out of the app, the API and the model
# list unless VOICEBOX_EXPERIMENTAL_ENGINES names them (comma-separated, e.g.
# "zonos3"). Like VOICEBOX_CLOUD_ENABLED it is read per call, and the desktop
# sidecar inherits it from the launcher's environment.
def experimental_engines() -> frozenset[str]:
    """Experimental TTS engines switched on for this backend."""
    raw = os.environ.get("VOICEBOX_EXPERIMENTAL_ENGINES", "")
    return frozenset(name.strip().lower() for name in raw.split(",") if name.strip())
