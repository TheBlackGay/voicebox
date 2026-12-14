"""Tests for the HuggingFace download accelerator settings.

The Settings UI writes these through GET/PUT /settings/huggingface, which
persist into the per-user config file's ``env`` map
(``~/.voicebox/config.json``) and apply them to a running ``huggingface_hub``.

Usage:
    python -m pytest backend/tests/test_hf_settings.py -v
"""

import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from backend import config


@pytest.fixture
def hf_env(tmp_path, monkeypatch):
    """Point the user config at a temp file and clear the HF env vars."""
    monkeypatch.setenv("VOICEBOX_CONFIG_FILE", str(tmp_path / "config.json"))
    monkeypatch.delenv("HF_ENDPOINT", raising=False)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    return tmp_path


def test_get_hf_settings_defaults(hf_env):
    assert config.get_hf_settings() == {"endpoint": "", "token": ""}


def test_get_hf_settings_falls_back_to_environment(hf_env, monkeypatch):
    monkeypatch.setenv("HF_ENDPOINT", "https://hf-mirror.com")
    monkeypatch.setenv("HF_TOKEN", "hf_env_token")
    assert config.get_hf_settings() == {
        "endpoint": "https://hf-mirror.com",
        "token": "hf_env_token",
    }


def test_set_hf_settings_persists_and_preserves_other_keys(hf_env):
    cfg = hf_env / "config.json"
    cfg.write_text(json.dumps({"env": {"OTHER_VAR": "keep"}, "other": 1}), encoding="utf-8")

    result = config.set_hf_settings("https://hf-mirror.com", "hf_abc")

    assert result == {"endpoint": "https://hf-mirror.com", "token": "hf_abc"}
    data = json.loads(cfg.read_text(encoding="utf-8"))
    assert data["env"] == {
        "OTHER_VAR": "keep",
        "HF_ENDPOINT": "https://hf-mirror.com",
        "HF_TOKEN": "hf_abc",
    }
    assert data["other"] == 1
    # Applied to the process environment immediately…
    assert os.environ["HF_ENDPOINT"] == "https://hf-mirror.com"
    assert os.environ["HF_TOKEN"] == "hf_abc"
    # …and readable back from the file alone.
    del os.environ["HF_ENDPOINT"]
    del os.environ["HF_TOKEN"]
    assert config.get_hf_settings() == {
        "endpoint": "https://hf-mirror.com",
        "token": "hf_abc",
    }


def test_set_hf_settings_empty_clears(hf_env):
    config.set_hf_settings("https://hf-mirror.com", "hf_abc")

    result = config.set_hf_settings("", None)

    assert result == {"endpoint": "", "token": ""}
    data = json.loads((hf_env / "config.json").read_text(encoding="utf-8"))
    assert data["env"] == {}
    assert "HF_ENDPOINT" not in os.environ
    assert "HF_TOKEN" not in os.environ


def test_hub_constants_updated_without_restart(hf_env):
    pytest.importorskip("huggingface_hub")
    import huggingface_hub
    from huggingface_hub import constants as hf_constants, file_download as hf_file_download
    from huggingface_hub.file_download import hf_hub_url

    config.set_hf_settings("https://hf-mirror.com", "hf_abc")
    assert hf_constants.ENDPOINT == "https://hf-mirror.com"
    assert hf_constants.HF_TOKEN == "hf_abc"
    # The resolve-URL template is bound at import time in several modules; a
    # live switch must refresh every binding or downloads keep the old host.
    template = "https://hf-mirror.com/{repo_id}/resolve/{revision}/{filename}"
    assert template == hf_constants.HUGGINGFACE_CO_URL_TEMPLATE
    assert template == hf_file_download.HUGGINGFACE_CO_URL_TEMPLATE
    assert template == huggingface_hub.HUGGINGFACE_CO_URL_TEMPLATE
    url = hf_hub_url("org/repo", "model.safetensors", revision="main")
    assert url.startswith("https://hf-mirror.com/org/repo/resolve/main/")

    config.set_hf_settings("", "")
    assert hf_constants.ENDPOINT == "https://huggingface.co"
    assert hf_constants.HF_TOKEN is None
    assert hf_file_download.HUGGINGFACE_CO_URL_TEMPLATE.startswith("https://huggingface.co/")
    assert hf_hub_url("org/repo", "model.safetensors", revision="main").startswith(
        "https://huggingface.co/org/repo/resolve/main/"
    )


def test_settings_routes_round_trip(hf_env):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from backend.routes.settings import router as settings_router

    app = FastAPI()
    app.include_router(settings_router)
    client = TestClient(app)

    r = client.get("/settings/huggingface")
    assert r.status_code == 200
    assert r.json() == {"endpoint": "", "token": ""}

    r = client.put(
        "/settings/huggingface",
        json={"endpoint": "https://hf-mirror.com", "token": "hf_x"},
    )
    assert r.status_code == 200
    assert r.json() == {"endpoint": "https://hf-mirror.com", "token": "hf_x"}

    r = client.get("/settings/huggingface")
    assert r.json() == {"endpoint": "https://hf-mirror.com", "token": "hf_x"}
