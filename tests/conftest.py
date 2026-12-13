from pathlib import Path
import shutil
import uuid

import pytest

from scout_agent import config
from scout_agent.tools import jobs_api


@pytest.fixture(autouse=True)
# pyrefly: ignore[bad-return]
def isolate_env_and_cache(monkeypatch: pytest.MonkeyPatch) -> Path:
    """Isolate every test from .env settings and the on-disk .cache/ directory."""
    cache_dir = Path(".pytest_cache") / f"jobs_cache_{uuid.uuid4().hex[:8]}"
    cache_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(jobs_api, "_CACHE_DIR", cache_dir)
    monkeypatch.setattr(jobs_api, "JOBS_PROVIDER", "jobicy")
    monkeypatch.setattr(jobs_api, "ADZUNA_APP_ID", None)
    monkeypatch.setattr(jobs_api, "ADZUNA_APP_KEY", None)
    monkeypatch.setattr(jobs_api, "ADZUNA_COUNTRY", "us")

    monkeypatch.setattr(config, "JOBS_PROVIDER", "jobicy")
    monkeypatch.setattr(config, "ADZUNA_APP_ID", None)
    monkeypatch.setattr(config, "ADZUNA_APP_KEY", None)
    monkeypatch.setattr(config, "ADZUNA_COUNTRY", "us")

    try:
        yield cache_dir
    finally:
        shutil.rmtree(cache_dir, ignore_errors=True)
