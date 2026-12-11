import os
from pathlib import Path


OFFLINE_ENV_VARS = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
}


def enforce_offline_environment() -> None:
    for key, value in OFFLINE_ENV_VARS.items():
        os.environ[key] = value
    cache_root = Path(os.environ.get("HF_HOME", Path.cwd() / ".hf-home")).expanduser()
    os.environ.setdefault("HF_HOME", str(cache_root.resolve()))
    os.environ.setdefault("TRANSFORMERS_CACHE", str((cache_root / "transformers").resolve()))
    os.environ.setdefault("HF_MODULES_CACHE", str((cache_root / "modules").resolve()))
