import os
import sys
from pathlib import Path


MODEL_DIRS = {
    "clip_base": "clip_cache",
    "clip_large": "clip_large_cache",
    "wd14": "wd14_tagger_cache",
}


def app_root():
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def models_root():
    override = os.environ.get("CYBERVAULT_MODELS_DIR")
    if override:
        return Path(override).expanduser()
    return app_root() / "models"


def model_dir(model_type):
    return models_root() / MODEL_DIRS[model_type]
