"""Project paths and model-cache configuration."""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def data_dir() -> Path:
    return Path(os.environ.get("HWMIMIC_DATA", PROJECT_ROOT / "data"))


def models_dir() -> Path:
    return Path(os.environ.get("HWMIMIC_MODELS", PROJECT_ROOT / ".models"))


def configure_hf() -> None:
    """Point Hugging Face caches at the project drive. Call before importing transformers/diffusers."""
    os.environ["HF_HOME"] = str(models_dir() / "hf")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
