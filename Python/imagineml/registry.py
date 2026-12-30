import json
from pathlib import Path

from huggingface_hub.constants import HF_HUB_CACHE

ROOT = Path(__file__).resolve().parents[2]
MANIFESTS = json.loads((ROOT / "Configurations" / "models.json").read_text())


def snapshot(repo: str) -> str | None:
    """Cached snapshot directory for refs/main. Partial (e.g. fp16-only) snapshots are fine. Never downloads."""
    base = Path(HF_HUB_CACHE) / f"models--{repo.replace('/', '--')}"
    ref = base / "refs" / "main"
    path = base / "snapshots" / ref.read_text().strip() if ref.is_file() else None
    return str(path) if path and path.is_dir() else None


def local_path(model_id: str) -> str | None:
    return snapshot(MANIFESTS[model_id]["repo"])


def describe() -> list[dict]:
    out = []
    for model_id, manifest in MANIFESTS.items():
        path = local_path(model_id)
        size = 0
        if path:
            size = sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file())
        out.append({"id": model_id, "installed": size > 1e8, "size_bytes": size, **manifest})
    return out
