"""
Reproducibility helpers: deterministic seeding and run provenance.

Scientific rigor: every notebook calls `set_all_seeds()` at the top and
`provenance()` to stamp results with the exact code/version/hardware state,
so any figure can be traced back to the environment that produced it.
"""
from __future__ import annotations
import os, sys, json, platform, random, subprocess, hashlib
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import config


def set_all_seeds(seed: int | None = None) -> int:
    """Seed python, numpy and torch; force deterministic algorithms where cheap."""
    seed = config.SEED if seed is None else seed
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # Greedy decoding is already deterministic; these make matmul stable too.
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:
        pass
    return seed


def _pip_freeze() -> str:
    try:
        out = subprocess.check_output(
            [sys.executable, "-m", "pip", "freeze"], text=True, stderr=subprocess.DEVNULL
        )
        return out
    except Exception as e:  # pragma: no cover
        return f"<pip freeze failed: {e}>"


def provenance(extra: dict | None = None) -> dict:
    """Return a JSON-serialisable snapshot of the run environment."""
    try:
        import torch
        torch_info = {
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "cuda": torch.version.cuda,
        }
    except Exception:
        torch_info = {}
    freeze = _pip_freeze()
    prov = {
        # NOTE: timestamp is UTC and recorded once per run for the appendix.
        "utc_time": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "executable": sys.executable,
        "platform": platform.platform(),
        "hostname": platform.node(),
        "seed": config.SEED,
        "pip_freeze_sha256": hashlib.sha256(freeze.encode()).hexdigest(),
        **torch_info,
    }
    if extra:
        prov.update(extra)
    return prov


def save_json(obj, path: str | Path, indent: int = 2) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=indent, default=str)
    return path


def load_json(path: str | Path):
    with open(path) as f:
        return json.load(f)
