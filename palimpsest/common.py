"""Shared infrastructure: model loading, hashing, seeding, paths."""

import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch

MODEL_ID = "Qwen/Qwen2.5-1.5B"
ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
DATA = ROOT / "data"
GOLDEN = DATA / "golden"
CALIBRATION = DATA / "calibration"


def set_seed(seed: int = 0) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_model(dtype=torch.float32, attn_implementation: str = "eager", device=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = device or pick_device()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=dtype,
        attn_implementation=attn_implementation,
    )
    model.eval().to(device)
    return model, tokenizer, device


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def model_file_hashes() -> dict:
    from huggingface_hub import snapshot_download

    snap = Path(snapshot_download(MODEL_ID))
    out = {}
    for name in ("model.safetensors", "config.json", "tokenizer.json"):
        p = snap / name
        if p.exists():
            out[name] = sha256_file(p)
    out["snapshot_path"] = str(snap)
    return out


def save_report(name: str, payload: dict) -> Path:
    REPORTS.mkdir(exist_ok=True)
    path = REPORTS / name
    with open(path, "w") as f:
        json.dump(payload, f, indent=2, default=float)
    return path
