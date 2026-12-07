"""Write generated shards, checkpoints, and cache entries atomically."""

import json
import os
import tempfile
from pathlib import Path

import torch


def _atomic_write(path, write):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        write(temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def save_tensor_file(path, payload):
    _atomic_write(path, lambda temporary: torch.save(payload, temporary))


def save_json(path, payload):
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    _atomic_write(path, lambda temporary: temporary.write_text(text, encoding="utf-8"))
