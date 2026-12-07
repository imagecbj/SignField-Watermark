"""Stream generated and original experiment shards into SAE-Net training."""

import json
import random
import re
from pathlib import Path

import torch
from torch.utils.data import IterableDataset, get_worker_info

from .attacks import ALL_ATTACKS
from .watermark import UserCode

CONFIG_FILE = "dataset_config.json"
_ATTACK_ALIASES = {
    "clean": "identity",
    "rotation": "rot",
    "translation": "trans",
    "translate": "trans",
    "s&pnoise": "spnoise",
    "salt": "spnoise",
    "jpg": "jpeg",
    "gaussianblur": "gaublur",
    "gaussian_blur": "gaublur",
    "medianblur": "medblur",
    "median_blur": "medblur",
    "bright": "brightness",
}
_NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"


def attack_metadata(raw):
    """Normalize saved attack dictionaries, JSON, and older text labels."""
    if isinstance(raw, str) and raw.lstrip().startswith("{"):
        raw = json.loads(raw)
    if isinstance(raw, dict):
        label = raw.get("type", raw.get("attack", "other"))
        size = raw.get("pixel_size")
        params = raw.get("params", raw)
    else:
        label = str(raw or "other")
        size = None
        params = {
            name.lower(): float(value)
            for name, value in re.findall(r"([a-zA-Z][\w]*)\s*=\s*(" + _NUMBER + ")", label)
        }
    head = str(label).lower().partition(":")[0].strip()
    attack = _ATTACK_ALIASES.get(head, head)
    if attack not in ALL_ATTACKS:
        candidates = (*_ATTACK_ALIASES, *ALL_ATTACKS)
        name = next((candidate for candidate in candidates if candidate in head), "other")
        attack = _ATTACK_ALIASES.get(name, name)
    if attack == "rot" and not any(
        k in params for k in ("angle", "angle_deg", "rot_deg", "rot", "deg", "rotation")
    ):
        match = re.search(_NUMBER, str(label).partition(":")[2] or str(label))
        if match:
            params = {**params, "angle_deg": float(match.group())}
    return {"type": attack, "params": params, "pixel_size": size}


def read_config(root):
    path = Path(root) / CONFIG_FILE
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def read_shard(path):
    shard = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(shard, dict):
        shard = shard.get("data", shard.get("samples", list(shard.values())))
    if not isinstance(shard, (list, tuple)) or any(not isinstance(row, dict) for row in shard):
        raise ValueError(f"Expected a shard of latent sample dictionaries in {path}.")
    return shard


def _sample_fields(sample):
    z_prime = sample["z_prime"].reshape(-1, *sample["z_prime"].shape[-2:])
    signs = sample["S"].reshape_as(z_prime)
    mask = sample["mask_anchor"].reshape(-1, *z_prime.shape[-2:]).bool().expand_as(z_prime)
    uid = sample["uid"].reshape(-1).bool()
    inv_perm = sample["inv_perm"].reshape(-1).long()
    flips = sample.get("sign_flips")
    xor_bits = sample.get("xor_bits")
    if flips is None and xor_bits is None:
        if (sample.get("meta") or {}).get("watermark_format") == "sign-flip":
            raise ValueError("A sign-flip shard is missing its decoding tensors.")
        num_user = int((~mask).sum().item())
        flips = torch.ones(num_user, dtype=torch.int8)
        xor_bits = torch.zeros_like(uid)
    elif flips is None or xor_bits is None:
        raise ValueError("Each sign-flip sample needs both sign_flips and xor_bits.")
    return (
        z_prime,
        signs,
        mask,
        uid,
        UserCode(inv_perm, flips.reshape(-1), xor_bits.reshape(-1).bool()),
    )


class LatentDataset(IterableDataset):
    def __init__(self, data_dir, attacks, seed, epoch):
        super().__init__()
        root = Path(data_dir)
        files = sorted(root.glob("chunk_*.pt")) or sorted(root.glob("*.pt"))
        if not files:
            raise ValueError(f"No latent shards found in {root}.")
        self.files = files
        self.attacks = set(attacks)
        self.seed = seed + epoch

    def __iter__(self):
        files = self.files.copy()
        random.Random(self.seed).shuffle(files)
        worker = get_worker_info()
        if worker:
            files = files[worker.id :: worker.num_workers]
        rng = random.Random(self.seed + (worker.id if worker else 0))
        for path in files:
            samples = read_shard(path)
            indices = list(range(len(samples)))
            rng.shuffle(indices)
            for index in indices:
                sample = samples[index]
                attack = attack_metadata(sample.get("atk_info") or sample.get("atk"))
                if attack["type"] in self.attacks:
                    yield (*_sample_fields(sample), attack)


def collate_samples(samples):
    latents, signs, masks, messages, codes, attacks = zip(*samples)
    return tuple(map(torch.stack, (latents, signs, masks, messages))), codes, attacks


def check_example(sample, layout):
    latent, signs, mask, message, _ = sample[:5]
    anchor = layout.anchor.squeeze(0)
    if latent.shape != anchor.shape or message.numel() != layout.config.user_id_len:
        raise ValueError("Shard dimensions disagree with --latent-size or --user-id-len.")
    if not torch.equal(mask, layout.anchor_mask.squeeze(0).expand_as(anchor)):
        raise ValueError(
            "Shard mask disagrees with the configured mask seed, mode, or anchor threshold."
        )
    if not torch.equal(signs[mask].float(), anchor[mask]):
        raise ValueError("Shard anchor signs disagree with --system-seed.")
