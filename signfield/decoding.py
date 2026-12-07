"""Restore the canonical replica order and aggregate user bits."""

from dataclasses import dataclass

import torch

from .watermark import UserCode


def canonical_replicas(logits, valid_mask, code: UserCode):
    """Gather user positions and reverse their sign flips as in Eq. (14)."""
    votes = logits.reshape(-1)[code.positions] * code.flips
    valid = valid_mask.expand_as(logits).reshape(-1)[code.positions] > 0.5
    return votes, valid


def _aggregate(votes, weights, bit_indices, length):
    value_sum = votes.new_zeros(length).scatter_add_(0, bit_indices, votes * weights)
    weight_sum = votes.new_zeros(length).scatter_add_(0, bit_indices, weights)
    return value_sum, weight_sum


@dataclass(frozen=True)
class VoteConfig:
    mode: str = "soft"
    low: float = 0.01
    high: float = 0.298
    power: float = 1.0
    clip: float = 0.0
    fallback: bool = True

    def __post_init__(self):
        if self.mode not in {"legacy", "hard", "soft"}:
            raise ValueError(f"Unknown vote mode: {self.mode}")
        if self.low < 0 or self.high <= self.low or self.power <= 0 or self.clip < 0:
            raise ValueError("Vote thresholds, power, and clipping must define valid weights.")


@dataclass
class DecodedMessage:
    bits: torch.Tensor
    valid_bits: torch.Tensor
    keep_ratio: float
    fallback_bits: int

    def score(self, target):
        correct = (self.bits == target.to(self.bits.device, dtype=torch.bool)) & self.valid_bits
        matches = int(correct.sum().item())
        valid = int(self.valid_bits.sum().item())
        return matches / max(valid, 1), matches, valid

    def bit_string(self):
        return "".join(
            str(int(bit)) if valid else "?"
            for bit, valid in zip(self.bits.tolist(), self.valid_bits.tolist())
        )


@torch.no_grad()
def decode_message(logits, aligned, valid_mask, code: UserCode, config=VoteConfig()):
    """Decode one sample without access to the embedded message."""
    votes, valid = canonical_replicas(logits, valid_mask, code)
    votes = votes.float()
    if config.clip > 0:
        votes = votes.clamp(-config.clip, config.clip)

    length = code.xor_bits.numel()
    bit_indices = torch.arange(votes.numel(), device=votes.device) % length
    keep = valid
    weights = valid.to(votes.dtype)
    if config.mode != "legacy":
        magnitude = aligned.reshape(-1)[code.positions].abs().float()
        keep = valid & (magnitude >= config.low)
        weights = keep.to(votes.dtype)
        if config.mode == "soft":
            weights = weights * ((magnitude - config.low) / (config.high - config.low)).clamp(
                0, 1
            ).pow(config.power)

    sums, counts = _aggregate(votes, weights, bit_indices, length)
    fallback_count = 0
    if config.fallback and config.mode != "legacy":
        raw_sums, raw_counts = _aggregate(votes, valid.to(votes.dtype), bit_indices, length)
        fallback = (counts <= 1e-6) & (raw_counts > 0)
        sums = torch.where(fallback, raw_sums, sums)
        counts = torch.where(fallback, raw_counts, counts)
        fallback_count = int(fallback.sum().item())

    bits = (sums > 0) ^ code.xor_bits
    keep_ratio = float((keep.sum() / valid.sum().clamp_min(1)).item())
    return DecodedMessage(bits, counts > 1e-6, keep_ratio, fallback_count)
