"""Optional local affine refinement using anchor and replica consistency."""

import math
from itertools import product

import torch

from .decoding import canonical_replicas
from .models import SAEOutput


def _offsets(radius, step):
    count = round(radius / step)
    return [i * step for i in range(-count, count + 1)]


def _candidates(attack, initial: SAEOutput, shear_y):
    height, width = initial.aligned.shape[-2:]
    if attack == "rot":
        predicted = math.degrees(math.atan2(initial.theta[0, 1, 0], initial.theta[0, 0, 0]))
        for offset in _offsets(4 if abs(predicted) > 10 else 1, 0.01):
            angle = math.radians(offset)
            c, s = math.cos(angle), math.sin(angle)
            yield ((c, -s, 0), (s, c, 0), (0, 0, 1))
    elif attack == "scale":
        for offset in _offsets(0.06, 0.002):
            scale = 1 + offset
            yield ((scale, 0, 0), (0, scale, 0), (0, 0, 1))
    elif attack == "trans":
        shifts = _offsets(2, 0.25)
        for x, y in product(shifts, repeat=2):
            yield ((1, 0, 2 * x / (width - 1)), (0, 1, 2 * y / (height - 1)), (0, 0, 1))
    elif attack == "randcr":
        shifts = _offsets(6, 0.5)
        for offset, x, y in product(_offsets(0.10, 0.01), shifts, shifts):
            scale = 1 + offset
            yield (
                (scale, 0, scale * 2 * x / (width - 1)),
                (0, scale, scale * 2 * y / (height - 1)),
                (0, 0, 1),
            )
    elif attack == "shear":
        for offset in _offsets(0.06, 0.003):
            if shear_y:
                yield ((1, 0, 0), (offset, 1, 0), (0, 0, 1))
            else:
                yield ((1, offset, 0), (0, 1, 0), (0, 0, 1))


def _score(output, anchor, mask, code):
    weight = mask * output.valid_mask
    agreement = (output.aligned.tanh() * anchor * weight).sum() / weight.sum().clamp_min(1)
    votes, valid = canonical_replicas(output.logits, output.valid_mask, code)
    bit_count = code.xor_bits.numel()
    indices = torch.arange(votes.numel(), device=votes.device) % bit_count
    weight = valid.to(votes.dtype)
    sums = votes.new_zeros(bit_count).scatter_add_(0, indices, votes * weight)
    counts = votes.new_zeros(bit_count).scatter_add_(0, indices, weight)
    redundancy = (sums.abs() / counts.clamp_min(1)).mean()
    confidence = (votes.abs() * weight).sum() / weight.sum().clamp_min(1)
    return float((3 * agreement + 0.5 * redundancy + 0.1 * confidence).item())


@torch.no_grad()
def refine_alignment(model, latent, mask, code, initial, attack):
    """Search around SAN's affine estimate with a score independent of message labels."""
    best = initial
    best_score = _score(initial, model.S_anchor_tmpl, mask, code)
    axes = (False, True) if attack == "shear" else (False,)
    for shear_y in axes:
        base = best.theta
        for matrix in _candidates(attack, best, shear_y):
            theta = base @ base.new_tensor(matrix)
            output = model.align_and_decode(latent, mask, theta)
            score = _score(output, model.S_anchor_tmpl, mask, code)
            if score > best_score + 1e-6:
                best, best_score = output, score
    return best
