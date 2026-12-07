"""Mask-aware SAE-Net objectives and affine supervision from attack parameters."""

import math
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from .attacks import NON_GEOMETRIC_ATTACKS
from .models import SAEOutput

_IDENTITY_ATTACKS = ("identity", *NON_GEOMETRIC_ATTACKS)


def _parameter(params, *names, default=None):
    for name in names:
        if name in params and params[name] is not None:
            return float(params[name])
    return default


def affine_target(attack, default_size, *, legacy=False):
    """Map aligned output coordinates to distorted input coordinates for grid_sample."""
    name = attack["type"]
    params = attack["params"]
    size = int(attack["pixel_size"] or default_size)
    half_span = max(size - 1, 1) / 2
    if name in _IDENTITY_ATTACKS:
        return ((1, 0, 0), (0, 1, 0))
    if name == "rot":
        angle = _parameter(params, "angle_deg", "angle", "rot_deg", "rot", "deg", "rotation")
        if angle is not None:
            cosine, sine = math.cos(math.radians(angle)), math.sin(math.radians(angle))
            return ((cosine, sine, 0), (-sine, cosine, 0))
    elif name == "trans":
        x = _parameter(params, "tx_px", "tx")
        y = _parameter(params, "ty_px", "ty")
        if x is not None and y is not None:
            direction = -1 if legacy else 1
            return ((1, 0, direction * x / half_span), (0, 1, direction * y / half_span))
    elif name == "scale":
        scale = _parameter(params, "scale", "scale_factor", "s")
        if scale is not None and scale > 0:
            if legacy:
                return ((1 / scale, 0, 0), (0, 1 / scale, 0))
            side = _parameter(params, "resized_side_px", default=max(1, int(size * scale)))
            offset = _parameter(params, "offset_px")
            if offset is None:
                offset = (size - side) // 2 if side < size else -round((side - size) / 2)
            factor = side / size
            shift = ((side - size) / 2 + offset) / half_span
            return ((factor, 0, shift), (0, factor, shift))
    elif name == "shear":
        x = math.tan(math.radians(_parameter(params, "shear_x_deg", "sx", default=0)))
        y = math.tan(math.radians(_parameter(params, "shear_y_deg", "sy", default=0)))
        if legacy:
            det = 1 - x * y
            det = math.copysign(max(abs(det), 1e-6), det)
            return ((1 / det, -x / det, 0), (-y / det, 1 / det, 0))
        # Torchvision applies x-shear followed by y-shear.
        return ((1, -x, 0), (-y, 1 + x * y, 0))
    elif name == "randcr":
        x = _parameter(params, "x0_px", "x0")
        y = _parameter(params, "y0_px", "y0")
        side = _parameter(params, "crop_size_px", "crop_size")
        if side is None:
            area = _parameter(params, "keep_area")
            if area is None and "keep_area_int" in params:
                area = float(params["keep_area_int"]) / 100
            if area is not None:
                side = round(math.sqrt(area) * size)
        if x is not None and y is not None and side is not None:
            # Resize uses a pixel-center convention. Legacy targets use endpoint alignment.
            scale = (size - 1) / max(side - 1, 1) if legacy else size / max(side, 1)
            shift = scale - 1 if legacy else (scale - 1) * size / (2 * half_span)
            return (
                (scale, 0, shift - scale * x / half_span),
                (0, scale, shift - scale * y / half_span),
            )
    return None


def _geometry_loss(theta, attacks, pixel_size, legacy, weight_theta):
    indices, matrices = [], []
    for i, attack in enumerate(attacks):
        target = affine_target(attack, pixel_size, legacy=legacy)
        if target is not None:
            indices.append(i)
            matrices.append(target)
    if not indices:
        return theta.new_zeros(())

    pred = theta[indices]
    target = theta.new_tensor(matrices)
    if not legacy:
        return weight_theta * (pred - target).square().sum(dim=(1, 2)).mean()

    loss = weight_theta * F.smooth_l1_loss(pred, target)
    # The experimental trainer regularized rigid transforms and scale/shear groups.
    names = [attacks[i]["type"] for i in indices]
    rigid = [i for i, name in enumerate(names) if name in (*_IDENTITY_ATTACKS, "rot", "trans")]
    matrix = pred[:, :, :2]
    if rigid:
        rigid_matrices = matrix[rigid]
        gram = rigid_matrices.transpose(-1, -2) @ rigid_matrices
        identity = torch.eye(2, device=theta.device, dtype=theta.dtype)
        loss = loss + 0.01 * (gram - identity).square().mean()
    for group in (
        rigid,
        [i for i, name in enumerate(names) if name == "scale"],
        [i for i, name in enumerate(names) if name == "shear"],
    ):
        if group:
            det = torch.linalg.det(matrix[group])
            expected = torch.linalg.det(target[group, :, :2])
            loss = loss + 0.01 * (det - expected).square().mean()
    return loss


def _weighted_mean(values, mask):
    return (values * mask).sum() / (mask.sum() + 1e-6)


@dataclass(frozen=True)
class SAELoss:
    objective: str = "paper"
    weight_align: float = 6.0
    weight_theta: float = 0.5
    weight_user: float = 0.5
    weight_suppress: float = 0.5

    def __call__(self, output: SAEOutput, signs, anchor, mask, attacks, pixel_size):
        valid = output.valid_mask.detach()
        anchor_weight = mask * valid
        user_weight = (1 - mask) * valid
        anchor_label = (anchor.expand_as(output.aligned) + 1) / 2
        anchor_bce = F.binary_cross_entropy_with_logits(
            output.aligned, anchor_label, reduction="none"
        )
        user_bce = F.binary_cross_entropy_with_logits(
            output.logits, (signs + 1) / 2, reduction="none"
        )
        align = self.weight_align * _weighted_mean(anchor_bce, anchor_weight)
        user = self.weight_user * _weighted_mean(user_bce, user_weight)
        legacy = self.objective == "legacy"
        geometry = _geometry_loss(output.theta, attacks, pixel_size, legacy, self.weight_theta)
        if legacy:
            margin = F.relu(1 - output.logits.abs()).square()
            return (
                align
                + user
                + 0.1 * self.weight_user * _weighted_mean(margin, user_weight)
                + geometry
            )

        suppression = _weighted_mean(output.logits.square(), anchor_weight)
        return align + user + geometry + self.weight_suppress * suppression
