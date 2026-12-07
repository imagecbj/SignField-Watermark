"""Pixel-space distortions shared by dataset generation and evaluation."""

import io
import json
import math
import random

import torch
from PIL import Image, ImageEnhance, ImageFilter
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

from .watermark import make_generator

GEOMETRIC_ATTACKS = ("rot", "scale", "trans", "shear", "randcr")
NON_GEOMETRIC_ATTACKS = (
    "noise",
    "jpeg",
    "gaublur",
    "medblur",
    "spnoise",
    "brightness",
    "randdr",
    "resize",
)
PAPER_TRAIN_ATTACKS = ("identity", "noise", *GEOMETRIC_ATTACKS)
ALL_ATTACKS = (*PAPER_TRAIN_ATTACKS, *NON_GEOMETRIC_ATTACKS[1:])

_FIXED_PARAMS = {
    "identity": {},
    "rot": {"angle_deg": 25},
    "scale": {"scale": 0.85},
    "trans": {"tx_px": 30, "ty_px": -25},
    "shear": {"shear_x_deg": 10, "shear_y_deg": 5},
    "randcr": {"keep_area": 0.75, "mode": "seed"},
    "noise": {"sigma": 0.1, "mu": 0.0},
    "jpeg": {"qf": 20},
    "gaublur": {"radius": 4},
    "medblur": {"ksize": 7},
    "spnoise": {"p": 0.05},
    "brightness": {"factor": 4},
    "randdr": {"drop_area": 0.75, "fill": "black", "mode": "seed"},
    "resize": {"scale": 0.25},
}


def parse_attacks(value):
    attacks = [name.strip().lower() for name in value.split(",") if name.strip()]
    attacks = ["spnoise" if name == "s&pnoise" else name for name in attacks]
    if not attacks or set(attacks) - set(ALL_ATTACKS):
        raise ValueError(f"Choose one or more attacks from {', '.join(ALL_ATTACKS)}.")
    return attacks


def parse_overrides(value):
    overrides = json.loads(value)
    if not isinstance(overrides, dict):
        raise ValueError("Attack parameters must be a JSON object keyed by attack name.")
    for attack, params in overrides.items():
        if attack not in _FIXED_PARAMS or not isinstance(params, dict):
            raise ValueError(f"Invalid attack parameters for {attack}.")
        extra = {"x0_px", "y0_px", "seed"} if attack in {"randcr", "randdr"} else set()
        unknown = set(params) - _FIXED_PARAMS[attack].keys() - extra
        if unknown or any(isinstance(v, list) and not v for v in params.values()):
            raise ValueError(f"Invalid parameters for {attack}: {params}.")
    return overrides


def _training_parameters(attack, rng, pixel_size):
    if attack == "rot":
        return {"angle_deg": rng.randint(-30, 30)}
    if attack == "scale":
        return {"scale": rng.randint(85, 115) / 100}
    if attack == "trans":
        extent = int(pixel_size * 0.10)
        return {"tx_px": rng.randint(-extent, extent), "ty_px": rng.randint(-extent, extent)}
    if attack == "shear":
        return {"shear_x_deg": rng.randint(-10, 10), "shear_y_deg": rng.randint(-5, 5)}
    if attack == "randcr":
        return {"keep_area": rng.randrange(60, 101, 5) / 100}
    if attack == "noise":
        return {"sigma": rng.randint(5, 10) / 100}
    choices = {
        "jpeg": ("qf", (15, 20, 25)),
        "gaublur": ("radius", (3, 4, 5)),
        "medblur": ("ksize", (5, 7, 9)),
        "spnoise": ("p", (0.03, 0.05, 0.08)),
        "brightness": ("factor", (5, 6, 7)),
        "randdr": ("drop_area", (0.50, 0.60, 0.75)),
        "resize": ("scale", (0.25, 0.50, 0.75)),
    }
    if attack in choices:
        name, values = choices[attack]
        return {name: rng.choice(values)}
    return {}


def _region(size, ratio, params, rng):
    if not 0 <= ratio <= 1:
        raise ValueError("Crop and dropout area ratios must be between zero and one.")
    extent = round(size * math.sqrt(ratio))
    limit = size - extent
    mode = params["mode"]
    if mode == "seed":
        if "seed" in params:
            rng = random.Random(params["seed"])
        return rng.randint(0, limit), rng.randint(0, limit), extent
    if mode == "center":
        return limit // 2, limit // 2, extent
    if mode == "fixed":
        x = max(0, min(limit, int(params.get("x0_px", 0))))
        y = max(0, min(limit, int(params.get("y0_px", 0))))
        return x, y, extent
    raise ValueError(f"Unknown crop or dropout position mode: {mode}")


def apply_attack(image, attack, *, seed, overrides=None, training=False, occurrence=0):
    """Apply one distortion to a square RGB tensor in [-1, 1] and return its metadata."""
    if image.ndim != 4 or image.shape[:2] != (1, 3) or image.shape[-2] != image.shape[-1]:
        raise ValueError(f"Expected one square RGB image, got {tuple(image.shape)}.")
    img = image.squeeze(0).float()
    size = img.shape[-1]
    rng = random.Random(seed)
    params = _FIXED_PARAMS[attack].copy()
    if training:
        params.update(_training_parameters(attack, rng, size))
    for key, value in (overrides or {}).items():
        if isinstance(value, list):
            value = rng.choice(value) if training else value[occurrence % len(value)]
        params[key] = value

    bilinear = InterpolationMode.BILINEAR
    if attack == "identity":
        out = img
    elif attack == "rot":
        out = TF.rotate(img, float(params["angle_deg"]), interpolation=bilinear, fill=0)
    elif attack == "scale":
        scale = float(params["scale"])
        if scale <= 0:
            raise ValueError("Scale must be positive.")
        rescaled = size * scale
        side = max(1, int(rescaled) if training else round(rescaled))
        out = TF.resize(img, [side, side], interpolation=bilinear, antialias=True)
        if side < size:
            left = (size - side) // 2
            right = size - side - left
            out = TF.pad(out, [left, left, right, right], fill=0)
        else:
            left = -round((side - size) / 2)
            out = TF.center_crop(out, [size, size])
        params.update(resized_side_px=side, offset_px=left)
    elif attack == "trans":
        shift = [int(params["tx_px"]), int(params["ty_px"])]
        params.update(tx_px=shift[0], ty_px=shift[1])
        out = TF.affine(img, 0, shift, 1, [0, 0], interpolation=bilinear, fill=0)
    elif attack == "shear":
        shear = [float(params["shear_x_deg"]), float(params["shear_y_deg"])]
        out = TF.affine(img, 0, [0, 0], 1, shear, interpolation=bilinear, fill=0)
    elif attack == "randcr":
        x, y, side = _region(size, float(params["keep_area"]), params, rng)
        side = max(1, side)
        x, y = min(x, size - side), min(y, size - side)
        crop = TF.crop(img, y, x, side, side)
        out = TF.resize(crop, [size, size], interpolation=bilinear, antialias=True)
        params.update(x0_px=x, y0_px=y, crop_size_px=side)
    elif attack == "randdr":
        x, y, side = _region(size, float(params["drop_area"]), params, rng)
        fills = {"black": -1.0, "white": 1.0, "gray": -1 / 255}
        out = img.clone()
        out[:, y : y + side, x : x + side] = fills[params["fill"]]
        params.update(x0_px=x, y0_px=y, block_size_px=side)
    elif attack == "noise":
        sigma = float(params["sigma"])
        if sigma < 0:
            raise ValueError("Gaussian noise standard deviation must be non-negative.")
        noise = torch.randn(
            img.shape, device=img.device, generator=make_generator(seed, img.device)
        )
        out = (img + noise * sigma + float(params["mu"])).clamp(-1, 1)
    else:
        out = _apply_pil_attack(img, attack, params, seed)

    return out.unsqueeze(0), {"type": attack, "params": params, "pixel_size": size}


def _apply_pil_attack(img, attack, params, seed):
    pil = TF.to_pil_image((img.clamp(-1, 1).cpu() + 1) / 2)
    if attack == "jpeg":
        quality = max(1, min(95, int(params["qf"])))
        params["qf"] = quality
        with io.BytesIO() as encoded:
            pil.save(encoded, format="JPEG", quality=quality, optimize=True)
            encoded.seek(0)
            with Image.open(encoded) as decoded:
                pil = decoded.convert("RGB")
    elif attack == "gaublur":
        pil = pil.filter(ImageFilter.GaussianBlur(float(params["radius"])))
    elif attack == "medblur":
        size = max(1, int(params["ksize"])) | 1
        params["ksize"] = size
        pil = pil.filter(ImageFilter.MedianFilter(size))
    elif attack == "brightness":
        pil = ImageEnhance.Brightness(pil).enhance(float(params["factor"]))
    elif attack == "resize":
        scale = float(params["scale"])
        if not 0 < scale <= 1:
            raise ValueError("Resize ratio must be in (0, 1].")
        side = max(1, round(pil.width * scale))
        size = pil.size
        pil = pil.resize((side, side), Image.Resampling.BICUBIC).resize(
            size, Image.Resampling.BICUBIC
        )

    out = TF.to_tensor(pil).to(img).mul_(2).sub_(1)
    if attack == "spnoise":
        probability = float(params["p"])
        if not 0 <= probability <= 1:
            raise ValueError("Salt-and-pepper probability must be in [0, 1].")
        draw = torch.rand(out.shape[-2:], generator=make_generator(seed)).to(img.device)
        out[:, draw < probability / 2] = -1
        out[:, (draw >= probability / 2) & (draw < probability)] = 1
    return out
