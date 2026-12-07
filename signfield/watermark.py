"""Keyed construction of the latent sign field and its decoding schedule."""

import hashlib
from dataclasses import dataclass, fields

import torch


def make_generator(seed, device="cpu"):
    return torch.Generator(device=device).manual_seed(seed % (2**64))


def _subkey(key, purpose):
    digest = hashlib.sha256(f"signfield/v1/{purpose}/{key}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def make_anchor(latent_size, system_seed):
    shape = (1, 4, latent_size, latent_size)
    bits = torch.randint(0, 2, shape, generator=make_generator(system_seed))
    return bits.float().mul_(2).sub_(1)


@dataclass(frozen=True)
class WatermarkConfig:
    latent_size: int = 96
    alpha_anchor: float = 0.6
    user_id_len: int = 256
    system_seed: int = 999
    mask_seed: int = 12345
    mask_mode: str = "mask4"
    watermark_format: str = "sign-flip"

    def __post_init__(self):
        if self.latent_size < 1 or self.user_id_len < 1:
            raise ValueError("The latent size and user ID length must be positive.")
        if not 0 < self.alpha_anchor < 1:
            raise ValueError("The anchor threshold must be between zero and one.")
        if self.mask_mode not in {"mask1", "mask4"}:
            raise ValueError(f"Unknown mask mode: {self.mask_mode}")
        if self.watermark_format not in {"sign-flip", "legacy"}:
            raise ValueError(f"Unknown watermark format: {self.watermark_format}")

    @classmethod
    def from_args(cls, args, saved=None):
        options = dict(saved or {})
        for field in fields(cls):
            value = getattr(args, field.name, None)
            if value is not None:
                options[field.name] = value
        return cls(**options)


def add_watermark_arguments(parser):
    group = parser.add_argument_group("watermark")
    group.add_argument("--latent-size", type=int, help="Latent side length (default: 96).")
    group.add_argument("--alpha-anchor", type=float, help="Anchor threshold (default: 0.6).")
    group.add_argument("--user-id-len", type=int, help="Message length in bits (default: 256).")
    group.add_argument("--system-seed", type=int, help="Anchor seed (default: 999).")
    group.add_argument("--mask-seed", type=int, help="Region mask seed (default: 12345).")
    group.add_argument("--mask-mode", choices=("mask4", "mask1"), help="Default: mask4.")
    group.add_argument(
        "--watermark-format", choices=("sign-flip", "legacy"), help="Default: sign-flip."
    )


@dataclass(frozen=True)
class UserCode:
    """Canonical-to-raster indices, sign reversals, and the message XOR mask."""

    inv_perm: torch.Tensor
    flips: torch.Tensor
    xor_bits: torch.Tensor

    @property
    def positions(self):
        return self.inv_perm[: self.flips.numel()]

    def to(self, device):
        return UserCode(self.inv_perm.to(device), self.flips.to(device), self.xor_bits.to(device))


class WatermarkLayout:
    def __init__(self, config: WatermarkConfig):
        self.config = config
        self.anchor = make_anchor(config.latent_size, config.system_seed)
        channels = 4 if config.mask_mode == "mask4" else 1
        shape = (1, channels, config.latent_size, config.latent_size)
        mask = torch.rand(shape, generator=make_generator(config.mask_seed))
        self.anchor_mask = mask <= config.alpha_anchor
        flat_anchor = self.anchor_mask.expand_as(self.anchor).reshape(-1)
        self.user_positions = (~flat_anchor).nonzero(as_tuple=True)[0]
        self.anchor_positions = flat_anchor.nonzero(as_tuple=True)[0]
        if self.user_positions.numel() < config.user_id_len or not self.anchor_positions.numel():
            raise ValueError("The region mask must have room for all message bits and an anchor.")

    def user_code(self, key):
        """Derive the shared encoding and decoding schedule from the user key."""
        count = self.user_positions.numel()
        length = self.config.user_id_len
        legacy = self.config.watermark_format == "legacy"
        permutation_key = key if legacy else _subkey(key, "permutation")
        generator = make_generator(permutation_key)
        perm = torch.randperm(count, generator=generator)
        anchor_perm = torch.randperm(self.anchor_positions.numel(), generator=generator)
        inv_perm = torch.cat((self.user_positions[perm], self.anchor_positions[anchor_perm]))

        if legacy:
            return UserCode(
                inv_perm,
                torch.ones(count, dtype=torch.int8),
                torch.zeros(length, dtype=torch.bool),
            )

        # Eq. (3) assigns a flip to each permuted position in raster order.
        # Gather those flips into canonical order for both embedding and extraction.
        raster_flips = (
            torch.randint(
                0,
                2,
                (count,),
                generator=make_generator(_subkey(key, "sign-flip")),
                dtype=torch.int8,
            )
            .mul_(2)
            .sub_(1)
        )
        xor_bits = torch.randint(
            0, 2, (length,), generator=make_generator(_subkey(key, "message-xor"))
        ).bool()
        return UserCode(inv_perm, raster_flips[perm], xor_bits)

    def embed(self, message: torch.Tensor, code: UserCode):
        """Embed one binary message while keeping the fixed anchor signs."""
        message = torch.as_tensor(message).reshape(-1).cpu()
        if message.numel() != self.config.user_id_len or not torch.all(
            (message == 0) | (message == 1)
        ):
            raise ValueError(f"Expected a {self.config.user_id_len}-bit binary message.")
        randomized_bits = message.bool() ^ code.xor_bits
        bit_indices = torch.arange(code.flips.numel()) % self.config.user_id_len
        user_signs = (2 * randomized_bits[bit_indices].float() - 1) * code.flips
        sign_field = self.anchor.clone()
        sign_field.view(-1)[code.positions] = user_signs
        return sign_field


def demo_message(key, length):
    """Generate the reproducible synthetic message used in experiments."""
    return torch.randint(0, 2, (length,), generator=make_generator(key)).bool()


def sample_watermarked_latent(sign_field, seed, device, dtype):
    noise = torch.randn(sign_field.shape, generator=make_generator(seed, device), device=device)
    return (noise.abs() * sign_field.to(device=device)).to(dtype=dtype)
