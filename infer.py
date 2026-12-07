"""Evaluate watermark robustness or decode a supplied image using SAE-Net."""

import argparse
import hashlib
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF
from torchvision.utils import save_image
from tqdm import tqdm

from signfield.attacks import GEOMETRIC_ATTACKS, apply_attack, parse_attacks, parse_overrides
from signfield.checkpoints import add_checkpoint_arguments, load_checkpoint
from signfield.decoding import VoteConfig, decode_message
from signfield.diffusion import (
    DiffusionConfig,
    StableDiffusion,
    add_diffusion_arguments,
    get_device,
)
from signfield.io import save_tensor_file
from signfield.metrics import anchor_accuracy, detection_thresholds, write_metrics
from signfield.models import SAENet
from signfield.prompts import add_prompt_arguments, load_prompts
from signfield.refinement import refine_alignment
from signfield.watermark import (
    WatermarkConfig,
    WatermarkLayout,
    add_watermark_arguments,
    demo_message,
    sample_watermarked_latent,
)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/inference"))
    parser.add_argument("--input-image", type=Path, help="Decode one existing image.")
    parser.add_argument("--message-bits", help="Binary message to embed or compare against.")
    parser.add_argument(
        "--num-tests", type=int, help="Total generated images (default: one per attack)."
    )
    parser.add_argument("--prompt-offset", type=int, default=0)
    parser.add_argument(
        "--key-offset", type=int, default=1000000, help="First user key, or the input image's key."
    )
    parser.add_argument("--data-seed", type=int, default=1234)
    parser.add_argument("--attack-seed", type=int, default=123)
    parser.add_argument("--model-nf", type=int)
    parser.add_argument("--padding-mode", choices=("zeros", "reflection", "border"))
    parser.add_argument("--attacks", default="identity", help="Comma-separated attack schedule.")
    parser.add_argument(
        "--attack-params", default="{}", help="JSON parameters. Lists cycle per attack."
    )
    parser.add_argument(
        "--refine", action="store_true", help="Search a local affine grid for geometric attacks."
    )
    parser.add_argument("--vote-mode", choices=("legacy", "hard", "soft"), default="soft")
    parser.add_argument("--vote-tau", type=float, default=0.01)
    parser.add_argument("--vote-tau-high", type=float, default=0.298)
    parser.add_argument("--vote-power", type=float, default=1.0)
    parser.add_argument("--vote-clip", type=float, default=0.0)
    parser.add_argument("--no-vote-fallback", action="store_true")
    parser.add_argument("--fpr", type=float, default=1e-6)
    parser.add_argument("--user-number", type=int, default=100000)
    parser.add_argument("--save-images", action="store_true")
    parser.add_argument(
        "--clean-cache-dir", type=Path, help="Reuse images generated with the same inputs."
    )
    add_checkpoint_arguments(parser, required=True)
    add_watermark_arguments(parser)
    add_diffusion_arguments(parser)
    add_prompt_arguments(parser, split="eval")
    return parser


def _read_image(path, pixel_size, device):
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        tensor = TF.to_tensor(image).unsqueeze(0)
    if tensor.shape[-2:] != (pixel_size, pixel_size):
        tensor = TF.resize(
            tensor, [pixel_size, pixel_size], InterpolationMode.BILINEAR, antialias=True
        )
    return (tensor * 2 - 1).to(device)


def _generate_image(diffusion, layout, code, message, key, prompt, args):
    cache_path = None
    seed = args.data_seed + key
    if args.clean_cache_dir:
        config = {
            "diffusion": asdict(diffusion.config),
            "watermark": asdict(layout.config),
            "prompt": prompt,
            "key": key,
            "message": message.tolist(),
            "seed": seed,
            "device_type": diffusion.device.type,
            "dtype": str(diffusion.dtype),
        }
        cache_key = hashlib.sha256(json.dumps(config, sort_keys=True).encode("utf-8")).hexdigest()
        cache_path = args.clean_cache_dir / f"{cache_key}.pt"
        if cache_path.is_file():
            image = torch.load(cache_path, map_location="cpu", weights_only=True)
            return image.to(diffusion.device), "cache"

    signs = layout.embed(message, code)
    latent = sample_watermarked_latent(signs, seed, diffusion.device, diffusion.dtype)
    image = diffusion.generate(prompt, latent)
    if cache_path:
        save_tensor_file(cache_path, image.cpu())
    return image, "generated"


def _message(value, length):
    if value is None:
        return None
    if len(value) != length or set(value) - {"0", "1"}:
        raise ValueError(f"--message-bits must contain exactly {length} binary digits.")
    return torch.tensor([bit == "1" for bit in value], dtype=torch.bool)


@torch.inference_mode()
def run(args):
    attacks = parse_attacks(args.attacks)
    overrides = parse_overrides(args.attack_params)
    if args.input_image and (args.num_tests not in (None, 1) or len(attacks) != 1):
        raise ValueError("Use one test and one attack when supplying an input image.")
    count = args.num_tests if args.num_tests is not None else len(attacks)
    if count < 1 or args.prompt_offset < 0:
        raise ValueError("Test count must be positive and prompt offset cannot be negative.")

    checkpoint = load_checkpoint(args)
    wm_config = WatermarkConfig.from_args(args, checkpoint.get("watermark"))
    sd_config = DiffusionConfig.from_args(args, checkpoint.get("diffusion"))
    model_config = checkpoint.get("model", {})
    model_nf = args.model_nf if args.model_nf is not None else model_config.get("model_nf", 64)
    if model_nf < 1:
        raise ValueError("--model-nf must be positive.")
    padding = args.padding_mode or model_config.get("padding_mode", "zeros")
    expected_message = _message(args.message_bits, wm_config.user_id_len)
    thresholds = detection_thresholds(wm_config.user_id_len, args.fpr, args.user_number)
    vote_config = VoteConfig(
        args.vote_mode,
        args.vote_tau,
        args.vote_tau_high,
        args.vote_power,
        args.vote_clip,
        not args.no_vote_fallback,
    )
    raw_vote_config = VoteConfig(mode="legacy", clip=args.vote_clip)
    device = get_device(args.device)
    layout = WatermarkLayout(wm_config)
    model = SAENet(wm_config.latent_size, wm_config.system_seed, model_nf, padding)
    model.load_state_dict(checkpoint["model_state_dict"])
    del checkpoint
    model.to(device).eval()
    prompts = None if args.input_image else load_prompts(args)
    diffusion = StableDiffusion(sd_config, device, args.precision, args.local_files_only)
    mask = layout.anchor_mask.to(device=device, dtype=torch.float32)
    anchor = layout.anchor.to(device=device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    occurrences = Counter()
    rows = []
    for index in tqdm(range(count), desc="Evaluating", unit="image"):
        key = args.key_offset + index
        code = layout.user_code(key)
        target = expected_message
        prompt = None
        if args.input_image:
            size = wm_config.latent_size * diffusion.pipeline.vae_scale_factor
            image = _read_image(args.input_image, size, device)
            source = "input_image"
        else:
            prompt = prompts[(args.prompt_offset + index) % len(prompts)]
            if target is None:
                target = demo_message(key, wm_config.user_id_len)
            image, source = _generate_image(diffusion, layout, code, target, key, prompt, args)

        attack = attacks[index % len(attacks)]
        seed = args.attack_seed + index * 10007
        distorted, attack_info = apply_attack(
            image,
            attack,
            seed=seed,
            overrides=overrides.get(attack),
            occurrence=occurrences[attack],
        )
        occurrences[attack] += 1
        latent = diffusion.invert(distorted, seed).float()
        code = code.to(device)
        initial = model(latent, mask)
        output = initial
        initial_message = decode_message(
            initial.logits, initial.aligned, initial.valid_mask, code, vote_config
        )
        if args.refine and attack in GEOMETRIC_ATTACKS:
            output = refine_alignment(model, latent, mask, code, initial, attack)
        decoded = initial_message
        if output is not initial:
            decoded = decode_message(
                output.logits, output.aligned, output.valid_mask, code, vote_config
            )
        raw = decode_message(
            output.logits, output.aligned, output.valid_mask, code, raw_vote_config
        )

        raw_acc = bit_acc = initial_acc = detection = traceability = None
        valid_bits = int(decoded.valid_bits.sum().item())
        if target is not None:
            initial_acc = initial_message.score(target)[0]
            raw_acc = raw.score(target)[0]
            bit_acc, matches, _ = decoded.score(target)
            detection = int(matches >= thresholds["m_onebit"])
            traceability = int(matches >= thresholds["m_bits"])

        before = anchor_accuracy(latent, anchor, mask)
        after = anchor_accuracy(output.aligned, anchor, mask, output.valid_mask)
        rows.append(
            {
                "sample_index": index,
                "k": key,
                "source": source,
                "prompt": prompt,
                "attack": attack,
                "attack_params": attack_info["params"],
                "initial_trunc_bit_acc": initial_acc,
                "raw_bit_acc": raw_acc,
                "trunc_bit_acc": bit_acc,
                "final_extraction_bit_acc": bit_acc,
                "vote_keep_ratio": decoded.keep_ratio,
                "vote_fallback_bits": decoded.fallback_bits,
                "valid_bits": valid_bits,
                "decoded_message": decoded.bit_string(),
                "anchor_before": before,
                "anchor_after": after,
                "anchor_gain": after - before,
                "refine_accepted": int(output is not initial),
                "detect_onebit": detection,
                "detect_bits": traceability,
                "theta": output.theta[0].cpu().tolist(),
            }
        )
        if args.save_images:
            save_image((image.clamp(-1, 1) + 1) / 2, args.output_dir / f"{index:04d}_clean.png")
            save_image(
                (distorted.clamp(-1, 1) + 1) / 2, args.output_dir / f"{index:04d}_{attack}.png"
            )

    config = {
        "watermark": asdict(wm_config),
        "diffusion": asdict(sd_config),
        "vote": asdict(vote_config),
        "attacks": attacks,
        "attack_params": overrides,
        "key_offset": args.key_offset,
        "data_seed": args.data_seed,
        "attack_seed": args.attack_seed,
        "refine": args.refine,
        "target_fpr": args.fpr,
        "user_number": args.user_number,
    }
    write_metrics(args.output_dir, rows, thresholds, config)
    if args.input_image:
        print(f"Recovered message: {rows[0]['decoded_message']}")
    print(f"Metrics written to {args.output_dir}")


def main():
    parser = build_parser()
    try:
        run(parser.parse_args())
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
