"""Generate AAILD latent shards from watermarked images and pixel distortions."""

import argparse
import re
from dataclasses import asdict
from pathlib import Path

import torch
from tqdm import tqdm

from signfield.attacks import ALL_ATTACKS, apply_attack, parse_attacks, parse_overrides
from signfield.data import CONFIG_FILE, read_config
from signfield.diffusion import (
    DiffusionConfig,
    StableDiffusion,
    add_diffusion_arguments,
    get_device,
)
from signfield.io import save_json, save_tensor_file
from signfield.prompts import add_prompt_arguments, load_prompts
from signfield.watermark import (
    WatermarkConfig,
    WatermarkLayout,
    add_watermark_arguments,
    demo_message,
    sample_watermarked_latent,
)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data/aaild"))
    parser.add_argument("--num-source-images", type=int, default=5000)
    parser.add_argument(
        "--start-index", type=int, default=0, help="First source index for this run."
    )
    parser.add_argument("--sources-per-shard", type=int, default=50)
    parser.add_argument("--save-dtype", choices=("float32", "float16"), default="float32")
    parser.add_argument("--save-prompts", action="store_true")
    parser.add_argument("--data-seed", type=int, default=42)
    parser.add_argument("--attack-seed", type=int, default=123)
    parser.add_argument(
        "--attacks", default=",".join(ALL_ATTACKS), help="Comma-separated attack names."
    )
    parser.add_argument(
        "--attack-params", default="{}", help="JSON attack parameters. Lists are sampled."
    )
    add_watermark_arguments(parser)
    add_diffusion_arguments(parser)
    add_prompt_arguments(parser, split="train")
    return parser


def _check_shard_range(root, start, stop):
    for path in root.glob("chunk_*_*.pt"):
        match = re.fullmatch(r"chunk_(\d+)_(\d+)", path.stem)
        if match is None:
            continue
        first, last = map(int, match.groups())
        if first < stop and last >= start:
            raise ValueError(
                f"Source indices overlap {path.name}. Use a new range or output directory."
            )


def run(args):
    if args.start_index < 0 or min(args.num_source_images, args.sources_per_shard) < 1:
        raise ValueError(
            "Source and shard counts must be positive, with a non-negative start index."
        )
    wm_config = WatermarkConfig.from_args(args)
    sd_config = DiffusionConfig.from_args(args)
    layout = WatermarkLayout(wm_config)
    attacks = parse_attacks(args.attacks)
    overrides = parse_overrides(args.attack_params)
    prompts = load_prompts(args)
    device = get_device(args.device)
    save_dtype = getattr(torch, args.save_dtype)
    stop = args.start_index + args.num_source_images
    manifest = {
        "watermark": asdict(wm_config),
        "diffusion": asdict(sd_config),
        "attacks": attacks,
        "attack_params": overrides,
        "data_seed": args.data_seed,
        "attack_seed": args.attack_seed,
        "precision": args.precision,
        "device_type": device.type,
        "save_dtype": args.save_dtype,
        "save_prompts": args.save_prompts,
        "prompt_source": {
            "dataset": args.prompt_dataset,
            "dataset_file": args.prompt_dataset_file,
            "prompt": args.prompt,
            "file": str(args.prompt_file) if args.prompt_file else None,
            "column": args.prompt_column,
        },
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    previous = read_config(args.output_dir)
    if previous and previous != manifest:
        raise ValueError(
            "The output directory already contains a different generation configuration."
        )
    if not previous and any(args.output_dir.glob("chunk_*.pt")):
        raise ValueError("Choose an output directory without existing experiment shards.")
    _check_shard_range(args.output_dir, args.start_index, stop)
    diffusion = StableDiffusion(sd_config, device, args.precision, args.local_files_only)
    save_json(args.output_dir / CONFIG_FILE, manifest)

    samples = []
    shard_start = args.start_index
    for index in tqdm(range(args.start_index, stop), desc="Generating sources", unit="image"):
        prompt = prompts[index % len(prompts)]
        code = layout.user_code(index)
        uid = demo_message(index, wm_config.user_id_len)
        signs = layout.embed(uid, code)
        latent = sample_watermarked_latent(signs, args.data_seed + index, device, diffusion.dtype)
        image = diffusion.generate(prompt, latent)

        for attack_index, attack in enumerate(attacks):
            seed = args.attack_seed + index * 10007 + attack_index * 97
            distorted, attack_info = apply_attack(
                image, attack, seed=seed, overrides=overrides.get(attack), training=True
            )
            inverted = diffusion.invert(distorted, seed)
            sample = {
                "z_prime": inverted.to(device="cpu", dtype=save_dtype),
                "S": signs.to(dtype=save_dtype),
                "mask_anchor": layout.anchor_mask,
                "uid": uid,
                "inv_perm": code.inv_perm,
                "atk": attack_info,
                "meta": {
                    "k": index,
                    "source_index": index,
                    "prompt_index": index % len(prompts),
                    "latent_size": wm_config.latent_size,
                    "watermark_format": wm_config.watermark_format,
                },
            }
            if wm_config.watermark_format == "sign-flip":
                sample.update(sign_flips=code.flips, xor_bits=code.xor_bits)
            if args.save_prompts:
                sample["prompt"] = prompt
            samples.append(sample)

        if index + 1 - shard_start == args.sources_per_shard or index + 1 == stop:
            path = args.output_dir / f"chunk_{shard_start:06d}_{index:06d}.pt"
            save_tensor_file(path, samples)
            tqdm.write(f"Wrote {len(samples)} inverted latents to {path}")
            samples = []
            shard_start = index + 1


def main():
    parser = build_parser()
    try:
        run(parser.parse_args())
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
