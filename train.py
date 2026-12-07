"""Train SAE-Net on streamed attack-aware inverted latent shards."""

import argparse
from dataclasses import asdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from signfield.attacks import ALL_ATTACKS, NON_GEOMETRIC_ATTACKS, parse_attacks
from signfield.checkpoints import add_checkpoint_arguments, load_checkpoint
from signfield.data import LatentDataset, check_example, collate_samples, read_config
from signfield.decoding import VoteConfig, decode_message
from signfield.diffusion import DiffusionConfig, get_device
from signfield.io import save_tensor_file
from signfield.losses import SAELoss
from signfield.models import SAENet
from signfield.watermark import WatermarkConfig, WatermarkLayout, add_watermark_arguments


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/aaild"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/checkpoints"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--lr-stn", type=float, default=1e-4)
    parser.add_argument("--lr-decoder", type=float, default=1e-4)
    parser.add_argument("--model-nf", type=int)
    parser.add_argument("--padding-mode", choices=("zeros", "reflection", "border"))
    parser.add_argument("--objective", choices=("paper", "legacy"), default="paper")
    parser.add_argument("--weight-align", type=float, default=6.0)
    parser.add_argument("--weight-theta", type=float, default=0.5)
    parser.add_argument("--weight-user", type=float, default=0.5)
    parser.add_argument("--weight-suppress", type=float, default=0.5)
    parser.add_argument("--train-attacks", default=",".join(ALL_ATTACKS))
    parser.add_argument("--exclude-attacks", default="")
    parser.add_argument("--warmup-epochs", type=int, default=0)
    parser.add_argument("--warmup-attacks", default=",".join(("identity", *NON_GEOMETRIC_ATTACKS)))
    add_watermark_arguments(parser)
    add_checkpoint_arguments(parser, required=False)
    return parser


def run(args):
    if min(args.epochs, args.batch_size) < 1 or min(args.num_workers, args.warmup_epochs) < 0:
        raise ValueError("Check the epoch, batch, and worker counts.")
    device = get_device(args.device)
    torch.manual_seed(args.seed)
    dataset_config = read_config(args.data_dir)
    source_wm = dataset_config.get("watermark", {"watermark_format": "legacy"})
    wm_config = WatermarkConfig.from_args(args, source_wm)
    if dataset_config and asdict(wm_config) != source_wm:
        raise ValueError("Watermark arguments must match the generated dataset configuration.")
    sd_config = dataset_config.get("diffusion", asdict(DiffusionConfig(inversion="legacy")))
    layout = WatermarkLayout(wm_config)
    checkpoint = load_checkpoint(args)
    saved_model = checkpoint.get("model", {}) if checkpoint else {}
    model_config = {
        "latent_size": wm_config.latent_size,
        "system_seed": wm_config.system_seed,
        "model_nf": (
            args.model_nf if args.model_nf is not None else saved_model.get("model_nf", 64)
        ),
        "padding_mode": args.padding_mode or saved_model.get("padding_mode", "zeros"),
    }
    if model_config["model_nf"] < 1:
        raise ValueError("--model-nf must be positive.")
    model = SAENet(**model_config)
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    optimizer = torch.optim.AdamW(
        [
            {"params": model.decoder.parameters(), "lr": args.lr_decoder},
            {"params": model.stn.parameters(), "lr": args.lr_stn},
        ]
    )
    loss_fn = SAELoss(
        args.objective,
        args.weight_align,
        args.weight_theta,
        args.weight_user,
        args.weight_suppress,
    )
    vote_config = VoteConfig(mode="legacy")
    excludes = set(parse_attacks(args.exclude_attacks)) if args.exclude_attacks else set()
    warmup = set(parse_attacks(args.warmup_attacks)) - excludes
    full = set(parse_attacks(args.train_attacks)) - excludes
    print(f"Training SAE-Net on {device} with the {args.objective} objective")

    for epoch in range(args.epochs):
        allowed = warmup if epoch < args.warmup_epochs else full
        dataset = LatentDataset(args.data_dir, allowed, args.seed, epoch)
        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
            collate_fn=collate_samples,
        )
        model.train()
        sample_count = 0
        total_loss = 0.0
        scores = {}
        progress = tqdm(loader, desc=f"Epoch {epoch + 1}/{args.epochs}", unit="batch")
        for tensors, codes, attacks in progress:
            latents, signs, masks, messages = tensors
            if sample_count == 0:
                check_example((latents[0], signs[0], masks[0], messages[0], codes[0]), layout)
            latents, signs, masks = (
                x.to(device=device, dtype=torch.float32) for x in (latents, signs, masks)
            )
            output = model(latents, masks)
            loss = loss_fn(
                output, signs, model.S_anchor_tmpl, masks, attacks, wm_config.latent_size * 8
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            accuracies = []
            for i, (uid, code, attack) in enumerate(zip(messages, codes, attacks)):
                decoded = decode_message(
                    output.logits[i],
                    output.aligned[i],
                    output.valid_mask[i],
                    code.to(device),
                    vote_config,
                )
                accuracy, _, _ = decoded.score(uid)
                accuracies.append(accuracy)
                scores.setdefault(attack["type"], []).append(accuracy)
            batch_size = latents.shape[0]
            sample_count += batch_size
            total_loss += loss.item() * batch_size
            progress.set_postfix(
                loss=f"{loss.item():.4f}", bit_acc=f"{sum(accuracies) / batch_size:.2%}"
            )

        if not sample_count:
            raise ValueError(f"No samples match the attack filter for epoch {epoch + 1}.")
        by_attack = {name: sum(values) / len(values) for name, values in sorted(scores.items())}
        path = args.output_dir / f"model_epoch_{epoch + 1:04d}.pth"
        save_tensor_file(
            path,
            {
                "model_state_dict": model.state_dict(),
                "model": model_config,
                "watermark": asdict(wm_config),
                "diffusion": sd_config,
                "objective": args.objective,
                "epoch": epoch + 1,
            },
        )
        print(f"Epoch {epoch + 1}: loss={total_loss / sample_count:.4f}, bit accuracy={by_attack}")
        print(f"Saved {path}")


def main():
    parser = build_parser()
    try:
        run(parser.parse_args())
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
