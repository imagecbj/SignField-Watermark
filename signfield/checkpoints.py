"""Load SAE-Net weights from a training run or a Hugging Face model repository."""

from pathlib import Path

import torch


def add_checkpoint_arguments(parser, *, required):
    group = parser.add_mutually_exclusive_group(required=required)
    group.add_argument("--checkpoint", type=Path, help="SAE-Net checkpoint produced by training.")
    group.add_argument("--checkpoint-repo", help="Hugging Face model repository for SAE-Net.")
    parser.add_argument(
        "--checkpoint-file", default="sae_net.pth", help="Filename within the Hub repository."
    )
    parser.add_argument("--checkpoint-revision", help="Optional Hub revision, tag, or commit.")


def load_checkpoint(args):
    path = args.checkpoint
    if args.checkpoint_repo:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(
            repo_id=args.checkpoint_repo,
            filename=args.checkpoint_file,
            revision=args.checkpoint_revision,
            local_files_only=getattr(args, "local_files_only", False),
        )
    if path is None:
        return None
    weights = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(weights, dict):
        raise ValueError("Expected an SAE-Net state dictionary or checkpoint.")
    if "model_state_dict" in weights:
        return weights
    return {"model_state_dict": weights}
