"""Stable Diffusion image synthesis and DDIM inversion."""

from dataclasses import dataclass, fields

import torch

from .watermark import make_generator

DEFAULT_MODEL_ID = "sd2-community/stable-diffusion-2-1"


def get_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("Choose a CPU or CUDA device.")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable. Use --device cpu or auto.")
    return device


@dataclass(frozen=True)
class DiffusionConfig:
    model_id: str = DEFAULT_MODEL_ID
    model_revision: str | None = None
    steps: int = 50
    guidance_scale: float = 7.5
    inversion: str = "ddim"

    def __post_init__(self):
        if self.steps < 1 or self.guidance_scale < 0:
            raise ValueError("DDIM steps must be positive and guidance must be non-negative.")
        if self.inversion not in {"ddim", "legacy"}:
            raise ValueError(f"Unknown DDIM inversion mode: {self.inversion}")

    @classmethod
    def from_args(cls, args, saved=None):
        options = dict(saved or {})
        for field in fields(cls):
            value = getattr(args, field.name, None)
            if value is not None:
                options[field.name] = value
        return cls(**options)


def add_diffusion_arguments(parser):
    group = parser.add_argument_group("diffusion")
    group.add_argument(
        "--model-id", help=f"Diffusers repository on Hugging Face (default: {DEFAULT_MODEL_ID})."
    )
    group.add_argument("--model-revision", help="Optional Hub revision, tag, or commit.")
    group.add_argument("--steps", type=int, help="DDIM step count (default: 50).")
    group.add_argument("--guidance-scale", type=float, help="Generation CFG scale (default: 7.5).")
    group.add_argument(
        "--inversion", choices=("ddim", "legacy"), help="Inversion mode (default: ddim)."
    )
    group.add_argument("--device", default="auto", help="auto, cpu, cuda, or a CUDA device index.")
    group.add_argument(
        "--precision", choices=("auto", "float32", "float16", "bfloat16"), default="auto"
    )
    group.add_argument(
        "--local-files-only",
        action="store_true",
        help="Load Hugging Face assets from the local cache.",
    )


class StableDiffusion:
    def __init__(self, config: DiffusionConfig, device, precision="auto", local_files_only=False):
        from diffusers import DDIMInverseScheduler, DDIMScheduler, StableDiffusionPipeline

        if precision == "auto":
            precision = "float16" if device.type == "cuda" else "float32"
        if device.type == "cpu" and precision == "float16":
            raise ValueError("Use float32 or bfloat16 for CPU inference.")
        self.config = config
        self.device = device
        self.dtype = getattr(torch, precision)
        self.pipeline = StableDiffusionPipeline.from_pretrained(
            config.model_id,
            revision=config.model_revision,
            torch_dtype=self.dtype,
            local_files_only=local_files_only,
        ).to(device)
        self.pipeline.scheduler = DDIMScheduler.from_config(self.pipeline.scheduler.config)
        inverse_config = dict(self.pipeline.scheduler.config)
        inverse_config.pop("skip_prk_steps", None)
        self.inverse_scheduler = DDIMInverseScheduler.from_config(inverse_config)
        self.pipeline.set_progress_bar_config(disable=True)
        self.empty_embeddings = None

    @torch.inference_mode()
    def generate(self, prompt, latent):
        factor = self.pipeline.vae_scale_factor
        generator = make_generator(0, self.device)
        image = self.pipeline(
            prompt=prompt,
            latents=latent,
            height=latent.shape[-2] * factor,
            width=latent.shape[-1] * factor,
            num_inference_steps=self.config.steps,
            guidance_scale=self.config.guidance_scale,
            generator=generator,
            output_type="pt",
        ).images
        return image.float().mul(2).sub(1)

    @torch.inference_mode()
    def invert(self, image, seed):
        image = image.to(device=self.device, dtype=self.dtype)
        posterior = self.pipeline.vae.encode(image).latent_dist
        latents = posterior.sample(generator=make_generator(seed, self.device))
        latents = latents * self.pipeline.vae.config.scaling_factor
        if self.empty_embeddings is None:
            self.empty_embeddings = self.pipeline.encode_prompt("", self.device, 1, False)[0]
        if self.config.inversion == "legacy":
            return self._invert_legacy(latents)

        scheduler = self.inverse_scheduler
        scheduler.set_timesteps(self.config.steps, device=self.device)
        for step in scheduler.timesteps:
            model_input = scheduler.scale_model_input(latents, step)
            prediction = self.pipeline.unet(
                model_input, step, encoder_hidden_states=self.empty_embeddings
            ).sample
            latents = scheduler.step(prediction, step, latents).prev_sample
        return latents

    def _invert_legacy(self, latents):
        """Reproduce the earlier reversal of the DDIM grid with an epsilon update."""
        scheduler = self.pipeline.scheduler
        scheduler.set_timesteps(self.config.steps, device=self.device)
        alphas = scheduler.alphas_cumprod.to(self.device)
        start_alpha = scheduler.final_alpha_cumprod.to(self.device)
        step_size = scheduler.config.num_train_timesteps // self.config.steps
        for step in reversed(scheduler.timesteps.tolist()):
            model_input = scheduler.scale_model_input(latents, step)
            prediction = self.pipeline.unet(
                model_input, step, encoder_hidden_states=self.empty_embeddings
            ).sample
            current_alpha = alphas[step - step_size] if step >= step_size else start_alpha
            next_alpha = alphas[step]
            clean = (latents - (1 - current_alpha).sqrt() * prediction) / current_alpha.sqrt()
            latents = next_alpha.sqrt() * clean + (1 - next_alpha).sqrt() * prediction
        return latents
