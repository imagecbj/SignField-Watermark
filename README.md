# SignField-Watermark

Research code for *A Synchronization-Aware Sign-Field Method for Robust Generative Image Watermarking in Latent Diffusion Models* by Xin Yu, Beijing Chen, Lizhi Xiong, and Gouenou Coatrieux.

The method embeds fixed synchronization anchors and a user message in the signs of the initial Gaussian latent. SAE-Net aligns the inverted latent with a ConvNeXt spatial transformer (SAN) and recovers user sign logits with a U-Net (SEN). Magnitude-guided adaptive weighting (MGAW) combines redundant replicas to recover the message.

## Installation

Use Python 3.10 or newer. Install the PyTorch build for your device, then install the project dependencies from the repository root. [PyTorch installation guide](https://pytorch.org/get-started/locally/)

```bash
python -m pip install -r requirements.txt
```

The default diffusion model is `sd2-community/stable-diffusion-2-1` on Hugging Face. The default settings use 768 × 768 images and 50 DDIM steps for generation and inversion. Generation uses a classifier-free guidance scale of 7.5. Inversion uses an empty prompt and a guidance scale of 1. Use `--model-id` and `--model-revision` to select a compatible Stable Diffusion repository and revision. [Stable Diffusion v2.1 model card](https://huggingface.co/sd2-community/stable-diffusion-2-1)

The scripts select CUDA when available. Use `--device cpu` to run on the CPU.

## Dataset generation

`generate_dataset.py` synthesizes watermarked images, applies the selected pixel-space distortions, and inverts each image to the high-noise latent $z_T$. It writes `chunk_*.pt` dataset shards and a `dataset_config.json` manifest.

By default, dataset generation uses `data/train.parquet` and inference uses `data/eval.parquet` from the Hugging Face prompt dataset. Use `--prompt` for a single prompt or `--prompt-file` for a local prompt list. [Stable-Diffusion-Prompts dataset](https://huggingface.co/datasets/Gustavosta/Stable-Diffusion-Prompts/tree/main/data)

| Group | Conditions |
| --- | --- |
| Clean | No attack (`identity`) |
| Geometric | Rotation (`rot`), scaling (`scale`), translation (`trans`), shear (`shear`), crop and resize (`randcr`) |
| Non-geometric | Gaussian noise (`noise`), JPEG compression (`jpeg`), Gaussian blur (`gaublur`), median blur (`medblur`), salt-and-pepper noise (`spnoise`), brightness adjustment (`brightness`), block dropout (`randdr`), downsampling and resizing (`resize`) |

The generator defaults to all 14 conditions. The command below generates the seven training conditions used in the paper. Each condition has 15,000 samples with a 4 × 96 × 96 latent, a 256-bit message, and an anchor threshold of 0.6.

```bash
python generate_dataset.py --num-source-images 15000 --attacks identity,noise,rot,scale,trans,shear,randcr --output-dir data/aaild
```

For segmented generation, use `--start-index` with disjoint source index ranges and the same generation settings. Use `--attack-params` to override distortion strengths. For example, `--attack-params '{"rot":{"angle_deg":[-30,0,30]},"jpeg":{"qf":[15,20,25]}}'` supplies values that generation samples and evaluation cycles through.

## SAE-Net training

```bash
python train.py --data-dir data/aaild --epochs 30 --batch-size 32 --output-dir outputs/checkpoints
```

The trainer reads the dataset manifest, streams the latent shards, and saves one checkpoint per epoch. Use `--train-attacks` and `--exclude-attacks` to select the training conditions. Use `--warmup-epochs` and `--warmup-attacks` for an initial training phase with a subset of conditions. [SAE-Net implementation](signfield/models.py)

## Inference and evaluation

Load a trained SAE-Net checkpoint with `--checkpoint`. For weights hosted on Hugging Face, set `--checkpoint-repo` to the model repository ID and `--checkpoint-file` to the checkpoint filename.

```bash
python infer.py --checkpoint outputs/checkpoints/model_epoch_0030.pth --attacks identity,rot,scale,trans,shear,randcr,noise,jpeg,gaublur,medblur,spnoise,brightness,randdr,resize --num-tests 140
```

Evaluation cycles through the attack list. Use `--clean-cache-dir cache/clean` to reuse generated images with matching settings and `--save-images` to export clean and attacked images. The default MGAW vote uses magnitude thresholds of 0.01 and 0.298.

Add `--refine` to enable a local affine search for rotation, scaling, translation, shear, and crop-and-resize attacks. The search scores candidates using anchor agreement, replica consistency after sign reversal, and prediction confidence.

The default output directory is `outputs/inference/`. Inference writes per-sample metrics to `metrics_per_sample.csv` and `metrics_per_sample.jsonl`, and aggregate results to `metrics_summary.json` and `metrics_summary.txt`. The reports include bit accuracy, anchor alignment, and detection rates.

### Decode an existing image

Supply the image and its embedding key. Use the same model and watermark settings that were used for embedding.

```bash
python infer.py --checkpoint outputs/checkpoints/model_epoch_0030.pth --input-image watermarked.png --key-offset 1000000
```

The script prints the recovered message. A `?` indicates a bit with no valid vote. To compare the result with a known message, supply the expected binary string with `--message-bits`.

## Tests

```bash
python -m unittest discover -s tests
```
