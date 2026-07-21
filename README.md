# VeilDiff

**VeilDiff** is a research prototype for protecting a Stable Diffusion UNet at rest through deterministic, shape-preserving parameter permutation, while restoring the correct parameters only around each module's forward pass.

The idea is deliberately simple: an exported UNet checkpoint remains structurally loadable, but its same-shaped tensors have been permuted. Used directly, it produces invalid output. Wrapped with VeilDiff's runtime restoration layer and the matching key map, it recovers the original inference behavior.

> This repository is intended for research and experimentation. It is not a cryptographic protection system: the permutation map and runtime code must be protected, and a determined adversary with process access can recover model weights.

![Dynamic restoration benchmark](dynamic_restoration_benchmark.png)

## How it works

1. Group UNet parameters by exact tensor shape.
2. Use a seeded permutation to exchange tensors only within a group.
3. Save the permuted UNet checkpoint and its permutation map separately.
4. Patch UNet module forwards so parameters are restored immediately before use and returned to their permuted state immediately afterward.

## Requirements

- Python 3.10+
- PyTorch compatible with your accelerator
- A Stable Diffusion checkpoint compatible with `diffusers` (defaults to `stabilityai/stable-diffusion-2-1-base`)

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Downloading the default model may require accepting its terms on Hugging Face and authenticating with `huggingface-cli login`.

## Quick start

Create the obfuscated checkpoint and map. Generated artifacts are intentionally excluded from Git.

```bash
python obfuscation_model.py \
  --model stabilityai/stable-diffusion-2-1-base \
  --output-dir artifacts \
  --seed 123456
```

Run a baseline first, then perform the two-stage validation. Set `--device` to `cuda`, `mps`, or `cpu` as appropriate. `float16` generally requires an accelerator.

```bash
python baseline_inference.py --device mps
python final_inference.py --device mps
```

`final_inference.py` first saves an image from the permuted checkpoint without restoration, then applies `apply_obfuscation_restore()` and saves a restored image. It also reports average restored inference time and, when available, the baseline overhead.

## Repository layout

| File | Purpose |
| --- | --- |
| `obfuscation_model.py` | Builds the deterministic permutation and exports the protected UNet. |
| `restore_module.py` | Runtime parameter restoration decorator. |
| `final_inference.py` | Validates protection, restoration correctness, and runtime overhead. |
| `baseline_inference.py` | Captures an unprotected inference baseline. |
| `explore_model.py` | Prints UNet parameter names and shapes for inspection. |

## Notes on use

- The checkpoint and JSON map form a pair. A map from another permutation will not restore the model.
- Keep `artifacts/` private; it can contain model-derived weights and the corresponding map.
- The restoration layer mutates parameter buffers during inference. Use a distinct pipeline instance per concurrent request.
- VeilDiff does not redistribute Stable Diffusion weights. Follow the upstream model license and terms when obtaining or using a base checkpoint.

## License

VeilDiff is released under the [MIT License](LICENSE).
