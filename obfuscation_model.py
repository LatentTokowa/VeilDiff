"""Create a shape-preserving, parameter-permuted UNet checkpoint."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from diffusers import StableDiffusionPipeline


DEFAULT_MODEL_ID = "stabilityai/stable-diffusion-2-1-base"


def build_obfuscation_map(unet, seed: int) -> dict[str, str]:
    """Map each destination parameter to a same-shaped source parameter."""
    groups = {}
    processed_params = set()

    for name, param in unet.named_parameters():
        param_id = id(param)
        if param_id not in processed_params:
            shape = tuple(param.shape)
            groups.setdefault(shape, []).append(name)
            processed_params.add(param_id)

    rng = np.random.RandomState(seed)
    obfuscation_map = {}
    for shape, param_names in groups.items():
        if len(param_names) > 1:
            shuffled_names = np.array(param_names)[rng.permutation(len(param_names))]
            for i, original_name in enumerate(param_names):
                obfuscation_map[original_name] = shuffled_names[i]
        else:
            obfuscation_map[param_names[0]] = param_names[0]
    return obfuscation_map


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL_ID, help="Hugging Face model ID or local path")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--seed", type=int, default=123456)
    args = parser.parse_args()

    pipeline = StableDiffusionPipeline.from_pretrained(args.model)
    obfuscation_map = build_obfuscation_map(pipeline.unet, args.seed)
    original_state_dict = pipeline.unet.state_dict()
    new_state_dict = {}
    for original_name, tensor in original_state_dict.items():
        scrambled_source = obfuscation_map.get(original_name, original_name)
        new_state_dict[original_name] = original_state_dict[scrambled_source].clone()
    pipeline.unet.load_state_dict(new_state_dict)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.output_dir / "obfuscated_unet.ckpt"
    map_path = args.output_dir / "obfuscation_map.json"
    torch.save(pipeline.unet.state_dict(), checkpoint_path)
    with map_path.open("w", encoding="utf-8") as f:
        json.dump(obfuscation_map, f, indent=2)

    print("Obfuscation completed. Files saved:")
    print(f"- {checkpoint_path}")
    print(f"- {map_path}")

if __name__ == "__main__":
    main()
