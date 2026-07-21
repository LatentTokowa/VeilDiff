import torch
import time
import argparse
from pathlib import Path
from diffusers import StableDiffusionPipeline

def main():
    parser = argparse.ArgumentParser(description="Run baseline Stable Diffusion inference.")
    parser.add_argument("--model", default="stabilityai/stable-diffusion-2-1-base")
    parser.add_argument("--device", default="mps", help="For example: cuda, mps, or cpu")
    parser.add_argument("--output", default="artifacts/baseline_output.png")
    args = parser.parse_args()
    torch.manual_seed(42)
    dtype = torch.float32 if args.device == "cpu" else torch.float16
    pipeline = StableDiffusionPipeline.from_pretrained(args.model, torch_dtype=dtype)
    pipeline = pipeline.to(args.device)
    prompt = "a beautiful sunset over mountains"

    start_time = time.time()
    image = pipeline(prompt, num_inference_steps=20, generator=torch.Generator(device=args.device).manual_seed(42)).images[0]
    end_time = time.time()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)
    inference_time = end_time - start_time
    print(f"Baseline inference time: {inference_time:.2f} seconds")

    with (output_path.parent / "baseline_time.txt").open("w") as f:
        f.write(str(inference_time))

if __name__ == "__main__":
    main()
