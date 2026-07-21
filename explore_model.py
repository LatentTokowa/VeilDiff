import argparse

from diffusers import StableDiffusionPipeline


def main():
    parser = argparse.ArgumentParser(description="Print UNet parameter names and shapes.")
    parser.add_argument("--model", default="stabilityai/stable-diffusion-2-1-base")
    args = parser.parse_args()
    pipeline = StableDiffusionPipeline.from_pretrained(args.model)
    print("UNet Model Parameters:")
    for name, param in pipeline.unet.named_parameters():
        print(f"{name}: {param.shape}")

if __name__ == "__main__":
    main()
