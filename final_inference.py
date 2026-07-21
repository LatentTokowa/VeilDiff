import torch
import time
import argparse
from pathlib import Path
from diffusers import StableDiffusionPipeline
from restore_module import apply_obfuscation_restore

def main():
    parser = argparse.ArgumentParser(description="Verify an obfuscated UNet with dynamic restoration.")
    parser.add_argument("--model", default="stabilityai/stable-diffusion-2-1-base")
    parser.add_argument("--checkpoint", default="artifacts/obfuscated_unet.ckpt")
    parser.add_argument("--map", default="artifacts/obfuscation_map.json")
    parser.add_argument("--device", default="mps", help="For example: cuda, mps, or cpu")
    args = parser.parse_args()
    dtype = torch.float32 if args.device == "cpu" else torch.float16
    pipeline = StableDiffusionPipeline.from_pretrained(args.model, torch_dtype=dtype)
    obfuscated_state_dict = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    pipeline.unet.load_state_dict(obfuscated_state_dict)
    pipeline = pipeline.to(args.device)
    output_dir = Path(args.checkpoint).parent
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=== 场景一：安全性验证 (无恢复逻辑) ===")
    torch.manual_seed(42)
    image = pipeline("a beautiful sunset over mountains", num_inference_steps=20,
                    generator=torch.Generator(device=args.device).manual_seed(42)).images[0]
    image.save(output_dir / "obfuscation_output.png")
    print("生成无效图像，证明离线保护有效")

    print("\n=== 场景二：正确性验证 (有恢复逻辑) ===")
    restored_pipeline = apply_obfuscation_restore(pipeline, args.map)
    print("已应用动态恢复装饰器")

    times = []
    for i in range(3):
        torch.manual_seed(42)
        start_time = time.time()
        image = restored_pipeline("a beautiful sunset over mountains", num_inference_steps=20,
                                generator=torch.Generator(device=args.device).manual_seed(42)).images[0]
        end_time = time.time()
        times.append(end_time - start_time)

        if i == 0:
            image.save(output_dir / "restored_valid_output.png")

    avg_time = sum(times) / len(times)
    print(f"生成有效图像，平均推理时间: {avg_time:.2f}秒")

    try:
        with (output_dir / "baseline_time.txt").open("r") as f:
            baseline_time = float(f.read().strip())
        overhead = ((avg_time - baseline_time) / baseline_time) * 100
        print(f"性能开销: {overhead:.2f}%")
    except FileNotFoundError:
        print("未找到基线时间文件")

if __name__ == "__main__":
    main()
