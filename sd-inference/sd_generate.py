"""Generate images with Stable Diffusion on AMD GPU.

Supports ROCm and DirectML backends. Uses diffusers library.
"""

import torch
import argparse
import time
import os


def load_pipeline(model_id, dtype, device, attention_slicing, vae_tiling, offload):
    from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler

    torch_dtype = torch.float16 if dtype == "float16" else torch.float32

    print(f"Loading model: {model_id}")
    pipe = StableDiffusionPipeline.from_pretrained(
        model_id,
        torch_dtype=torch_dtype,
    )

    # use DPM-Solver for faster inference
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)

    if attention_slicing:
        pipe.enable_attention_slicing()
        print("  Attention slicing: ON")

    if vae_tiling:
        pipe.enable_vae_tiling()
        print("  VAE tiling: ON")

    if offload:
        pipe.enable_model_cpu_offload()
        print("  CPU offload: ON")
    else:
        pipe = pipe.to(device)

    return pipe


def generate(pipe, prompt, negative_prompt, steps, guidance, width, height, seed, output):
    generator = None
    if seed is not None:
        generator = torch.Generator(device="cpu").manual_seed(seed)

    print(f"Generating: '{prompt}'")
    print(f"  Steps: {steps}, Size: {width}x{height}, CFG: {guidance}")

    start = time.time()
    result = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        num_inference_steps=steps,
        guidance_scale=guidance,
        width=width,
        height=height,
        generator=generator,
    )
    elapsed = time.time() - start

    image = result.images[0]
    image.save(output)
    print(f"  Generated in {elapsed:.1f}s -> {output}")
    return elapsed


def main():
    parser = argparse.ArgumentParser(description="SD image generation on AMD GPU")
    parser.add_argument("--prompt", required=True, help="Text prompt")
    parser.add_argument("--negative", default="blurry, low quality, distorted", help="Negative prompt")
    parser.add_argument("--model", default="runwayml/stable-diffusion-v1-5", help="Model ID or path")
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--guidance", type=float, default=7.5)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--dtype", choices=["float16", "float32"], default="float16")
    parser.add_argument("--output", default="output.png")
    parser.add_argument("--attention-slicing", action="store_true")
    parser.add_argument("--vae-tiling", action="store_true")
    parser.add_argument("--offload", action="store_true", help="Offload model to CPU to save VRAM")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB")
    else:
        print("WARNING: No GPU detected, using CPU (will be very slow)")

    pipe = load_pipeline(
        args.model, args.dtype, device,
        args.attention_slicing, args.vae_tiling, args.offload
    )

    generate(pipe, args.prompt, args.negative, args.steps, args.guidance,
             args.width, args.height, args.seed, args.output)


if __name__ == "__main__":
    main()
