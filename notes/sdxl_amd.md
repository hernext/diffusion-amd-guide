# SDXL on AMD - my notes

Tested on RX 7900 XTX, ROCm 5.7, Ubuntu 22.04.

## Setup

```bash
pip install diffusers transformers accelerate safetensors
export HSA_OVERRIDE_GFX_VERSION=11.0.0
```

## Memory issues

SDXL uses ~12GB VRAM in FP16. If you're running other stuff you'll OOM.

Fixes that worked for me:
1. `enable_attention_slicing()` - saves ~1GB
2. `enable_vae_tiling()` - saves ~2GB, needed for 1024x1024
3. `enable_model_cpu_offload()` - frees VRAM between steps, adds ~20% latency
4. `torch.float16` - halves memory, should always use this

## Quality observations

Honestly SDXL is way better than SD 1.5 for most prompts. The refiner model
helps with fine details but I usually skip it to save time.

## My typical generation settings

```python
prompt = "..."  # whatever
negative = "blurry, distorted, low quality, watermark, text"
steps = 25  # 25-30 seems fine, below 20 gets worse
cfg = 7.0
size = 1024x1024
sampler = DPM++ 2M Karras  # best quality/speed tradeoff IMO
```

## Speed comparison

SDXL 1024x1024, 25 steps:
- Without optimizations: 45s (OOM risk)
- With attention slicing + VAE tiling: 28s
- With CPU offload: 35s (but never OOMs)

## Random tips

- Use `safetensors` format models when possible, loads faster
- The refiner adds about 40% more time for maybe 10% better quality
- Batch size > 1 is tough on 24GB. Stick to batch 1
- `torch.compile()` crashes with ROCm for SDXL as of now (Dec 2024)
