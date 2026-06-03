# Running Stable Diffusion on AMD GPUs

My personal notes on getting Stable Diffusion working on AMD hardware. Mostly RX 7900 XTX but I've tested some on a 6700 XT too.

## Quick Start (ROCm + ONNX)

The easiest way I found:

```bash
pip install diffusers transformers accelerate onnxruntime-gpu
export HSA_OVERRIDE_GFX_VERSION=11.0.0  # RDNA3
python sd-inference/sd_generate.py --prompt "a cat in space" --steps 30
```

## Methods I've Tried

### 1. DirectML (easiest, slower)
Works on any AMD GPU including consumer ones that aren't officially supported by ROCm.

### 2. ROCm + PyTorch (faster, more setup)
Need ROCm 5.7+ for RDNA3. Performance is good once MIOpen finishes compiling kernels (first run is painfully slow).

### 3. ONNX Runtime + ROCm (best perf for inference)
This is what I actually use day-to-day. ~30% faster than PyTorch eager mode.

## Performance Numbers

Tested with SD 1.5, 512x512, 30 steps, Euler a:

| Method | RX 7900 XTX | RX 6700 XT |
|--------|-------------|------------|
| DirectML | ~8s | ~18s |
| ROCm PyTorch | ~5s | ~12s |
| ONNX Runtime ROCm | ~3.5s | ~9s |

### SDXL Performance

SDXL 1024x1024, 30 steps on RX 7900 XTX:
- PyTorch ROCm: ~25s
- ONNX Runtime: ~18s (with FP16)

## Troubleshooting

### "hipErrorNoBinaryForGPU"
Your GPU isn't in the ROCm supported list. Set:
```bash
export HSA_OVERRIDE_GFX_VERSION=11.0.0  # for RDNA3 (gfx1100)
export HSA_OVERRIDE_GFX_VERSION=10.3.0  # for RDNA2 (gfx1030)
```

### MIOpen takes forever on first run
Normal. It's compiling GPU kernels. Subsequent runs are fast. First run can take 5-10 minutes. Don't kill it.

### Out of memory on SDXL
Try:
```bash
python sd_generate.py --prompt "..." --model stabilityai/stable-diffusion-xl-base-1.0 \
    --attention-slicing --vae-tiling --offload
```
`--offload` moves parts to CPU when not needed. Slower but works with less VRAM.

### Black images
Usually a precision issue. Try adding `--dtype float32` or make sure your ROCm version is correct.

### "Cannot allocate memory" on exit
Known ROCm bug. Ignore it or just `kill -9`. Doesn't affect output.

## Tips

- Always run `rocm-smi` in another terminal to monitor GPU temp/usage
- MIOpen cache can grow large. Mine is 2GB. Clean with `rm -rf ~/.cache/miopen/`
- For batch generation, keep the session alive (don't reload model each time)
- NSFW filter works the same as CUDA, no special handling needed

## Links

- ROCm docs: https://rocm.docs.amd.com/
- ONNX Runtime ROCm: https://onnxruntime.ai/docs/execution-providers/ROCm-ExecutionProvider.html
- SD community: https://github.com/AUTOMATIC1111/stable-diffusion-webui
