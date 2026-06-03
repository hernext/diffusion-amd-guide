# ROCm troubleshooting cheatsheet

## Common errors and fixes

### `MIOpen Error: No valid convolution algorithm found`
```bash
export MIOPEN_FIND_MODE=3  # use immediate mode
export MIOPEN_FIND_ENFORCE=1
```

### `RuntimeError: HIP error: invalid device function`
Usually wrong `HSA_OVERRIDE_GFX_VERSION`. Check your GPU:
```bash
rocm-smi --showproductname
# or
cat /sys/class/drm/card0/device/gfx_target_version
```

### Slow first inference
MIOpen kernel compilation. Normal. Mine takes 3-5 min first time.
```bash
# pre-populate cache
export MIOPEN_USER_DB_PATH=~/.cache/miopen
```

### `Memory access fault` or segfault
ROCm driver crash. Usually means GPU ran out of memory.
```bash
# check dmesg
dmesg | grep -i gpu
```
Solution: reduce batch size or use attention slicing.

### Python process hangs on exit
```bash
# kill it
kill -9 <pid>
```
This is a known ROCm issue. Doesn't affect results.

## Environment variables I always set

```bash
export HSA_OVERRIDE_GFX_VERSION=11.0.0  # for RDNA3
export MIOPEN_FIND_MODE=3
export PYTORCH_HIP_ALLOC_CONF=expandable_segments:True
```

## Monitoring

```bash
# GPU usage
watch -n 1 rocm-smi

# temperature
rocm-smi -t

# memory usage
rocm-smi --showmeminfo vram
```
