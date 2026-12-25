# stable-diffusion.cpp for RTX 40

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](./LICENSE)

An independent fork of [leejet/stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp)
with two goals:

1. **Every diffusion model released in the past year runs faster than upstream on
   NVIDIA RTX 40 (Ada) GPUs.**
2. **AI agents are first-class contributors.** Changes are judged by
   [evidence](./CONTRIBUTING.md#pull-requests), not by who or what wrote them.

Everything else is secondary. Think of [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp)
and llama.cpp: a narrower scope and deeper optimization.

## Benchmark

Seconds per 1024x1024 image on an RTX 4060 Ti 16 GB, prompt to decoded image,
8 steps. Both programs were built on the same machine with the same compiler, and
ran the same weights with the same flags. Upstream is `0a45f1e` (2026-12-25).

| Model | Released | Upstream | This fork | Speedup |
|---|---|---|---|---|
| Qwen-Image 2.1, INT8 ConvRot, 8-step LoRA | 2026-09 | 9.24 | **7.99** | 1.16x |
| FLUX.2 klein base 4B, FP8, CFG 4 | 2026-01 | 11.74 | **7.26** | 1.62x |
| Z-Image-Turbo, INT8 ConvRot | 2025-11 | 6.03 | **4.29** | 1.41x |

For FLUX.2 klein, this fork converts the FP8 weights to INT8 while loading, which
changes image details. See [how it compares](./docs/rtx40.md#benchmark-method).

Other models of the past year have not been measured yet. The
[scoreboard](./docs/rtx40.md#scoreboard) lists them. Only the RTX 4060 Ti has been
measured.

## What is different

- **Fused INT8 pipeline.** The projection, RMSNorm, residual, RoPE, SageAttention
  preprocessing, and ConvRot quantization run as a few fused CUDA kernels that
  exchange FP16 instead of FP32.
- **FP8 diffusion weights run as INT8 ConvRot** by default. Use `--linear-type dit=raw`
  to keep the FP8 path.
- **NHWC FP16 VAE decode** with CUTLASS convolutions, for VAEs of the FLUX.1 type.
- **CUTLASS tiles tuned for Ada** for the wide feed-forward layers.
- **Large images do not run out of memory** because of convolution scratch space
  that the capacity check used to miss.

## Scope

| | |
|---|---|
| Goal | Models released in the past year, on RTX 40, with INT8 ConvRot or FP8 weights |
| Measured so far | Only the models in the table above, on an RTX 4060 Ti, on Linux |
| Works as in upstream, not tested here | Every other [supported model](./docs/models/README.md), Windows, RTX 20/30/50 |
| Not a goal | Older models, Vulkan, Metal, HIP, SYCL, OpenCL, and CPU performance. Use [upstream](https://github.com/leejet/stable-diffusion.cpp) for these |

## Quick start

Requires an RTX 40 GPU and the CUDA toolkit. Use CUDA 12.8 or newer: it enables
SageAttention2++, which is faster and closer to full precision than the kernel
that older versions get.

```sh
git clone --recursive https://github.com/yongjer/stable-diffusion.cpp
cd stable-diffusion.cpp
cmake -B build -DSD_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

Download the [Z-Image-Turbo files](./docs/rtx40.md#z-image-turbo-files), then run:

```sh
./build/bin/sd-cli \
  --diffusion-model models/z_image_turbo_int8_convrot.safetensors \
  --llm models/qwen_3_4b-Q8_0.gguf \
  --vae models/ae.safetensors \
  --attn-type sage --cfg-scale 1 --steps 8 --flow-shift 3 -W 1024 -H 1024 \
  -p "A blue ceramic mug on a wooden table by a window" -o mug.png
```

`sd-server` takes the same options and keeps the weights in VRAM between images.
Everything else works as in upstream; see the [documentation](./docs/README.md).

## Contributing

Humans and AI agents follow the same rules: show the command, the timing, and the
pixel difference. Start with [CONTRIBUTING.md](./CONTRIBUTING.md). Agents should
also read [AGENTS.md](./AGENTS.md).

## Relation to upstream

This project exists because of the work of [leejet](https://github.com/leejet) and
the [stable-diffusion.cpp contributors](https://github.com/leejet/stable-diffusion.cpp/graphs/contributors),
and of [ggml](https://github.com/ggml-org/ggml),
[SageAttention](https://github.com/thu-ml/SageAttention), and
[CUTLASS](https://github.com/NVIDIA/cutlass). Upstream is merged often, because new
models and their first optimizations arrive there. This fork then has to be faster.
Please do not report problems with this fork to upstream.

Licensed under [MIT](./LICENSE), like upstream.
