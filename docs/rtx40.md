# RTX 40 Performance Guide

What this fork changes for NVIDIA Ada (SM89) GPUs, how it is measured, and where
the remaining time goes. All numbers are from one RTX 4060 Ti 16 GB (34 SMs,
288 GB/s, 165 W).

## Z-Image-Turbo files

All files come from
[Comfy-Org/z_image_turbo](https://huggingface.co/Comfy-Org/z_image_turbo). Save
them under `models/`.

| Component | File | Option |
|---|---|---|
| Diffusion model | `split_files/diffusion_models/z_image_turbo_int8_convrot.safetensors` | `--diffusion-model` |
| Text encoder | `split_files/text_encoders/qwen_3_4b.safetensors`, converted to Q8_0 | `--llm` |
| VAE | `split_files/vae/ae.safetensors` | `--vae` |

Convert the text encoder:

```sh
./build/bin/sd-cli -M convert -m models/qwen_3_4b.safetensors -o models/qwen_3_4b-Q8_0.gguf --type q8_0
```

## Recommended options

- `--attn-type sage`. With CUDA 12.8 or newer this selects SageAttention2++.
- Weights in the [INT8 ConvRot format](guides/int8_convrot.md).
- Scaled FP8 diffusion weights need no option. They are converted to INT8 ConvRot
  once while loading, which adds about a second. `--linear-type dit=raw` turns this off.
- `--linear-type dit=i8` for models that only exist as GGUF. It converts on every
  step, at a small cost.
- `sd-server --eager-load` for more than one image.

## Benchmark method

1. Build both programs on the same machine, with the same CUDA image and
   `-DCMAKE_CUDA_ARCHITECTURES=89`.
2. Start `sd-server` with the same weights and flags.
3. Request five or six images with different prompts and seeds. Discard the first two.
4. Report the median job time that the server returns.

Median of the warm images, in seconds. The last two columns are for this fork.

| Model | Upstream | This fork | Sampling | VAE decode | CUDA |
|---|---|---|---|---|---|
| Qwen-Image 2.1 | 9.24 | 7.99 | 6.33 to 6.02 | 2.32 to 1.40 | 12.6 |
| FLUX.2 klein base 4B, FP8 file | 11.74 | 7.26 | 10.43 to 6.19 | 0.96 to 0.75 | 12.9 |
| Z-Image-Turbo | 6.03 | 4.29 | 4.91 to 3.91 | 0.94 to 0.21 | 12.9 |

This fork loads the FLUX.2 klein FP8 weights as INT8. With `--linear-type dit=raw` it
needs 11.37 s.

INT8 changes the image. After one step, the result is closer to BF16 than the FP8
path is, by 3 to 5 dB PSNR on three prompts. After eight steps small differences
grow, so details differ from both.

The images are not bit-identical to upstream, because fused kernels round
differently. With the same seed the composition is the same and small details
move. The Qwen weights are a locally converted finetune, so that row cannot be
reproduced from public files alone.

## Scoreboard

The goal is that every model released in the past year beats upstream on RTX 40.

| Status | Models |
|---|---|
| Faster | Qwen-Image 2.1, FLUX.2 klein, Z-Image-Turbo |
| Not measured | MiniMax-H3, MiniMax-H3-Image, P-H3-Image, FLUX.3 Image Klein, Ideogram 4 and 4.6, MOSS-Image, Krea2, LTX-2.3, LTX-2.5, Fibo 2.0, Mage-Flow, LLaDA-Image, Ming-Image, SenseNova U1.5, ERNIE-Image, Boogu Image, Nucleus-Image, HunyuanVideo 1.5, LingBot-Video, Iris-3B, Anima, Lens, PiD, SeFi-Image, MiniT2I, LongCat Image, HiDream-O1-Image |

## Where one Z-Image step goes

GPU time per step at 1024x1024, about 476 ms in total:

| Part | Time |
|---|---|
| INT8 linear layers | 306 ms |
| Attention | 68 ms |
| Norm, residual, and quantization | 40 ms |
| Attention input and output processing | 38 ms |
| Feed-forward activation quantization | 17 ms |
| Other | 8 ms |

The INT8 GEMMs already run at about 97% of what a standalone CUTLASS benchmark
reaches at these shapes, and they are limited by the 165 W power limit. Most of
the other kernels are limited by memory bandwidth, so removing reads and writes
helps more than removing arithmetic.

## Fused CUDA kernels

| Kernel | Replaces | Source |
|---|---|---|
| `sd.linear_i8.swiglu_split_convrot` | SwiGLU projections, then activation quantization | `src/core/cuda/int8.cu` |
| `sd.linear_i8.rms_affine_convrot` | Output projection, then RMSNorm, residual, and quantization | `src/core/cuda/rms_affine.cu` |
| `sd.linear_i8.sage_rope_attn_convrot` | QKV projection, QK RMSNorm, RoPE, SageAttention, and quantization | `src/core/cuda/sage_attention.cu` |
| `sd.quantize_i8_convrot.concat_swiglu` | SwiGLU, concatenation with the attention output, and quantization in FLUX.2 single-stream blocks | `src/core/cuda/int8.cu` |
| `sd.vae_group_norm.v1` | GroupNorm, affine, and SiLU | `src/core/cuda/vae_group_norm.cu` |
| `sd.vae_channel_rms_norm.v1` | Channel RMSNorm and SiLU without transposes | `src/core/cuda/vae_channel_norm.cu` |
| NHWC VAE operators | FP32 NCHW decoder of FLUX.1-type VAEs | `src/core/cuda/vae_nhwc.cu` |

Set `GGML_CUDA_DISABLE_FUSION=1` to turn fusions off when looking for a bug.

## Known limits

- The FP16 exchange between kernels is enabled only on Ada and only for 2048 to
  8191 tokens. Larger images use the FP32 path.
- Two of the fusions scale activations by 1/64 before FP16. Values above about
  4.19 million would saturate. The largest seen in Z-Image is about 1.1 million.
- Tile sizes were chosen on 34 SMs. Cards with many more SMs, such as the RTX
  4090 with 128, may prefer others.

## Next targets

1. Measure the rest of the scoreboard, starting with models that ship INT8 ConvRot
   weights.
2. Extend the fusions to the DiT blocks of other models. The norm and attention
   fusions are only wired into Z-Image.
3. Keep the residual stream in 16 bits. The fused norm kernel moves about 174 MB
   per call, mostly FP32 residuals. This changes the output, so it needs an image
   review.
4. Choose GEMM tiles from the SM count and the number of waves.
