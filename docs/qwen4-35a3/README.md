# Qwen4-35B-A3B on the B70

Family index. Keep Qwen3.x, Nemotron, Muse, and Ornith numbers on their own pages.

| Path | What it is |
|---|---|
| [QWEN4-MOE-VLLM-XPU.md](QWEN4-MOE-VLLM-XPU.md) | Recipe: build the image, download the model, launch, measure |
| `benchmarks/qwen4-35a3/launch-qwen4-mtp2.sh` | Default serve: MTP2, 153,600 context, tool calls |
| `results/qwen4-35a3/single-session-20261205.json` | Raw timings from the first single-session run |
| `patches/qwen4-exp-7c02656e8b.patch` | The Qwen4 part of pull request #71939, taken from commit `7c02656e8b` |

## Artifact

- Checkpoint: [`Twu31/Qwen4-35B-A3B-INT4-W4A16-LowLatency`](https://huggingface.co/Twu31/Qwen4-35B-A3B-INT4-W4A16-LowLatency), revision `5adb0e01e6f878e138f7fed72e864ba0e74b0733`.
- Base model: [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).
- Quantization: W4A16 GPTQ for the routed experts, shared experts, GDN, and sparse-attention projections. The n-gram table stays in the publisher's FP8 format. This is not an official Qwen quant.

## Route

One Arc Pro B70 with 32 GB, TP1. The 20.5 GB n-gram table lives in host RAM, which is what lets a 32 GB card hold the model at all. Context is 153,600 tokens and speculative decoding runs at MTP depth 2.

## Warnings

1. **This uses a locally built image, not a registry digest.** The base is the public nightly `vllm/vllm-openai-xpu@sha256:2388b13639e10c7f0d754f79cebedabd2d9b36a788373fdba761bda0976a3ac3`. On top of it, the recipe installs transformers `dab8c6c` and applies `patches/qwen4-exp-7c02656e8b.patch`. This is a different generation from every other family page.
2. **The `-exp` config folder is mandatory.** The checkpoint says `qwen4_moe`; the patched vLLM only rewrites the MTP draft to the native class for `qwen4_exp`. Without the folder, the draft falls back to Transformers and tries to put a 38.15 GiB bf16 table on the GPU.
3. **The pull request is moving.** #71939 was rewritten into a stack on #71866 while this recipe was written. The pinned commit `7c02656e8b` is the code that was built and measured here. Do not substitute the current PR head.
4. **One long request at a time.** At 153,600 tokens the KV cache holds 197,889 tokens, which is 1.29x one full request. A second long request waits.
5. **The numbers are single-session.** The decode and prefill figures in the recipe are not an n=5 campaign and do not belong in the public n=5 catalog. The catalog record for this family is a `capability` record, not a benchmark.

## What must not be mixed

- Do not apply the Qwen3.6/3.8 MTP patch pair, the Nemotron grouped-topk/SSU patches, the Ornith DraftINT4 overlays, or the FP8 TP2 stack to this image.
- Do not reuse these numbers for the official FP8 or BF16 checkpoints. They are different artifacts.
- Do not quote the MTP acceptance or decode rate as a cookbook n=5 median until someone runs the campaign contract in [BENCHMARK-FORMAT.md](../BENCHMARK-FORMAT.md).
