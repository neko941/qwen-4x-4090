# Qwen4-35B-A3B on RTX 4090

## Setup

- Four RTX 4090 24 GB cards (Ada, SM 89); CUDA toolkit 11.8; Ubuntu 20.04.
- `llama.cpp` commit `2fff9e6bad31c9f8aaa1473424705a5ee62fd831`.
- Official `ggml-org/Qwen4-35B-A3B-GGUF` revision `a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11`; Q4_K_M weights and Q4_0 MTP draft.
- Text-only, 65,536-token context per slot, Q8_0 K/V, flash attention, lazy PLE loading, layer split, one slot unless specified.
- Each case used three cold-prompt runs at the target length and 128 generated tokens. Prompt cache reuse was disabled. End-to-end rates count generated tokens over request wall time; prefill/decode are llama.cpp's per-request timings.

## Clean single-request results

Rates are median tokens per second. `End-to-end` is aggregate generated throughput for the one request.

| GPUs | MTP | Prompt | Prefill | Decode | End-to-end |
|---:|:---:|---:|---:|---:|---:|
| 4 | on | 8K | 7,454 | 141 | 59.8 |
| 4 | on | 32K | 8,461 | 140 | 25.1 |
| 4 | off | 8K | 9,807 | 126 | 64.7 |
| 4 | off | 32K | 11,890 | 123 | 31.3 |
| 2 | on | 8K | 7,358 | 142 | 60.5 |
| 2 | on | 32K | 7,948 | 142 | 24.5 |

MTP increases single-request decode by about 12% on four GPUs. Without MTP, four GPUs process prompts faster and complete these 128-token responses sooner. Two-GPU MTP matched four-GPU MTP decode within measurement noise, but prompt processing was slower.

**Four-GPU recommendation:** use the default equal layer split with MTP for long generations; set `QWEN_MTP=0` for prompt-heavy requests with shorter outputs. Keep one slot for lowest single-request latency. The tested two-slot, two-GPU MTP profile produced lower aggregate throughput (54.3 tok/s at 8K and 18.7 tok/s at 32K) and is not recommended for this workload.

## Four-GPU placement follow-up

When this follow-up ran, separate workloads were active on some cards, so these numbers are not comparable to the clean results above. They show that rebalancing layers did not recover speed under that mixed load.

| Placement | 8K decode / end-to-end | 32K decode / end-to-end |
|---|---:|---:|
| Equal layer split `1,1,1,1` | 103 / 47.1 | 103 / 20.0 |
| Weighted layer split `2,2,1,1` | 68 / 36.0 | 115 / 20.5 |

The row split failed to load: CUDA reported that the model tensors do not support split buffers. The working four-GPU configuration is `--split-mode layer --tensor-split 1,1,1,1`.

## Launch settings

The default four-GPU generation profile is in [`../scripts/serve-qwen4.sh`](../scripts/serve-qwen4.sh). It uses MTP with draft n-max 3, one slot, Q8_0 K/V and equal layer distribution. Set `QWEN_MTP=0` for the prompt-heavy variant. `QWEN_SPLIT_MODE` and `QWEN_TENSOR_SPLIT` allow further placement experiments.

## Limits

These measurements cover text-only inference and 8K/32K prompts with 128 generated tokens. They do not establish performance for 1M-token contexts, multimodal input, longer generations, or four simultaneous requests. Basalt's Blackwell results are not directly comparable to Ada RTX 4090s.
