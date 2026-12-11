# Qwen4-35B-A3B on RTX 4090

## Setup

- Four RTX 4090 24 GB cards (Ada, SM 89); CUDA toolkit 11.8; Ubuntu 20.04.
- `llama.cpp` commit `2fff9e6bad31c9f8aaa1473424705a5ee62fd831`.
- Official `ggml-org/Qwen4-35B-A3B-GGUF` revision `a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11`; Q4_K_M weights and Q4_0 MTP draft.
- Text-only, 65,536-token context per slot, Q8_0 K/V, flash attention, lazy PLE loading, equal layer split, one slot unless specified.
- Each case used three cold-prompt runs at the target length and 128 generated tokens. Prompt cache reuse was disabled. End-to-end rates count generated tokens over request wall time; prefill/decode are llama.cpp's per-request timings.

## Initial baseline

The first comparison used MTP n-max 3 and llama.cpp's default batch/ubatch of 2,048/512. Rates are three-run medians. `End-to-end` is generated tokens divided by request wall time.

| GPUs | MTP | Prompt | Prefill | Decode | End-to-end |
|---:|:---:|---:|---:|---:|---:|
| 4 | on | 8K | 7,454 | 141 | 59.8 |
| 4 | on | 32K | 8,461 | 140 | 25.1 |
| 4 | off | 8K | 9,807 | 126 | 64.7 |
| 4 | off | 32K | 11,890 | 123 | 31.3 |
| 2 | on | 8K | 7,358 | 142 | 60.5 |
| 2 | on | 32K | 7,948 | 142 | 24.5 |

MTP raised four-GPU decode from 123–126 to about 140 tok/s. No-MTP processed prompts faster. Two-GPU MTP matched four-GPU MTP decode within measurement noise, but prompt processing was slower.

## MTP and batch tuning

On four GPUs, a 1K prompt and 1,024-token generation gave these decode medians across three runs with the default 2,048/512 batch settings:

| MTP n-max | Draft acceptance | Decode | End-to-end |
|---:|---:|---:|---:|
| 1 | 78% | 132.5 | 123.1 |
| 2 | 70% | **147.1** | **134.7** |
| 3 | 49% | 135.5 | 128.6 |

n-max 4 and 5 were also slower in 512-token checks (135.7 and 133.8 decode tok/s). n-max 2 raised decode about 8.5% over n-max 3 in the longer-generation comparison, so the launcher now defaults to 2.

With the final 4,096/1,024 batch settings, a three-run 2,048-token generation retest measured 138.5 tok/s median decode. One response stopped at 1,787 tokens; end-to-end was 134.7 tok/s. Decode varied from 132.0 to 147.7 tok/s across the three samples.

With n-max 2, Q8_0 KV, and batch/ubatch 4,096/1,024, 128-token runs measured:

| MTP | Prompt | Prefill | Decode | End-to-end |
|:---:|---:|---:|---:|---:|
| on | 8K | 9,181 | 133 | 64.4 |
| on | 32K | 11,269 | 123 | 30.2 |
| off | 8K | 11,026 | 126 | 68.0 |
| off | 32K | 15,031 | 123 | 36.6 |

Batch/ubatch 8,192/2,048 and 16,384/4,096 did not beat 4,096/1,024 for no-MTP 32K prefill. Q4_0 KV also failed to improve speed: at 32K and 512 generated tokens, Q8_0 measured 133.6 decode tok/s versus 129.6 with Q4_0.

**Four-GPU recommendation:** use equal layer split, batch/ubatch 4,096/1,024, Q8_0 KV and one slot. Keep MTP n-max 2 for longer generations; set `QWEN_MTP=0` for prompt-heavy requests with short outputs. The tested two-slot, two-GPU MTP profile produced lower aggregate throughput (54.3 tok/s at 8K and 18.7 tok/s at 32K) and is not recommended for this workload.

## Four-GPU placement follow-up

When this follow-up ran, separate workloads were active on some cards, so these numbers are not comparable to the clean results above. They show that rebalancing layers did not recover speed under that mixed load.

| Placement | 8K decode / end-to-end | 32K decode / end-to-end |
|---|---:|---:|
| Equal layer split `1,1,1,1` | 103 / 47.1 | 103 / 20.0 |
| Weighted layer split `2,2,1,1` | 68 / 36.0 | 115 / 20.5 |

The row split failed to load: CUDA reported that the model tensors do not support split buffers. The working four-GPU configuration is `--split-mode layer --tensor-split 1,1,1,1`.

## Launch settings

The default four-GPU profile is in [`../scripts/serve-qwen4.sh`](../scripts/serve-qwen4.sh). It uses MTP n-max 2, batch/ubatch 4,096/1,024, one slot, Q8_0 K/V and equal layer distribution. Set `QWEN_MTP=0` for the prompt-heavy variant. `QWEN_SPLIT_MODE`, `QWEN_TENSOR_SPLIT`, batch sizes and KV types are configurable for additional measurements.

## Limits

These measurements cover text-only inference, mostly 8K/32K prompts, and 128–2,048 generated tokens. They do not establish performance for 1M-token contexts, multimodal input, or four simultaneous requests. Basalt's Blackwell results are not directly comparable to Ada RTX 4090s.
