# Qwen4 deployment profile

`bootstrap-qwen4.sh` pins llama.cpp at `2fff9e6bad31c9f8aaa1473424705a5ee62fd831` and the official GGUF pack at `a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11`, then downloads Q4_K_M shards plus the Q4_0 MTP sidecar. Set `QWEN4_ROOT` to a data volume with at least 40 GB free before running it; the default is `$HOME/lab/qwen4`. Set `CMAKE_BIN` to CMake 3.18 or later and `CUDACXX` to the CUDA compiler if either is missing from `PATH`. NCCL is disabled because the installed NCCL headers lack a field used by current llama.cpp; layer-split CUDA execution remains enabled. The script does not install system packages.

The current profile omits the vision projector and measures text-only throughput.

Set `LLAMA_SERVER_BIN`, `QWEN_MODEL` (first model shard), `QWEN_MTP_MODEL` (draft sidecar), and `QWEN_API_KEY_FILE`, then run `serve-qwen4.sh`. It binds to loopback on port 11329 and defaults to a 65,536-token context with one slot, all four GPUs, 4,096/1,024 batch/ubatch, Q8_0 K/V, lazy PLE loading and MTP n-max 2. Set `QWEN_MTP=0` for prompt-heavy requests with shorter outputs. `QWEN_CTX_SIZE`, `QWEN_PARALLEL`, `QWEN_CUDA_DEVICES`, `QWEN_TENSOR_SPLIT`, `QWEN_SPLIT_MODE`, `QWEN_BATCH_SIZE`, `QWEN_UBATCH_SIZE`, `QWEN_CACHE_TYPE_K`, `QWEN_CACHE_TYPE_V` and `QWEN_MTP_N_MAX` control benchmark variants.

Basalt is a useful reference for Qwen4 packaging and model-specific features, but its current NVIDIA runtime requires Blackwell and CUDA 13. Its Qwen4 guide uses MTP for layer-split serving; this profile tests the same drafter with llama.cpp. Basalt's Blackwell throughput figures do not transfer to Ada RTX 4090s.

On four RTX 4090s, MTP n-max 2 reached 147 tok/s median decode over three runs with a 1K prompt and 1,024 generated tokens. Batch/ubatch 4,096/1,024 raised no-MTP prefill to 15K tok/s on a 32K prompt; MTP remains faster for longer generation. Full tuning results and tradeoffs are in [`../benchmarks/qwen4.md`](../benchmarks/qwen4.md).
