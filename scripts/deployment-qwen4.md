# Qwen4 deployment profile

`bootstrap-qwen4.sh` pins llama.cpp at `2fff9e6bad31c9f8aaa1473424705a5ee62fd831` and the official GGUF pack at `a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11`, then downloads Q4_K_M shards plus the Q4_0 MTP sidecar. Set `QWEN4_ROOT` to a data volume with at least 40 GB free before running it; the default is `$HOME/lab/qwen4`. Set `CMAKE_BIN` to CMake 3.18 or later and `CUDACXX` to the CUDA compiler if either is missing from `PATH`. NCCL is disabled because the installed NCCL headers lack a field used by current llama.cpp; layer-split CUDA execution remains enabled. The script does not install system packages.

The current profile omits the vision projector and measures text-only throughput.

Set `LLAMA_SERVER_BIN`, `QWEN_MODEL` (first model shard), `QWEN_MTP_MODEL` (draft sidecar), and `QWEN_API_KEY_FILE`, then run `serve-qwen4.sh`. It binds to loopback on port 11329 and defaults to a 65,536-token context with one slot, all four GPUs, Q8_0 K/V, lazy PLE loading and MTP. Set `QWEN_MTP=0` for prompt-heavy requests with shorter outputs. `QWEN_CTX_SIZE`, `QWEN_PARALLEL`, `QWEN_CUDA_DEVICES`, `QWEN_TENSOR_SPLIT`, `QWEN_SPLIT_MODE` and `QWEN_MTP_N_MAX` control the benchmark variants.

Basalt is a useful reference for Qwen4 packaging and model-specific features, but its current NVIDIA runtime requires Blackwell and CUDA 13. Its Qwen4 guide uses MTP for layer-split serving; this profile tests the same drafter with llama.cpp. Basalt's Blackwell throughput figures do not transfer to Ada RTX 4090s.

On four RTX 4090s, the equal layer split with MTP reached 140 tok/s decode on 8K and 32K prompts. Without MTP, decode was 123–126 tok/s, while prompt throughput rose to 9.8–11.9K tok/s and end-to-end throughput improved for the 128-token response workload. Full results and the two-GPU comparison are in [`../benchmarks/qwen4.md`](../benchmarks/qwen4.md).
