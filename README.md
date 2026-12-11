# Qwen3.8 Flash Next and Qwen4-35B-A3B on four RTX 4090s

Deployment and tuning record for Qwen3.8 Flash Next and Qwen4-35B-A3B on four RTX 4090s. Keep their model files, launch profiles and service ports separate. The Qwen4 target is a fast, measured llama.cpp configuration; Basalt informs model-specific serving experiments but requires NVIDIA Blackwell hardware, while these cards use Ada (SM 89).

## Repository files

```text
qwen-4x-4090/
├── README.md
├── .gitignore
├── environment.yml
├── benchmarks/
│   ├── README.md
│   ├── moe-cache-tuning.md
│   ├── qwen4.md
│   └── throughput.py
└── scripts/
    ├── bootstrap-qwen4.sh
    ├── deployment.md
    ├── deployment-qwen4.md
    ├── serve.sh
    └── serve-qwen4.sh
```

## Hardware and engine

- Test host: Ubuntu 20.04, 4× RTX 4090 24 GB (SM 89), CUDA toolkit 11.8, 188 GiB system RAM.
- Basalt is not a candidate runtime on this machine: its upstream requirements specify NVIDIA Blackwell (SM 120/121) and CUDA 13. Use it as a reference for Qwen4 model packaging and serving ideas.
- Qwen3.8 Flash Next remains on its existing launcher and port 11328, with its model files and records retained.
- Qwen4 uses a separate launcher on port 11329. The pinned Q4_K_M model and Q4_0 MTP sidecar are running with the CUDA 11.8 llama.cpp build (`2fff9e6`). The tuned four-GPU profile uses MTP n-max 2 and batch/ubatch 4,096/1,024; a 1K prompt with 1,024 generated tokens measured 147 tok/s median decode. Disabling MTP raised 32K prompt processing to 15k tok/s. See [`benchmarks/qwen4.md`](benchmarks/qwen4.md).

## Qwen3.8 Flash Next

The existing model is Huihui v2 Swift IQ3_S on the same four cards. Its measured configuration and throughput records remain in `scripts/deployment.md` and `benchmarks/moe-cache-tuning.md`; they do not describe Qwen4.

## References

- [Qwen4-35B-A3B model card](https://huggingface.co/Qwen/Qwen4-35B-A3B).
- [Official GGUF pack and llama.cpp requirements](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) — includes Q4_K_M weights and Q4_0 MTP sidecar; requires a llama.cpp build with `qwen4_moe` support.
- [Basalt](https://github.com/jesdga95/basalt) — Qwen4 packaging and serving reference; its current NVIDIA path requires Blackwell and CUDA 13.
- [Basalt Qwen4 guide](https://github.com/jesdga95/basalt/blob/main/docs/models/qwen4-35b-a3b.md) — its layer-split path uses MTP; its measured Blackwell throughput is not comparable to these 4090s.
- [llama.cpp MoE cache documentation](https://github.com/ggml-org/llama.cpp/blob/master/docs/moe-cache.md).


