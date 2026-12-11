# Benchmark protocol

Benchmark one model profile at a time, after the server is healthy and competing GPU workloads are idle. `throughput.py` disables prompt-cache reuse, tokenizes each target with the active server, and reports per-request prefill/decode separately from end-to-end generated throughput.

## Qwen4

Measured configuration and results are recorded in [`qwen4.md`](qwen4.md).

The tuned profile uses a 65,536-token server context, one request slot, Q4_K_M weights, Q8_0 K/V cache, batch/ubatch 4,096/1,024, and MTP n-max 2. Compare cold single-request runs at 8K and 32K; then restart with `QWEN_MTP=0` to measure the draft's contribution. Compare all four cards against two cards with `QWEN_CUDA_DEVICES=0,1 QWEN_TENSOR_SPLIT=1,1`.

```bash
python3 throughput.py --api-key-file "$QWEN_API_KEY_FILE" --context-limit 65536 --concurrency 1 --max-tokens 128
```

For a two-request comparison, set the server's total context to 131,072 (65,536 per slot) and `QWEN_PARALLEL=2`. Keep each request below the per-slot limit:

```bash
python3 throughput.py --api-key-file "$QWEN_API_KEY_FILE" --context-limit 65536 --concurrency 2 --max-tokens 128
```

Only after short runs are stable, test longer prompts by increasing `QWEN_CTX_SIZE` and the harness's `--context-limit` together. Report model revision, llama.cpp commit, full launch arguments, context, parallel slots, MTP state, actual tokens, GPU memory, prefill, decode, end-to-end rate and failures.

## Qwen3.8 Flash Next

Its prior cache tuning, MTP comparison and two-slot capacity stress are preserved in [`moe-cache-tuning.md`](moe-cache-tuning.md). Its launcher and service remain separate on port 11328; Qwen4 uses port 11329.

End-to-end generated tok/s includes prompt processing and is not a decode-speed measure. The two model profiles must not run simultaneously during single-model speed comparisons because they share the same GPUs.
