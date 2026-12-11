#!/usr/bin/env bash
set -euo pipefail

root="${QWEN4_ROOT:-$HOME/lab/qwen4}"
src="$root/llama.cpp"
models="$root/models"
cmake_bin="${CMAKE_BIN:-cmake}"
CUDACXX="${CUDACXX:-$(command -v nvcc || true)}"
commit=2fff9e6bad31c9f8aaa1473424705a5ee62fd831
model_revision=a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11
mkdir -p "$root" "$models"
: "${CUDACXX:?Set CUDACXX to the CUDA compiler if nvcc is not on PATH}"

if [[ ! -d "$src/.git" ]]; then
  git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "$src"
fi
git -C "$src" fetch --depth 1 origin "$commit"
git -C "$src" checkout --detach "$commit"
"$cmake_bin" --version
"$cmake_bin" -S "$src" -B "$root/build" -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DGGML_CUDA_NCCL=OFF -DCMAKE_CUDA_COMPILER="$CUDACXX" -DCMAKE_CUDA_ARCHITECTURES=89
"$cmake_bin" --build "$root/build" --config Release -j 8 --target llama-server

download() {
  local file="$1"
  local url="https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/resolve/$model_revision/$file?download=true"
  if [[ ! -s "$models/$file" ]]; then
    for attempt in {1..10}; do
      if curl --fail --location --retry 5 --retry-delay 3 --connect-timeout 20 --speed-time 60 --speed-limit 1024 --continue-at - \
        --output "$models/$file.part" "$url"; then
        mv "$models/$file.part" "$models/$file"
        return 0
      fi
      sleep 3
    done
    return 1
  fi
}

files=(Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf mtp-Qwen4-35B-A3B-Q4_0.gguf)
pids=()
for file in "${files[@]}"; do download "$file" & pids+=("$!"); done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
if [[ "$status" != 0 ]]; then exit "$status"; fi
printf 'llama.cpp commit: %s\n' "$commit"
printf 'GGUF revision: %s\n' "$model_revision"
printf 'llama-server: %s\n' "$root/build/bin/llama-server"
printf 'model: %s\n' "$models/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"
