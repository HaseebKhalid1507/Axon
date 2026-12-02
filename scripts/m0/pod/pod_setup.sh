#!/bin/bash
# pod_setup.sh: M0's copy of axon-devstack runbooks/h100sd/pod_setup.sh (sha256 db61a44a..., the H100 showdown's
# install recipe, 10-19), re-pinned for M0 (docs/log/2026-12-01-m0-baseline-board.md): vLLM 0.34.0, SGLang 1.0.0 with
# 0.5.23 as the pre-registered fallback when 1.0.0 fails its own setup (install, toolkit, layer import, JIT check),
# and the AWQ checkpoints only (7B, and the 0.5B for the smoke). Everything else is the kit's: uv venvs, FlashInfer's
# prebuilt kernels (no nvcc on the pod), the CUDA toolkit as wheels inside SGLang's venv for its JIT, each step timed
# into $ROOT/setup-times.tsv (step, rc, seconds), idempotent (a finished step is skipped). pod.sh runs it once per pod
# under a lock; its steps run in parallel.
#   SD_ENGINES  vllm,sglang (default)      SD_MODELS  awq,awq05 (default)
#   SD_NO_CACHE=1: uv without a persistent cache (the pod's disk: the venvs, the AWQ checkpoint and three GGUFs)
UV_VER=0.13.1; UV_SHA=eadd9d27c134ab5ac1ffd4473b97a741407f3ea238288f03121fc4deddf90220
VLLM_VER=${SD_VLLM_VER:-0.34.0}     # PyPI 2026-11-16; torch 2.14.0, flashinfer-python 0.7.3
SGL_VER=${SD_SGL_VER:-1.0.0}      # PyPI 2026-12-01; torch 2.14.1, sglang-kernel 0.4.11, flashinfer-python[cu13] 0.7.4
SGL_FALLBACK=0.5.23                # PyPI 2026-10-30: only if 1.0.0 fails its setup steps (pre-registered)
HFHUB_VER=2.2.0     # huggingface_hub (hf CLI, hf-xet transfers)
PY=${SD_PYTHON:-3.12}
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=${SD_ROOT:-/root/sd}; ENGINES=${SD_ENGINES:-vllm,sglang}; MODELS=${SD_MODELS:-awq,awq05}
mkdir -p "$ROOT/logs" "$ROOT/hf"
[ -n "${SD_NO_CACHE:-}" ] && { export UV_NO_CACHE=1 TMPDIR=$ROOT/tmp; mkdir -p "$ROOT/tmp"; }   # not /tmp (RAM)
export UV_CACHE_DIR=$ROOT/uv-cache UV_PYTHON_INSTALL_DIR=$ROOT/uv-python HF_HOME=$ROOT/hf-home PATH=$ROOT/bin:$PATH
T=$ROOT/setup-times.tsv
step() {  # step NAME CMD...: run once, log to logs/NAME.log, time it
  local n=$1; shift
  if grep -q "^$n	0	" "$T" 2>/dev/null; then echo "[setup] $n: done before"; return 0; fi
  local t0; t0=$(date +%s); echo "[setup $(date +%T)] $n: start"
  "$@" > "$ROOT/logs/$n.log" 2>&1; local rc=$?
  printf '%s\t%s\t%s\t%s\n' "$n" "$rc" "$(( $(date +%s) - t0 ))" "$(date +%T)" >> "$T"
  echo "[setup $(date +%T)] $n: rc $rc after $(( $(date +%s) - t0 )) s"; return $rc
}
get_uv() {
  command -v uv >/dev/null && uv --version | grep -q "^uv $UV_VER" && { mkdir -p "$ROOT/bin"; ln -sf "$(command -v uv)" "$ROOT/bin/uv"; return 0; }
  curl -sSfL --retry 5 -o "$ROOT/uv.tgz" "https://github.com/astral-sh/uv/releases/download/$UV_VER/uv-x86_64-unknown-linux-gnu.tar.gz" &&
  echo "$UV_SHA  $ROOT/uv.tgz" | sha256sum -c - && mkdir -p "$ROOT/bin" &&
  tar -xzf "$ROOT/uv.tgz" -C "$ROOT/bin" --strip-components 1 && "$ROOT/bin/uv" --version
}
# FlashInfer's prebuilt kernels (10-19: the bella rehearsal's vLLM died in warmup: flashinfer_sample JIT-compiles
# its sampling module with nvcc, and neither bella's rehearsal PATH nor the pod image has a toolkit). The engines run
# in their default (production) config; these wheels make that config work without a compiler.
kernels() {  # kernels VENV NAME: install FlashInfer's precompiled kernels, then prove the sampler loads with no nvcc
  # (FlashInfer's installer runs `python -m pip` and detects the GPU arch: venvs are --seed'ed, run with the GPU visible)
  local py=$ROOT/$1/bin/python
  # FlashInfer's own installer (what `vllm download-kernels` runs): the cubin wheel + the jit-cache providers for
  # the VISIBLE GPU only (--mode minimal: sm90a on the H100, sm120f on bella). The default installs every arch's
  # provider: SGLang's venv went from ~10 to 19 GB in r7b (bella disk) and every extra GB is paid install time.
  # (PIP_NO_CACHE_DIR: its pip would otherwise keep a second copy of these GB-sized wheels in ~/.cache/pip)
  PIP_NO_CACHE_DIR=1 FLASHINFER_DISABLE_VERSION_CHECK=1 "$py" -m flashinfer install-cubin-wheel || return 1
  PIP_NO_CACHE_DIR=1 FLASHINFER_DISABLE_VERSION_CHECK=1 "$py" -m flashinfer install-jit-cache-wheel --mode minimal || return 1
  VIRTUAL_ENV=$ROOT/$1 uv pip freeze 2>/dev/null | grep -i flashinfer | tee "$ROOT/logs/kernels-$2.txt"
  env -u CUDA_HOME -u CUDA_PATH PATH=$(echo "$PATH" | tr : '\n' | grep -v -E 'cuda' | paste -sd:) "$py" -c '
import shutil, sys
assert not shutil.which("nvcc"), "nvcc on PATH: this check must run without a toolkit"
from flashinfer.sampling import get_sampling_module
get_sampling_module()   # loads the prebuilt module; would JIT (and fail) without the jit-cache
print("flashinfer sampling module: prebuilt, loaded without nvcc")' || return 1
  if [ "$2" = sglang ]; then
    # 10-19 bella a1bb: sglang 0.5.22 JIT-builds its kernels (awq_marlin_repack, gptq_marlin, ...) with nvcc + ninja
    # at model load; 7c34 before it: deep_gemm asserts a CUDA home at import. SGLang's own images ship a CUDA toolkit.
    # `pip install sglang==0.5.22` already brings one as wheels (its dependency set resolves nvidia-cuda-nvcc/crt/
    # nvvm 13.4.92 and cccl 13.3.4 under nvidia/cu13, plus ninja in the venv's bin): the kit uses exactly that, as
    # installed (r7b 1019-182816-9c8e: pinning cuda-toolkit 13.0.3 on top DOWNGRADED them; dropped). Only if no nvcc
    # came with it, the toolkit torch pins is added. CUDA_HOME = nvidia/cu13; lib64 -> lib; lib/stubs/libcuda.so ->
    # the driver's libcuda.so.1 (what a toolkit's link stub is for).
    "$py" -c 'import nvidia, os, sys; sys.exit(0 if os.path.exists(os.path.join(list(nvidia.__path__)[0], "cu13", "bin", "nvcc")) else 1)' ||
      VIRTUAL_ENV=$ROOT/$1 uv pip install "cuda-toolkit[nvcc,crt,cccl,cudart,nvvm]==13.0.3" || return 1
    VIRTUAL_ENV=$ROOT/$1 uv pip freeze 2>/dev/null | grep -i -E '^(nvidia-cuda-(nvcc|crt|cccl|runtime)|nvidia-nvvm|ninja|cuda-toolkit)' |
      tee -a "$ROOT/logs/kernels-$2.txt"
    [ -x "$ROOT/$1/bin/ninja" ] || { echo "no ninja in $ROOT/$1/bin"; return 1; }
    local cu; cu=$("$py" -c 'import nvidia, os; print(os.path.join(list(nvidia.__path__)[0], "cu13"))') || return 1
    [ "$cu" = "$ROOT/$1/lib/python3.12/site-packages/nvidia/cu13" ] || { echo "toolkit at $cu, the config expects python3.12 site-packages"; return 1; }
    [ -e "$cu/lib64" ] || ln -s lib "$cu/lib64"
    # r7c: SGLang's JIT links with -lcudart; the wheels ship only libcudart.so.13 (a toolkit has the unversioned
    # dev symlink): add libX.so -> libX.so.<major> for every runtime lib that lacks it
    # (r7e: an earlier version of this line lost its parameter expansion and linked nothing)
    for f in "$cu"/lib/lib*.so.[0-9]*; do
      b=$(printf '%s\n' "$f" | sed 's/\.so\.[0-9].*$/.so/')
      [ -e "$b" ] || ln -s "$(basename "$f")" "$b"
    done
    [ -e "$cu/lib/libcudart.so" ] || { echo "no libcudart.so dev link in $cu/lib"; return 1; }
    local lc; lc=$(ldconfig -p | awk '/libcuda\.so\.1 \(libc6,x86-64\)/ {print $NF; exit}')
    mkdir -p "$cu/lib/stubs"; [ -n "$lc" ] && ln -sfn "$lc" "$cu/lib/stubs/libcuda.so"
    "$cu/bin/nvcc" --version | tail -2 || return 1
    echo "$cu" > "$ROOT/sgl-cuda-home"
    # SGLang as shipped (DeepGEMM switch at its default): its layers must import with this toolkit and no system one
    sgl_env "$cu" timeout 300 "$py" -c '
from sglang.srt.layers.deep_gemm_wrapper import configurer
import sglang.srt.model_executor.model_runner   # most of the layer stack, as the server imports it
print("sglang layers import cleanly with the venv toolkit; ENABLE_JIT_DEEPGEMM =", configurer.ENABLE_JIT_DEEPGEMM)' || return 1
    # r7f: --enable-memory-saver starts SGLang's workers with LD_PRELOAD=torch_memory_saver's cu13 hook, which needs
    # libcudart.so.13 from the dynamic loader (a system toolkit is in ld.so.conf; the pip one isn't): the workers died
    # with "error while loading shared libraries: libcudart.so.13". The engines get LD_LIBRARY_PATH=<cu13>/lib (sgl_env
    # too); prove the preload works that way before SGLang may start.
    local hook="$ROOT/$1/lib/python3.12/site-packages/torch_memory_saver_hook_mode_preload_cu13.abi3.so"
    if [ -e "$hook" ]; then
      sgl_env "$cu" env LD_PRELOAD="$hook" "$py" -c 'print("torch_memory_saver cu13 preload hook loads (LD_LIBRARY_PATH = cu13/lib)")' || return 1
    fi
  fi
}
sgl_env() {  # sgl_env CUDA_HOME CMD...: SGLang's runtime environment (the engine config sets the same)
  local cu=$1; shift
  env -u CUDA_PATH CUDA_HOME="$cu" LD_LIBRARY_PATH="$cu/lib" SGLANG_JIT_CACHE_DIR="$ROOT/sgl-jit" HF_HUB_OFFLINE=1 CXX="${SD_CXX:-c++}" ${SD_CXX:+NVCC_CCBIN="$SD_CXX"} \
    PATH="$ROOT/venv-sgl/bin:$(echo "$PATH" | tr : '\n' | grep -v -E 'cuda' | paste -sd:)" "$@"   # venv bin: ninja (r7b)
}
sgl_jit() {  # compile check + pre-warm of SGLang's AWQ JIT kernels for this GPU, while Axon cold-starts on it
  sgl_env "$(cat "$ROOT/sgl-cuda-home")" "$ROOT/venv-sgl/bin/python" "$HERE/sgl_jit_check.py" --out "$ROOT/logs/sgl-jit.json"
}
venv_vllm() {
  uv venv -q --seed --python "$PY" "$ROOT/venv-vllm" && VIRTUAL_ENV=$ROOT/venv-vllm uv pip install "vllm==$VLLM_VER" &&
  "$ROOT/venv-vllm/bin/python" -c 'import vllm, torch; print("vllm", vllm.__version__, "torch", torch.__version__, torch.version.cuda)' ||
  return 1   # the help dump below must not hide an install failure
  kernels venv-vllm vllm || return 1
  "$ROOT/venv-vllm/bin/vllm" serve --help=all > "$ROOT/logs/vllm-help.txt" 2>&1 || true
}
venv_sgl() {
  uv venv -q --seed --python "$PY" "$ROOT/venv-sgl" && VIRTUAL_ENV=$ROOT/venv-sgl uv pip install "sglang==$SGL_VER" &&
  "$ROOT/venv-sgl/bin/python" -c 'import sglang, torch; print("sglang", sglang.__version__, "torch", torch.__version__, torch.version.cuda)' ||
  return 1
  kernels venv-sgl sglang || return 1
  "$ROOT/venv-sgl/bin/python" -m sglang.launch_server --help > "$ROOT/logs/sglang-help.txt" 2>&1 || true
}
hfget() {  # hfget DIR REPO REVISION
  uv tool run -q --from "huggingface_hub==$HFHUB_VER" hf download "$2" --revision "$3" --local-dir "$ROOT/hf/$1" &&
  du -sb "$ROOT/hf/$1" | cut -f1 > "$ROOT/hf/$1.bytes"
}
step uv get_uv || { echo "[setup] uv failed"; exit 1; }
pids=()
[[ ",$ENGINES," == *,vllm,* ]] && { step venv-vllm venv_vllm & pids+=($!); }
sgl_all() {   # SGLang at SGL_VER; on a failed install / toolkit / JIT step, once more at the fallback version
  if step venv-sgl venv_sgl && step sgl-jit sgl_jit; then echo "$SGL_VER" > "$ROOT/sgl-version"; return 0; fi
  [ "$SGL_VER" = "$SGL_FALLBACK" ] && return 1
  echo "[setup] sglang $SGL_VER failed its setup: the pre-registered fallback $SGL_FALLBACK"
  rm -rf "$ROOT/venv-sgl" "$ROOT/sgl-jit"; sed -i '/^venv-sgl\t/d; /^sgl-jit\t/d' "$T"
  SGL_VER=$SGL_FALLBACK
  step venv-sgl venv_sgl && step sgl-jit sgl_jit && echo "$SGL_VER" > "$ROOT/sgl-version"
}
[[ ",$ENGINES," == *,sglang,* ]] && { sgl_all & pids+=($!); }
[[ ",$MODELS," == *,awq,* ]] && { step hf-awq hfget qwen2.5-7b-awq Qwen/Qwen2.5-7B-Instruct-AWQ b25037543e9394b818fdfca67ab2a00ecc7dd641 & pids+=($!); }
[[ ",$MODELS," == *,fp8,* ]] && { step hf-fp8 hfget qwen2.5-7b-fp8 RedHatAI/Qwen2.5-7B-Instruct-FP8-dynamic a4f1d5442ea284bc8e5a3b3e1a4d528f7d6caacb & pids+=($!); }
[[ ",$MODELS," == *,awq05,* ]] && { step hf-awq05 hfget qwen2.5-0.5b-awq Qwen/Qwen2.5-0.5B-Instruct-AWQ db09cd27ead7fee40cdee309693cf83601b9c899 & pids+=($!); }
fail=0; for p in "${pids[@]}"; do wait "$p" || fail=1; done
echo "[setup $(date +%T)] all steps done, fail=$fail"; cat "$T"
du -sh "$ROOT"/venv-* "$ROOT"/hf/* 2>/dev/null
exit $fail
