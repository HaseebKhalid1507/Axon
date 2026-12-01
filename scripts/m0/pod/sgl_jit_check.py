#!/usr/bin/env python3
"""SGLang JIT toolchain check + pre-warm (pod_setup step `sgl-jit`; also bella's rehearsal).

    <venv-sgl>/bin/python sgl_jit_check.py [--out FILE.json]

sglang 0.5.22 builds its CUDA kernels at first use (`sglang.kernels.jit.load_jit` -> ninja + nvcc, for the GPU's own
arch: sm_90a on the H100, sm_120f on bella) and caches them in $SGLANG_JIT_CACHE_DIR. Our AWQ model needs at least
`awq_marlin_repack` and `gptq_marlin` (fp16) at load (r7f on bella's 8 cores: 4.4 s and 107 s) (bella 1019-111724-a1bb died there: no nvcc). This script, run
with the engine's own environment (CUDA_HOME = the venv's pip CUDA toolkit, HF offline, no system toolkit on PATH):
  1. fails (exit 1) unless nvcc under $CUDA_HOME runs and the host compiler exists: the missing-toolkit class of
     failure surfaces at setup, before a paid cold start;
  2. compiles + loads those modules for THIS GPU's arch into the shared JIT cache, timing each (a pre-warm: on the
     pod it runs on the CPU while Axon's cold start uses the GPU; the engine then finds them cached);
  3. writes {arch, modules: [{name, secs}], total_s, cache_dir} to --out.
A GPU must be visible (sglang picks the target from the device); no GPU memory is allocated beyond a CUDA context.
"""
import json, os, shutil, subprocess, sys, time


def main():
    out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None
    ch = os.environ.get("CUDA_HOME")
    nvcc = os.path.join(ch or "/usr/local/cuda", "bin", "nvcc")
    r = subprocess.run([nvcc, "--version"], capture_output=True, text=True) if os.path.exists(nvcc) else None
    if not r or r.returncode:
        sys.exit(f"sgl-jit: no working nvcc at {nvcc} (CUDA_HOME={ch}): SGLang can't build its JIT kernels")
    cxx = os.environ.get("CXX", "c++")
    if not shutil.which(cxx):
        sys.exit(f"sgl-jit: host compiler {cxx} not found")
    print(f"sgl-jit: nvcc {r.stdout.strip().splitlines()[-1]} at {nvcc}; host compiler {shutil.which(cxx)}")
    import torch
    from sglang.kernels.jit.utils.arch import get_jit_cuda_arch
    arch = get_jit_cuda_arch().target_name
    from sglang.kernels.ops.quantization.awq_marlin_repack import _jit_awq_marlin_repack_module
    from sglang.kernels.ops.gemm.gptq_marlin import _jit_gptq_marlin_module
    jobs = [("awq_marlin_repack", _jit_awq_marlin_repack_module, ()),
            ("gptq_marlin[float16]", _jit_gptq_marlin_module, (torch.float16,))]
    # (bf16 dropped after r7f: AWQ checkpoints run in fp16, and the bf16 variant took another 109 s on 8 cores)
    mods, t_all = [], time.time()
    for name, fn, args in jobs:
        t0 = time.time()
        fn(*args)
        mods.append({"name": name, "secs": round(time.time() - t0, 1)})
        print(f"sgl-jit: {name} for {arch}: {mods[-1]['secs']} s")
    res = {"arch": arch, "modules": mods, "total_s": round(time.time() - t_all, 1),
           "cache_dir": os.environ.get("SGLANG_JIT_CACHE_DIR", "~/.cache/sglang/jit")}
    print("sgl-jit: " + json.dumps(res))
    if out:
        json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
