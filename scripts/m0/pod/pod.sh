#!/bin/bash
# pod.sh: M0's cells on a RunPod RTX 4090, one cell round per job (docs/log/2026-12-01-m0-baseline-board.md).
# scripts/m0/queue.py submits it through axon-podjob (--timing 4090, on the pod it booked):
#
#   pod.sh ./axon ./board-trace-v1.json ./harness.tar ./SHA256SUMS CELL ROUND
#
# Staged by queue.py on bella (the same four for every job, so a pod gets them once):
#   axon                  main c3bc90d's binary (axon-ec49545, sha256 below)
#   board-trace-v1.json   the agent trace (P2; release 0.1's pin)
#   harness.tar           `git archive` of the commit queue.py runs: scripts/agent_replay.py, scripts/m0/,
#                         scripts/release/boards/payload.py
#   SHA256SUMS            of the three
# Once per pod, under a lock, into $AXON_M0_CACHE (default ~/axon-node/cache/axon-m0): llama.cpp b12387's official
# build (release 0.1's pins) and pod_setup.sh (uv venvs for vLLM 0.34.0 and SGLang 1.0.0 / fallback 0.5.23, the AWQ
# checkpoints at pinned revisions). The GGUFs are the pod's own (./models: models.tsv rows, axon-run --models).
#   P0 N  setup, then every pod cell at smoke size (0.5B / its AWQ, the Pruned-2B MoE), and llama-server on the 30B
#         through the --n-cpu-moe ladder at C = 1 (P3's start line); prints SMOKE PASSED. N: one P0 per harness
#         (0 = the first; out/smoke*-rN after it, so a later smoke never collides with an earlier one's files)
#   P1 R  classic + mix, C = 1/8/16/32, 7B: axon (--parallel 32), vllm-awq, sglang-awq (serve_c.py)
#   P2 R  agent-32k, speeds 1 and 4, 7B: axon, vllm-awq, sglang-awq (agent_replay.py board, round R)
#   P3 R  Qwen3-30B-A3B, classic, C = 1/4/8: axon (--gpu-experts auto, one at a time), llama-server -np 8 with the
#         --n-cpu-moe ladder (NCMOE below; r0 / r1 of 12-01 ran without it: void, a harness bug)
# A real cell runs only on the harness a P0 smoke passed on (AXON_M0_SMOKE_OK, from queue.py). Outputs come back
# in the job's log (payload.py); the job's rc is the cell's.
set -u
RUN=$PWD
die() { echo "STOP: $*"; exit 1; }
want=(./axon ./board-trace-v1.json ./harness.tar ./SHA256SUMS)
[ $# -eq 6 ] || die "usage: pod.sh ${want[*]} CELL ROUND"
for w in "${want[@]}"; do [ "$1" = "$w" ] || die "argument '$1': want $w"; shift; done
CELL=$1 R=$2
case $CELL in P0|P1|P2|P3) ;; *) die "no cell '$CELL'";; esac
[[ "$R" =~ ^[0-9]$ ]] || die "ROUND '$R' isn't 0-9"
AX_SHA=20c10fb46379d131feacd748c321775b66fce6e4f625b207751780e6f274a4fb
TRACE_SHA256=713285ba54487e17035d6757b5e76391b568b45dce776925d699ede3ae3cccdc
B=https://github.com/ggml-org/llama.cpp/releases/download/b12387
NEW_TGZ="llama-b12387-bin-ubuntu-cuda-13.5-x64.tar.gz a2a1df59bcbec3239e052b1b22c4ccb8877de308d891f9ba284c5e19c8824f5e"
NEW_RT="cudart-llama-b12387-bin-ubuntu-cuda-13.5-x64.tar.gz ed84c96b7a0f885365d5fa9e0496404b6f3b0317644b81adcf8081f95ee1fdb6"
echo "POD JOB $CELL r$R on $(hostname) pod ${RUNPOD_POD_ID:-none} $(date '+%F %T %Z')"
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used --format=csv,noheader
sha256sum --quiet -c SHA256SUMS || die "a staged input differs from SHA256SUMS"
[ "$(sha256sum < axon | cut -d' ' -f1)" = $AX_SHA ] || die "./axon isn't the pre-registered binary"
[ "$(sha256sum < board-trace-v1.json | cut -d' ' -f1)" = $TRACE_SHA256 ] || die "the trace isn't board-trace-v1.json"
chmod +x axon
HS=$(sha256sum < harness.tar | cut -d' ' -f1)
if ! mkdir h || ! tar -xf harness.tar -C h; then die "can't unpack harness.tar"; fi
cmp -s "$0" h/scripts/m0/pod/pod.sh || die "this pod.sh isn't the harness's own"
echo "harness.tar sha256 $HS (commit ${AXON_M0_HARNESS_COMMIT:-?})"
if [ "$CELL" != P0 ] && [ "${AXON_M0_SMOKE_OK:-}" != "$HS" ]; then
  die "no P0 smoke passed on this harness ($HS; smoke passed on '${AXON_M0_SMOKE_OK:-none}')"
fi
# axon-node gives every job LD_LIBRARY_PATH = its NVRTC: Axon alone gets it (an arm env); vLLM / SGLang load their own
NV=${LD_LIBRARY_PATH%%:*}; unset LD_LIBRARY_PATH
XC=${XDG_CACHE_HOME:-$HOME/axon-node/cache}
PC=${AXON_M0_CACHE:-$HOME/axon-node/cache/axon-m0}; SD=$PC/sd
mkdir -p "$PC/dl" || die "can't make $PC"
get() {   # URL FILE SHA256
  [ -f "$PC/dl/$2" ] && [ "$(sha256sum < "$PC/dl/$2" | cut -d' ' -f1)" = "$3" ] && return 0
  for t in 1 2 3; do
    curl -fsSL --retry 5 --connect-timeout 30 -C - -o "$PC/dl/$2" "$1" \
      && [ "$(sha256sum < "$PC/dl/$2" | cut -d' ' -f1)" = "$3" ] && return 0
    echo "fetch $2: try $t failed"; rm -f "$PC/dl/$2"
  done
  return 1
}
setup() {
  if [ ! -f "$PC/llama-b12387/OK" ]; then
    rm -rf "$PC/llama-b12387" "$PC/llama-b12387.tmp"; mkdir -p "$PC/llama-b12387.tmp"
    for x in "$NEW_TGZ" "$NEW_RT"; do
      read -r f h <<< "$x"; get "$B/$f" "$f" "$h" || die "fetch $f"
      tar -xzf "$PC/dl/$f" -C "$PC/llama-b12387.tmp" || die "unpack $f"; rm -f "$PC/dl/$f"
    done
    mv "$PC"/llama-b12387.tmp/cudart-llama-b12387-bin-ubuntu-cuda-13.5-x64/* "$PC/llama-b12387.tmp/llama-b12387/" \
      && rmdir "$PC/llama-b12387.tmp/cudart-llama-b12387-bin-ubuntu-cuda-13.5-x64" || die "b12387 layout"
    echo ok > "$PC/llama-b12387.tmp/OK"; mv "$PC/llama-b12387.tmp" "$PC/llama-b12387"; echo "b12387: fetched and checked"
  fi
  SD_ROOT=$SD SD_NO_CACHE=1 SD_MODELS=awq,awq05 bash h/scripts/m0/pod/pod_setup.sh || echo "pod_setup: a step failed (see $SD/setup-times.tsv)"
  cat "$SD/setup-times.tsv"
  { for f in model-00001-of-00002.safetensors:4ad6e70f93823a9228931615e04b5e9293854c236fb4bd5f85e27f3b600605ad \
             model-00002-of-00002.safetensors:920a8cc9d3c81668f18014a69bb041ab8bab22a31640a713f90f5e7580e2f126; do
      [ "$(sha256sum < "$SD/hf/qwen2.5-7b-awq/${f%%:*}" | cut -d' ' -f1)" = "${f##*:}" ] || { echo "AWQ ${f%%:*}: sha256 differs"; exit 1; }
    done; echo "AWQ 7B safetensors: sha256 = HF's lfs oids"; } || die "the AWQ checkpoint isn't the pinned one"
}
exec 9> "$PC/.lock"; flock 9; ( setup ) || exit 1; flock -u 9
NEW=$PC/llama-b12387/llama-b12387
SGL_VER=$(cat "$SD/sgl-version" 2>/dev/null || echo none)
echo "engines: vllm $([ -x "$SD/venv-vllm/bin/vllm" ] && "$SD/venv-vllm/bin/python" -c 'import vllm; print(vllm.__version__)' 2>/dev/null || echo none); sglang $SGL_VER; llama b12387"
CU=$(cat "$SD/sgl-cuda-home" 2>/dev/null)
SGENV=(--arm-env "sglang-awq:CUDA_HOME=$CU" --arm-env "sglang-awq:LD_LIBRARY_PATH=$CU/lib"
       --arm-env "sglang-awq:SGLANG_JIT_CACHE_DIR=$SD/sgl-jit" --arm-env "sglang-awq:HF_HUB_OFFLINE=1"
       --arm-env "sglang-awq:CXX=c++" --arm-env "sglang-awq:PATH=$SD/venv-sgl/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin")
AXENV=(--arm-env "axon:LD_LIBRARY_PATH=$NV" --arm-env "axon:XDG_CACHE_HOME=$XC")
ENG=(--axon "$RUN/axon" --vllm "$SD/venv-vllm/bin/vllm" --sglang-python "$SD/venv-sgl/bin/python"
     --arm vllm-awq=vllm --arm sglang-awq=sglang "${SGENV[@]}" "${AXENV[@]}")
MD=$RUN/models
need() { for f in "$@"; do [ -s "$MD/$f" ] || die "this pod has no models/$f"; done; }
O=$RUN/out; mkdir -p "$O"
{ date '+%F %T %Z'; nvidia-smi; echo "host $(hostname) pod ${RUNPOD_POD_ID:-none}; $(nproc) vCPU; $(grep -m1 'model name' /proc/cpuinfo)"
  free -m | head -2; df -h "$PC" | tail -1; echo "harness $HS"; cat "$SD/setup-times.tsv" 2>/dev/null
  cat "$SD"/logs/kernels-*.txt 2>/dev/null; echo "sglang $SGL_VER"; (cd "$MD" && sha256sum -- *.gguf 2>/dev/null)
} > "$O/hw-$CELL-r$R.txt" 2>&1
PY=python3
M7=$MD/Qwen2.5-7B-Instruct-Q4_K_M.gguf; M30=$MD/Qwen_Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf
M05=$MD/qwen2.5-0.5b-q4_k_m.gguf; MOE=$MD/Qwen3-30B-A3B-Instruct-Pruned-2B.Q4_K_M.gguf
# llama MoE: the pre-registered --n-cpu-moe ladder, verbatim (docs/log/2026-12-01-m0-baseline-board.md, Arms: "from 4
# upward (4, 6, 8, ..., 24): the first value that starts and answers wins"). serve_c.py stops a MoE llama arm without it.
NCMOE=4,6,8,10,12,14,16,18,20,22,24
SFX=; [ "$R" = 0 ] || SFX=-r$R
rc=0
case $CELL in
  P0)
    need qwen2.5-0.5b-q4_k_m.gguf Qwen3-30B-A3B-Instruct-Pruned-2B.Q4_K_M.gguf Qwen_Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf
    $PY -u h/scripts/m0/pod/serve_c.py --engines axon,vllm-awq,sglang-awq "${ENG[@]}" --model "$M05" \
      --hf-model "$SD/hf/qwen2.5-0.5b-awq" --cs 2 --workloads classic,mix --ctx 8192 --round 0 --out "$O/smoke-serve$SFX" \
      2>&1 | tee "$O/smoke-serve$SFX.log"
    $PY -u h/scripts/agent_replay.py board --engines axon,vllm-awq,sglang-awq "${ENG[@]}" --hf-model "$SD/hf/qwen2.5-0.5b-awq" \
      --kv f16 --rounds 1 --speeds 1 --model "$M05" --trace "$RUN/board-trace-v1.json" --window-s 60 --scale 0.15 \
      --clip 32768 --port 18610 --out "$O/smoke-agent$SFX" 2>&1 | tee "$O/smoke-agent$SFX.log"
    $PY -u h/scripts/m0/pod/serve_c.py --engines axon,llama "${ENG[@]}" --arm-env axon:AXON_GPU_EXPERTS=auto \
      --axon-parallel 0 --llama-server "$NEW/llama-server" --llama-env "LD_LIBRARY_PATH=$NEW" --llama-parallel 8 \
      --kv-tokens 65536 --llama-ncmoe "$NCMOE" --model "$MOE" --cs 1,2 --workloads classic --ctx 8192 --round 0 \
      --out "$O/smoke-moe$SFX" 2>&1 | tee "$O/smoke-moe$SFX.log"
    # P3's llama start line on the 30B itself, C = 1: a ladder that can't place it stops the lane before any P3 round
    $PY -u h/scripts/m0/pod/serve_c.py --engines llama "${ENG[@]}" \
      --llama-server "$NEW/llama-server" --llama-env "LD_LIBRARY_PATH=$NEW" --llama-parallel 8 \
      --kv-tokens 65536 --llama-ncmoe "$NCMOE" --model "$M30" --cs 1 --workloads classic --ctx 8192 --round 0 \
      --port 19850 --out "$O/smoke-moe30$SFX" 2>&1 | tee "$O/smoke-moe30$SFX.log"
    bad=0
    grep -q 'SERVE END ok' "$O/smoke-serve$SFX.log" || { echo "SMOKE FAIL: serve cells"; bad=1; }
    grep -q 'BOARD END ok' "$O/smoke-agent$SFX.log" || { echo "SMOKE FAIL: agent cell"; bad=1; }
    grep -q 'SERVE END ok' "$O/smoke-moe$SFX.log" || { echo "SMOKE FAIL: MoE serve cells"; bad=1; }
    grep -q 'SERVE END ok' "$O/smoke-moe30$SFX.log" || { echo "SMOKE FAIL: the 30B's llama ladder"; bad=1; }
    if [ $bad = 0 ]; then echo "SMOKE PASSED pod harness tar sha256 $HS (commit ${AXON_M0_HARNESS_COMMIT:-?}) sglang $SGL_VER"
    else rc=1; fi ;;
  P1)
    need Qwen2.5-7B-Instruct-Q4_K_M.gguf
    $PY -u h/scripts/m0/pod/serve_c.py --engines axon,vllm-awq,sglang-awq "${ENG[@]}" --model "$M7" \
      --hf-model "$SD/hf/qwen2.5-7b-awq" --axon-parallel 32 --cs 1,8,16,32 --workloads classic,mix --ctx 8192 \
      --round "$R" --out "$O/P1" 2>&1 | tee "$O/P1-r$R.log"
    grep -q 'SERVE END' "$O/P1-r$R.log" || rc=1 ;;
  P2)
    need Qwen2.5-7B-Instruct-Q4_K_M.gguf
    $PY -u h/scripts/agent_replay.py board --engines axon,vllm-awq,sglang-awq "${ENG[@]}" --hf-model "$SD/hf/qwen2.5-7b-awq" \
      --rotate-engines --kv f16 --round-offset "$R" --rounds 1 --speeds 1,4 --model "$M7" --trace "$RUN/board-trace-v1.json" \
      --window-s 600 --scale 0.15 --clip 32768 --port $(( 18700 + 20 * R )) --out "$O/P2" 2>&1 | tee "$O/P2-r$R.log"
    grep -q 'BOARD END' "$O/P2-r$R.log" || rc=1 ;;
  P3)
    need Qwen_Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf
    $PY -u h/scripts/m0/pod/serve_c.py --engines axon,llama "${ENG[@]}" --arm-env axon:AXON_GPU_EXPERTS=auto \
      --axon-parallel 0 --llama-server "$NEW/llama-server" --llama-env "LD_LIBRARY_PATH=$NEW" --llama-parallel 8 \
      --kv-tokens 65536 --llama-ncmoe "$NCMOE" --model "$M30" --cs 1,4,8 --workloads classic --ctx 8192 --round "$R" --out "$O/P3" \
      2>&1 | tee "$O/P3-r$R.log"
    grep -q 'SERVE END' "$O/P3-r$R.log" || rc=1 ;;
esac
cd "$RUN" || exit 1
tar -czf result.tgz out || die "can't pack out/"
if [ "$(stat -c %s result.tgz)" -gt 30000000 ]; then
  echo "out/ packs to $(stat -c %s result.tgz) bytes: sending it without *.log"
  tar -czf result.tgz --exclude='*.log' out || die "can't pack out/"
fi
$PY h/scripts/release/boards/payload.py emit result.tgz "m0:$CELL:$R" || die "payload"
echo "POD END rc $rc"
exit $rc
