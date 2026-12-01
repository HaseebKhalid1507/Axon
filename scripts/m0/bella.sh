#!/bin/bash
# bella.sh CELL ROUND: one M0 job on bella (axon-run --timing bella, the owner-asleep window; smoke: a normal job).
# docs/log/2026-12-01-m0-baseline-board.md has the cells, arms and rules. queue.py submits one job per cell round.
#   B1 R    agent-32k, 7B q8, speeds 1 and 4, arms axon / axon-cram / llama (agent_replay.py board, round R)
#   B1x R   agent-32k, speed 1: 7B f16, then Qwen3-8B q8 (same arms)
#   B2 R    synaps-4x8, 7B q8, the same three arms (cells.py), send cap 1500 s
#   B3a R   switch on gpt-oss-20b (axon auto, one at a time / llama -np 4, --n-cpu-moe ladder)
#   B3b R   synaps-4x8 on gpt-oss-20b, the same two arms, send cap 1200 s
#   B4a R   Qwen3-30B-A3B gen at --gpu-experts auto (ctx 8k, 32k) + llama-bench's -ncmoe ladder (gen30b.sh)
#   B4b R   the same with every expert on the CPU (--gpu-experts 0, -ncmoe 48)
#   smoke 0 every cell above at smoke size: qwen2.5-0.5B (dense) and the Pruned-2B qwen3moe (MoE), real engines
#   startcheck R  every engine arm of B3a, B3b, B4a, B2, B1, B1x on its real model, through the cell's own lines
#           below (cell(), ST=1): each engine starts once with the cell's command line, answers one short request,
#           its placement (Axon's experts, llama's --n-cpu-moe rung) is recorded, and it stops (12-01: P3's lesson,
#           a stand-in model can't catch a fit failure). A normal job; outputs results-startcheck/startcheck/rR/CELL/
# Outputs: ~/.cache/axon-m0/results[-smoke]/CELL/rR/ (never overwritten). Ends with "M0 JOB END ok".
set -u
S=$(cd "$(dirname "$0")" && pwd)
W=$(cd "$S/../.." && pwd)
CELL=${1:?usage: bella.sh CELL ROUND}; R=${2:?usage: bella.sh CELL ROUND}
[[ "$R" =~ ^[0-9]$ ]] || { echo "STOP: ROUND '$R' isn't 0-9"; exit 1; }
AX=${AXON_M0_AXON:-$HOME/.cache/axon-m0/bin/axon-ec49545}
AX_SHA=20c10fb46379d131feacd748c321775b66fce6e4f625b207751780e6f274a4fb
LL=${AXON_M0_LLAMA:-$HOME/.cache/axon-dist/llama-b12387/x/llama-b12387}
MD=${AXON_MODELS:-$HOME/Projects/axon/models}   # bella's models.tsv files (the jobs run from a staged copy)
TR=$HOME/.cache/axon-agent/traces/board-trace-v1.json
smoke=; [ "$CELL" = smoke ] && smoke=1
sfx=${smoke:+-smoke}; [ "$CELL" = startcheck ] && sfx=-startcheck
ST=   # 1: the start check (the cells' engine starts only)
RES=$HOME/.cache/axon-m0/results$sfx
OUT=$RES/$CELL/r$R
[ -e "$OUT" ] && { echo "STOP: $OUT exists (a round is never overwritten)"; exit 1; }
mkdir -p "$OUT"
if [ -z "$smoke" ]; then
  [ "$(sha256sum < "$AX" | cut -d' ' -f1)" = $AX_SHA ] || { echo "STOP: $AX isn't the pre-registered binary"; exit 1; }
  for v in AXON_M0_TIME_SCALE AXON_KV_PAGES AXON_GPU_EXPERTS AXON_KV AXON_PAGED_KV; do
    [ -z "${!v:-}" ] || { echo "STOP: $v is set: a real cell takes the pre-registered configuration"; exit 1; }
  done
fi
unset LD_LIBRARY_PATH
export AXON_THREADS=${AXON_THREADS:-16}
hw() {
  { date '+%F %T %Z'; nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used,power.limit,clocks.max.sm --format=csv
    echo "host $(hostname); $(nproc) threads; $(grep -m1 'model name' /proc/cpuinfo)"; uptime; free -m | head -2
    echo "harness ${AXON_M0_HARNESS:-$(git -C "$W" rev-parse HEAD 2>/dev/null) (git)}"
    echo "axon $(sha256sum < "$AX" | cut -c1-16) $("$AX" --version 2>&1 | head -1); llama $(sha256sum < "$LL/llama-server" | cut -c1-16)"
    echo "env: $(env | grep -E '^AXON_' | grep -v TRAILER | sort | tr '\n' ' ')"
    nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
  } > "$1" 2>&1
}
hw "$OUT/hw.txt"; cat "$OUT/hw.txt"
LENV=(--llama-env "LD_LIBRARY_PATH=$LL")
A3=("--llama-args=--no-cache-idle-slots -ub 2048")   # the 11-17 sweep's winner (A3) on top of the board's defaults
CRAM=(--arm axon-cram=axon:--cache-ram,6G)
OSS_LADDER=4,6,8,10,12,14,16,18,20,24
probe() {   # MODEL KV -> Axon's GPU pool in tokens (its default flags), printed as POOL N
  python3 -u "$S/cells.py" probe --model "$1" --kv "$2" --engines axon --axon "$AX" --clip 32768 --out "$OUT/probe-$2" \
    --port $(( 19000 + 10 * R )) 2>&1 | tee "$OUT/probe-$2.log" | grep -E '^POOL ' | awk '{print $2}'
}
board() {   # MODEL KV SPEEDS PORT SUBDIR: agent-32k, one round (R), three arms on Axon's pool
  local pool; pool=$(probe "$1" "$2"); [ -n "$pool" ] && [ "$pool" -gt 0 ] || { echo "STOP: no pool from the probe"; exit 1; }
  echo "== agent-32k $(basename "$1") kv $2 speeds $3: Axon's pool $pool tokens = llama's budget"
  local extra=(); [ -n "$smoke" ] && extra=(--window-s 60); [ -n "$ST" ] && extra+=(--start-only)
  python3 -u "$W/scripts/agent_replay.py" board --engines axon,axon-cram,llama "${CRAM[@]}" --axon "$AX" \
    --llama-server "$LL/llama-server" "${LENV[@]}" "${A3[@]}" --kv-tokens "$pool" --rotate-engines --kv "$2" \
    --round-offset "$R" --rounds 1 --speeds "$3" --model "$1" --trace "$TR" --window-s 600 --scale 0.15 --clip 32768 \
    "${extra[@]}" --port "$4" --out "$OUT/$5" || echo "board rc $? (its runs and failures are in $OUT/$5)"
}
synaps() {   # MODEL KV ENGINES POOL CAP PORT SUBDIR [cells.py args...]
  local m=$1 kv=$2 eng=$3 pool=$4 cap=$5 port=$6 sub=$7; shift 7
  local sm=(); [ -n "$smoke" ] && sm=(--smoke); [ -n "$ST" ] && sm+=(--start-only)
  python3 -u "$S/cells.py" run synaps "${sm[@]}" --model "$m" --kv "$kv" --engines "$eng" --round "$R" --pool "$pool" \
    --cap-s "$cap" --drain-s "${DRAIN:-300}" --axon "$AX" --llama-server "$LL/llama-server" "${LENV[@]}" --port "$port" \
    --out "$OUT/$sub" "$@" || echo "synaps rc $?"
}
switch() {   # MODEL PORT SUBDIR [cells.py args...]
  local m=$1 port=$2 sub=$3; shift 3
  local sm=(); [ -n "$smoke" ] && sm=(--smoke); [ -n "$ST" ] && sm+=(--start-only)
  python3 -u "$S/cells.py" run switch "${sm[@]}" --model "$m" --kv f16 --engines axon,llama --round "$R" \
    --axon "$AX" --axon-parallel 0 --llama-server "$LL/llama-server" "${LENV[@]}" --llama-parallel 4 --port "$port" \
    --out "$OUT/$sub" "$@" || echo "switch rc $?"
}
M7=$MD/Qwen2.5-7B-Instruct-Q4_K_M.gguf; M8=$MD/Qwen3-8B-Q4_K_M.gguf; OSS=$MD/gpt-oss-20b-MXFP4.gguf
M30=$MD/Qwen_Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf
GR=3   # gen30b.sh's rounds (the start check: start)
cell() {   # CELL: one real cell's body (its round is R, its outputs under OUT)
case $1 in
  B1)  board "$M7" q8 1,4 $(( 18600 + 20 * R )) board-7b-q8 ;;
  B1x) board "$M7" f16 1 $(( 18800 + 20 * R )) board-7b-f16
       board "$M8" q8 1 $(( 18900 + 20 * R )) board-q3-8b-q8 ;;
  B2)  pool=$(probe "$M7" q8); [ -n "$pool" ] || { echo "STOP: no pool"; exit 1; }
       echo "== synaps-4x8 7B q8: Axon's pool $pool tokens (the evictors' size and llama's budget)"
       synaps "$M7" q8 axon,axon-cram,llama "$pool" 1500 $(( 19200 + 20 * R )) synaps-7b-q8 "${CRAM[@]}" "${A3[@]}" ;;
  B3a) switch "$OSS" $(( 19400 + 20 * R )) switch-oss --arm axon=axon::AXON_GPU_EXPERTS=auto --llama-ncmoe $OSS_LADDER "${A3[@]}" ;;
  B3b) synaps "$OSS" f16 axon,llama 131072 1200 $(( 19600 + 20 * R )) synaps-oss --axon-parallel 0 --llama-parallel 4 \
         --kv-tokens 131072 --arm axon=axon::AXON_GPU_EXPERTS=auto --llama-ncmoe $OSS_LADDER "${A3[@]}" ;;
  B4a) bash "$S/gen30b.sh" "$AX" "$LL" "$M30" auto "$OUT" $GR || { echo "STOP: B4a failed"; exit 1; } ;;
  B4b) bash "$S/gen30b.sh" "$AX" "$LL" "$M30" cpu "$OUT" $GR || { echo "STOP: B4b failed"; exit 1; } ;;
  *) echo "STOP: no cell '$1'"; exit 1 ;;
esac
}
case $CELL in
  startcheck)
       ST=1; GR=start; base=$OUT
       # B4b is NOT RUN (read.py NOT_RUN: Axon's all-CPU experts don't fit bella's RAM next to the owner's session)
       for c in B3a B3b B4a B2 B1 B1x; do   # one engine at a time; a cell that fails doesn't stop the others
         echo "== start check $c"
         ( OUT=$base/$c; mkdir -p "$OUT"; cell "$c" ) || echo "STARTCHECK $c rc $?"
       done
       python3 "$S/read.py" startcheck "$base" 2>&1 | tail -40 ;;
  smoke)
       DRAIN=60   # the smoke's drain after its cap (a real cell: 300 s, pre-registered)
       # AXON_KV_PAGES=512, one 32k-token sequence (release 0.1's smoke pool, so the evictors stay small): the dense
       # 0.5B cells only. Axon refuses a set page count where no paged pool exists (a MoE serves one request at a time:
       # exit 2), so the MoE cells run the way B3a / B3b do, without it. 12-01: smoke 9d8c exported it for every cell
       # and lost Axon's two MoE arms.
       M05=$MD/qwen2.5-0.5b-q4_k_m.gguf; MOE=$MD/Qwen3-30B-A3B-Instruct-Pruned-2B.Q4_K_M.gguf
       TR=$HOME/.cache/axon-agent/traces/board-trace-v1.json
       AXON_KV_PAGES=512 board "$M05" q8 1 18700 board-05b-q8
       pool=$(AXON_KV_PAGES=512 probe "$M05" q8)
       AXON_KV_PAGES=512 synaps "$M05" q8 axon,axon-cram,llama "${pool:-32768}" 600 19210 synaps-05b-q8 "${CRAM[@]}" "${A3[@]}"
       switch "$MOE" 19410 switch-moe --arm axon=axon::AXON_GPU_EXPERTS=auto --llama-ncmoe 0,4,8 "${A3[@]}"
       synaps "$MOE" f16 axon,llama 32768 300 19610 synaps-moe --axon-parallel 0 --llama-parallel 4 --kv-tokens 32768 \
         --arm axon=axon::AXON_GPU_EXPERTS=auto --llama-ncmoe 0,4,8 "${A3[@]}"
       bash "$S/gen30b.sh" "$AX" "$LL" "$MOE" smoke "$OUT/gen" 1 || echo "smoke gen failed" ;;
  *) cell "$CELL" ;;
esac
python3 "$S/read.py" check "$OUT" 2>&1 | tail -20
echo "M0 JOB END ok ($CELL r$R; outputs $OUT)"
