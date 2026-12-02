#!/bin/bash
# gen30b.sh AXON LLAMA_DIR MODEL auto|cpu|smoke OUT ROUNDS: M0's B4 (docs/log/2026-12-01-m0-baseline-board.md): the
# largest model on bella, Qwen3-30B-A3B-Instruct-2507 Q4_K_M, single stream: tg128, pp512, pp2100.
#   auto  (B4a, R5): Axon `gen --gpu-experts auto` at ctx 8192 (R5's row: a8k) and 32768 (a32k); llama-bench b12387 at
#         the first --n-cpu-moe of 16, 20, 24, 28, 32, 36, 40, 48 that runs (its experts on the GPU as far as they fit)
#   cpu   (B4b): every expert on the CPU: Axon --gpu-experts 0 (c0, ctx 8192), llama-bench -ncmoe 48
#   smoke: the auto configs on whatever MODEL is given, one round
# ROUNDS = start (M0's start check, bella.sh startcheck): the llama-bench ladder and the warm-up as below, then each
# Axon config's tg128 once (the cell's own command lines), then "B4 START ok" and exit: no measurement.
# ROUNDS interleaved rounds; Axon's configs rotate by round, llama-bench runs after them each round (-r 3, its own
# median). The pattern is #271's oss-b-bella.sh (kurisu): fixed decode prompt, salted pp prompts, one row per run in
# OUT/res.tsv (round, engine/config, metric, tok/s, rc, md5 of the text, experts resident). Placement never changes a
# bit: every Axon config's tg128 text must have ONE md5 (else exit 1). AXON_THREADS = llama-bench -t (16).
set -u
AX=$1; LL=$2; M=$3; MODE=$4; OUT=$5; R=${6:-3}
mkdir -p "$OUT"; : > "$OUT/res.tsv"
T=${AXON_THREADS:-16}
echo "B4 $MODE: $(basename "$M"), $R round(s), threads $T; axon $(sha256sum < "$AX" | cut -c1-16)"
[ -f "$M" ] || { echo "B4 FAIL: $M missing"; exit 1; }
case $MODE in
  auto|smoke) CF=(a8k a32k); NC_LADDER=(16 20 24 28 32 36 40 48); [ "$MODE" = smoke ] && NC_LADDER=(0 4 8) ;;
  cpu) CF=(c0); NC_LADDER=(48) ;;
  *) echo "B4 FAIL: mode $MODE"; exit 1 ;;
esac
S1="The quick brown fox jumps over the lazy dog near the river bank."
P512=$(for i in $(seq 36); do printf "%s " "$S1"; done); P2100=$(for i in $(seq 150); do printf "%s " "$S1"; done)
DP="The history of the Roman Empire"
rate() { grep -o "$1: .*(\([0-9.]*\) tok/s" "$2" | grep -o '[0-9.]* tok/s' | tail -1 | cut -d' ' -f1; }
ax() {   # round config metric
  local f=$OUT/$2-$3-$1 args=() p="$DP" n=128
  case $2 in a8k) args=(--ctx 8192 --gpu-experts auto);; a32k) args=(--ctx 32768 --gpu-experts auto);;
             c0) args=(--ctx 8192 --gpu-experts 0);; esac
  case $3 in pp512) p="Note $RANDOM. $P512"; n=1;; pp2100) p="Note $RANDOM. $P2100"; n=1;; esac
  AXON_THREADS=$T "$AX" gen "$M" "$p" -n $n --device cuda "${args[@]}" > "$f.out" 2> "$f.err"; local rc=$?
  local v; [ "$3" = tg128 ] && v=$(rate decode "$f.err") || v=$(rate "prompt eval" "$f.err")
  local res; res=$(grep -oE '[0-9]+ of [0-9]+ expert layers resident' "$f.err" | head -1)
  printf 'B4\t%s\taxon-%s\t%s\t%s\trc=%s\tmd5=%s\t%s\n' "$1" "$2" "$3" "${v:-NA}" $rc "$(md5sum < "$f.out" | cut -c1-12)" \
    "${res:-0 resident}" | tee -a "$OUT/res.tsv"
  sleep 2
}
LB() { LD_LIBRARY_PATH=$LL "$LL/llama-bench" -m "$M" -ngl 99 -fa 1 -ub 512 -t "$T" "$@"; }
# the -ncmoe that fits (a short run must succeed; most experts on the GPU first)
NC=
for n in "${NC_LADDER[@]}"; do
  if LB -ncmoe "$n" -p 32 -n 8 -r 1 -o json > "$OUT/ladder-$n.json" 2> "$OUT/ladder-$n.err"; then NC=$n; break; fi
  echo "B4 llama-bench -ncmoe $n: failed ($(tail -1 "$OUT/ladder-$n.err"))"
done
echo "B4 llama-bench -ncmoe ${NC:-none} (the first of ${NC_LADDER[*]} that ran)"
# warm the page cache and the kernels once (not measured)
AXON_THREADS=$T "$AX" gen "$M" "$DP" -n 8 --device cuda --ctx 8192 --gpu-experts "$([ "$MODE" = cpu ] && echo 0 || echo auto)" \
  > /dev/null 2> "$OUT/warm.err"; echo "B4 warm-up rc $? $(grep -E 'expert layers resident' "$OUT/warm.err" | head -1)"
if [ "$R" = start ]; then
  [ -n "$NC" ] || { echo "B4 FAIL: no llama-bench -ncmoe of ${NC_LADDER[*]} ran"; exit 1; }
  python3 - "$OUT/ladder-$NC.json" "$NC" >> "$OUT/res.tsv" <<'PY'
import json, sys
rows = json.load(open(sys.argv[1]))
for x in rows:
    m = f"pp{x['n_prompt']}" if x.get('n_prompt') else f"tg{x['n_gen']}"
    print(f"B4\tstart\tllama-ncmoe{sys.argv[2]}\tladder-{m}\t{x['avg_ts']:.2f}\trc=0\tmd5=-\t-")
PY
  for c in "${CF[@]}"; do ax start "$c" tg128; done
  nbad=$(awk -F'\t' '$6 != "rc=0" || $5 == "NA"' "$OUT/res.tsv" | wc -l)
  [ "$nbad" = 0 ] || { echo "B4 FAIL: $nbad bad rows in the start check"; exit 1; }
  echo "B4 START ok: llama-bench -ncmoe $NC; Axon $(grep -h -oE '[0-9]+ of [0-9]+ expert layers resident' "$OUT"/*-tg128-start.err | paste -sd/ -)"
  exit 0
fi
for r in $(seq "$R"); do
  n=${#CF[@]}
  for i in $(seq 0 $(( n - 1 ))); do c=${CF[$(( (i + r - 1) % n ))]}; for m in tg128 pp512 pp2100; do ax "r$r" "$c" "$m"; done; done
  if [ -n "$NC" ]; then
    LB -ncmoe "$NC" -p 512,2100 -n 128 -r 3 -o json > "$OUT/llama-r$r.json" 2> "$OUT/llama-r$r.err"; rc=$?
    python3 - "$OUT/llama-r$r.json" "r$r" "$NC" "$rc" >> "$OUT/res.tsv" <<'PY'
import json, sys
f, r, nc, rc = sys.argv[1:]
try:
    rows = json.load(open(f))
except (OSError, ValueError):
    rows = []
for x in rows:
    m = f"pp{x['n_prompt']}" if x.get('n_prompt') else f"tg{x['n_gen']}"
    print(f"B4\t{r}\tllama-ncmoe{nc}\t{m}\t{x['avg_ts']:.2f}\trc={rc}\tmd5=-\t-")
if not rows:
    print(f"B4\t{r}\tllama-ncmoe{nc}\tall\tNA\trc={rc}\tmd5=-\t-")
PY
    tail -n 3 "$OUT/res.tsv"
  fi
done
python3 - "$OUT/res.tsv" <<'PY'
import collections, statistics as st, sys
d, md5 = collections.defaultdict(list), set()
for l in open(sys.argv[1]):
    f = l.rstrip('\n').split('\t')
    if f[4] != 'NA':
        d[(f[2], f[3])].append(float(f[4]))
    if f[3] == 'tg128' and f[2].startswith('axon'):
        md5.add(f[6])
print("B4 SUMMARY engine-config metric median [min-max] (values)")
for k in sorted(d):
    v = d[k]
    print(f"B4 SUMMARY {k[0]} {k[1]} {st.median(v):.2f} [{min(v):.2f}-{max(v):.2f}] {v}")
print(f"B4 TEXT axon tg128 md5s {sorted(md5)} ({'one' if len(md5) == 1 else 'DIFFER'})")
PY
nbad=$(awk -F'\t' '$2 != "" && ($6 != "rc=0" || $5 == "NA")' "$OUT/res.tsv" | wc -l)
nmd5=$(awk -F'\t' '$4 == "tg128" && $3 ~ /^axon/ {print $7}' "$OUT/res.tsv" | sort -u | wc -l)
[ "$nbad" = 0 ] && [ "$nmd5" -le 1 ] || { echo "B4 FAIL: $nbad bad rows, $nmd5 tg128 md5s"; exit 1; }
echo "B4 DONE"
