#!/usr/bin/env python3
"""Session-switch TTFT on a mixture-of-experts model's one cache (`axon serve --cache-ram`, M1).

A MoE model serves one request at a time on one cache, so any other session's request evicts a session's rows.
Without a cache image (main before M1) a switch back re-prefills everything past the prefix the sessions share;
with one, the RAM tier copies the session's pages back. This measures what an agent client sees on a switch:

- `--sessions` sessions (default 3) of about `--tokens` prompt tokens (25,000), each a shared prefix of about
  `--shared` tokens (6,006, synaps-4x8's) and a body of its own, primed once in order (A, B, C);
- then `--turns` rounds round-robin (A B C A B C ...): every turn is a SWITCH (the previous request was another
  session's). A turn sends the session's history (its prompts and replies so far), a newline and about `--new`
  new tokens (157), and takes a `--reply`-token greedy reply (32), streamed;
- in the last round, each session's switch turn is followed at once by a STAY turn of the same session (the same
  kind of delta, no switch): stay TTFT is what the delta's own prefill costs, so switch - stay is the switch's.

Per turn: TTFT (first streamed token), prompt tokens, cached tokens (usage), and the tier's restored tokens
(`axon_kv_ram_restored_tokens_total` before and after). Per server run: the md5 of every reply in order, and per
session: equal across binaries means restore == re-prefill end to end (greedy; the replies feed the next prompts,
so one wrong bit changes every later prompt).

Every binary runs `--rounds` times, interleaved (A B / B A / ...). Raw prompts (/v1/completions). The server gets
`--device cuda --ctx CTX` plus the binary's ARGS; `--env K=V` is set for every server (e.g. AXON_GPU_EXPERTS=auto,
AXON_THREADS=16). RESULT lines are JSON; the summary gives each binary's switch and stay TTFT p50 / p90 / max over
all its rounds, and the median of its rounds' p50s.

usage: moe_switch_bench.py --model M --bin NAME=PATH[:ARGS] ... [--rounds 2] [--sessions 3] [--turns 3]
       [--tokens 25000] [--shared 6006] [--new 157] [--reply 32] [--ctx 32768] [--env K=V ...] [--out FILE]
ARGS are extra `axon serve` flags, comma-separated (e.g. cand=./axon:--cache-ram,6G).
"""

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kv_resume_bench import complete, metric, stream, text, wait_up  # noqa: E402


def words_per_token(port):
    """Words of `text` a prompt token (the model's tokenizer), from a 2,000-word probe."""
    _, u = complete(port, text(999, 2000), 1)
    return 2000 / u["prompt_tokens"]


def pct(xs, q):
    xs = sorted(x for x in xs if x is not None)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else None


def one_round(name, path, extra, env, a, port, rnd):
    cmd = [path, "serve", a.model, "--device", "cuda", "--ctx", str(a.ctx), "--port", str(port)] + extra
    print(f"## {name} r{rnd}: {' '.join(cmd)} {env}", flush=True)
    logp = f"{a.out}.{name}.r{rnd}.server.log"
    log = open(logp, "w")
    e = dict(os.environ)
    e.update(env)
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=e)
    res = {"bin": name, "round": rnd, "turns": []}
    try:
        wait_up(port, proc)
        res["startup_s"] = round(time.perf_counter() - t0, 3)
        wpt = words_per_token(port)
        shared = text(1, int(a.shared * wpt))
        hist = [shared + text(100 + i, int((a.tokens - a.shared) * wpt)) for i in range(a.sessions)]
        md5s = [hashlib.md5() for _ in range(a.sessions)]
        seed = [1000 * (i + 1) for i in range(a.sessions)]
        t = time.perf_counter()
        prime = []
        for i in range(a.sessions):
            r, u = complete(port, hist[i], a.reply)
            md5s[i].update(r.encode())
            hist[i] += r
            prime.append(u["prompt_tokens"])
        res["prime_s"] = round(time.perf_counter() - t, 3)
        res["prime_tokens"] = prime

        def turn(i, kind):
            seed[i] += 1
            p = hist[i] + "\n" + text(seed[i], int(a.new * wpt) + 1)
            r0 = metric(port, "axon_kv_ram_restored_tokens_total")
            ttft, _, r, u = stream(port, p, a.reply)
            r1 = metric(port, "axon_kv_ram_restored_tokens_total")
            md5s[i].update(r.encode())
            hist[i] = p + r
            x = {"kind": kind, "session": i, "ttft": round(ttft, 4),
                 "prompt": u and u["prompt_tokens"],
                 "cached": u and u.get("prompt_tokens_details", {}).get("cached_tokens"),
                 "restored": None if r1 is None else int(r1 - (r0 or 0))}
            res["turns"].append(x)
            print("TURN " + json.dumps({"bin": name, "round": rnd, **x}), flush=True)

        for k in range(a.turns):
            for i in range(a.sessions):
                turn(i, "switch")
                if k == a.turns - 1:
                    turn(i, "stay")
        res["md5"] = [m.hexdigest() for m in md5s]
        res["restored_total"] = metric(port, "axon_kv_ram_restored_tokens_total")
        res["tier_pages"] = metric(port, "axon_kv_ram_pages")
    finally:
        proc.terminate()
        try:
            proc.wait(30)
        except subprocess.TimeoutExpired:
            proc.kill()
        log.close()
    lines = open(logp, errors="replace").read().splitlines()
    res["banner"] = [x.strip() for x in lines if "KV RAM tier" in x or "moe:" in x][:4]
    for kind in ("switch", "stay"):
        v = [x["ttft"] for x in res["turns"] if x["kind"] == kind]
        res[f"{kind}_p50"] = pct(v, 0.5)
    print("RESULT " + json.dumps(res), flush=True)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--bin", action="append", required=True, help="NAME=PATH[:ARGS]")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--sessions", type=int, default=3)
    ap.add_argument("--turns", type=int, default=3)
    ap.add_argument("--tokens", type=int, default=25000)
    ap.add_argument("--shared", type=int, default=6006)
    ap.add_argument("--new", type=int, default=157)
    ap.add_argument("--reply", type=int, default=32)
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--env", action="append", default=[], help="K=V for every server")
    ap.add_argument("--port", type=int, default=18741)
    ap.add_argument("--out", default="moe-switch")
    a = ap.parse_args()
    env = dict(kv.split("=", 1) for kv in a.env)
    bins = []
    for b in a.bin:
        name, rest = b.split("=", 1)
        path, _, args = rest.partition(":")
        bins.append((name, path, [x for x in args.split(",") if x]))
    print("M host", os.uname().nodename, "model", a.model, "env", env, flush=True)
    allres = []
    for rnd in range(a.rounds):
        order = bins if rnd % 2 == 0 else bins[::-1]
        for name, path, extra in order:
            allres.append(one_round(name, path, extra, env, a, a.port + rnd, rnd))
    with open(a.out + ".json", "w") as f:
        json.dump(allres, f, indent=1)
    print("SUMMARY", flush=True)
    md5 = {}
    for name, _, _ in bins:
        rs = [r for r in allres if r["bin"] == name]
        md5[name] = {tuple(r["md5"]) for r in rs}
        row = {"bin": name, "rounds": len(rs)}
        for kind in ("switch", "stay"):
            v = [x["ttft"] for r in rs for x in r["turns"] if x["kind"] == kind]
            row.update({f"{kind}_n": len(v), f"{kind}_p50": pct(v, 0.5), f"{kind}_p90": pct(v, 0.9),
                        f"{kind}_max": max(v) if v else None,
                        f"{kind}_p50_med_of_rounds": statistics.median([r[f"{kind}_p50"] for r in rs])})
        sw = [x for r in rs for x in r["turns"] if x["kind"] == "switch"]
        row["switch_cached_p50"] = pct([x["cached"] for x in sw], 0.5)
        row["switch_restored_p50"] = pct([x["restored"] for x in sw], 0.5)
        row["switch_prompt_p50"] = pct([x["prompt"] for x in sw], 0.5)
        row["prime_s"] = [r["prime_s"] for r in rs]
        row["md5_stable"] = len(md5[name]) == 1
        print("ROW " + json.dumps(row), flush=True)
    sets = set().union(*md5.values())
    print(f"MD5 {'EQUAL' if len(sets) == 1 else 'DIFFER'} across {len(bins)} binaries x {a.rounds} rounds: "
          + json.dumps({k: [list(s) for s in v] for k, v in md5.items()}), flush=True)
    return 0 if len(sets) == 1 else 1


if __name__ == "__main__":
    sys.exit(main())
