#!/usr/bin/env python3
"""serve_c.py: M0's closed-loop concurrency cells (P1, P3; docs/log/2026-12-01-m0-baseline-board.md).

    serve_c.py --engines A,B,.. [--arm NAME=KIND[:ARGS[:ENV]]].. --model GGUF [--hf-model DIR] --round R --out DIR
               --cs 1,8,16,32 --workloads classic,mix --ctx 8192 [engine options as cells.py]

Per arm, in an order that rotates by round (round r starts at arm r mod n): one fresh engine process (agent_replay's
start_engine: the same start lines, warm-up and tokenization check as the agent cells), the H100 kit's untimed warm-up
(sd_client.py warm), then one sd_client.py cell per workload and C (classic before mix, C ascending): salted prompts,
closed loop, N = 2C (classic) or max(16, 2C) (mix), aggregate tok/s / TTFT / ITL / TPOT / goodput per cell. A
foreign-GPU sampler runs over the arm's cells (the agent cells' rule: tainted if mean > 5 % or max > 25 %). Writes
OUT/run-<arm>-serve-r<R>.json (the arm's cells, its start config, KV pool, taint) and appends the kit's
cells.jsonl / requests.jsonl under OUT/sd/<arm>-r<R>/. Ends with 'SERVE END ok' (or WITH FAILURES: an arm that failed
to start or errored is recorded, never retried here)."""
import argparse, json, os, statistics, subprocess, sys, threading, time

S = os.path.dirname(os.path.abspath(__file__))
SC = os.path.dirname(os.path.dirname(S))
sys.path.insert(0, SC)
sys.path.insert(0, os.path.dirname(S))
import agent_replay as AR  # noqa: E402
import cells as CL  # noqa: E402

SD = os.path.join(S, 'sd_client.py')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--engines', required=True)
    ap.add_argument('--model', required=True)
    ap.add_argument('--round', type=int, required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--cs', default='1,8,16,32')
    ap.add_argument('--workloads', default='classic,mix')
    ap.add_argument('--ctx', type=int, default=8192)
    ap.add_argument('--kv', default='f16', choices=['f16', 'q8'])
    ap.add_argument('--axon')
    ap.add_argument('--axon-parallel', type=int, default=32)
    ap.add_argument('--llama-server')
    ap.add_argument('--llama-parallel', type=int, default=0)
    ap.add_argument('--llama-args', default='')
    ap.add_argument('--llama-env', action='append')
    ap.add_argument('--kv-tokens', type=int, default=0, help="llama-server's -c (with --llama-parallel)")
    ap.add_argument('--seed', type=int, default=1234)
    ap.add_argument('--port', type=int, default=19800)
    ap.add_argument('--timeout', type=float, default=900)
    AR.add_m0_engine_args(ap)
    a = ap.parse_args()
    a.clip, a.cpu = a.ctx, False
    AR.install_guards()
    CL.engine_ns(a)
    os.makedirs(a.out, exist_ok=True)
    engines = a.engines.split(',')
    # A MoE GGUF's llama arm on the GPU takes the pre-registered --n-cpu-moe ladder (docs/log/2026-12-01-m0-baseline-
    # board.md, Arms). 12-01: P3 r0 / r1 ran without it, and llama-server put all 48 layers' experts on the 4090 and
    # could not allocate its KV (both rounds void, harness bug). A MoE without --llama-ncmoe now stops here.
    moe = (AR.gguf_meta(a.model, (b'expert_count',)).get('expert_count') or 0) if os.path.exists(a.model) else 0
    if moe and not a.llama_ncmoe and any(AR.arm_of(a, e)['kind'] == 'llama' for e in engines):
        sys.exit(f'STOP: {os.path.basename(a.model)} is a MoE ({moe} experts): a llama arm needs --llama-ncmoe '
                 '(the pre-registered ladder)')
    k = a.round % len(engines)
    order = engines[k:] + engines[:k]
    fails = []
    print(f'serve cells: round {a.round}, order {order}, C {a.cs}, workloads {a.workloads}, ctx {a.ctx}', flush=True)
    port = a.port + 10 * a.round
    for e in order:
        port += 1
        f = os.path.join(a.out, f'run-{e}-serve-r{a.round}.json')
        if os.path.exists(f):
            sys.exit(f'STOP: {f} exists (never overwritten)')
        proc = None
        sd_out = os.path.join(a.out, 'sd', f'{e}-r{a.round}')
        rec = dict(engine=e, engine_kind=AR.arm_of(a, e)['kind'], round=a.round, model=os.path.basename(a.model),
                   hf_model=a.hf_model if AR.arm_of(a, e)['kind'] in ('vllm', 'sglang') else None, cells=[], errors=0)
        try:
            t0 = time.time()
            proc, eng, tokens, cfg = AR.start_engine(e, a, a.kv, port, a.out, a.kv_tokens)
            rec.update(config=cfg, kv_tokens=tokens, engine_start_s=round(time.time() - t0, 2), gpu_before=AR.gpu_state())
            if rec['engine_kind'] == 'llama' and a.llama_ncmoe:
                rec.update(ncmoe=getattr(a, '_ncmoe', None), ncmoe_ladder=a.llama_ncmoe)   # the rung that came up
            url = f'http://127.0.0.1:{port}'
            w = subprocess.run([sys.executable, SD, 'warm', url, '--c', '4', '--n', '8', '--ctx', str(a.ctx)],
                               capture_output=True, text=True, timeout=1800)
            rec['warm'] = (w.stdout.strip().splitlines() or ['?'])[-1]
            stop, foreign = threading.Event(), []
            smp = threading.Thread(target=AR.foreign_sampler, args=(stop, foreign, AR.tree_pids), daemon=True)
            smp.start()
            for wl in a.workloads.split(','):
                for c in a.cs.split(','):
                    p = subprocess.run([sys.executable, SD, 'cell', url, '--workload', wl, '--c', c, '--round',
                                        str(a.round + 1), '--ctx', str(a.ctx), '--tag', e, '--out', sd_out,
                                        '--timeout', str(a.timeout)], capture_output=True, text=True,
                                       timeout=a.timeout * 4)
                    line = (p.stdout.strip().splitlines() or ['{}'])[-1]
                    try:
                        s = json.loads(line)
                    except ValueError:
                        s = dict(workload=wl, c=int(c), errors=-1, error_sample=[p.stderr[-300:]])
                    s['rc'] = p.returncode
                    rec['cells'].append(s)
                    rec['errors'] += max(0, s.get('errors') or 0) + (1 if p.returncode else 0)
                    print(f'CELL {e} r{a.round} {wl} C={c}: agg {s.get("agg_tok_s")} tok/s, TTFT p50 '
                          f'{s.get("ttft_ms_p50")} ms, ITL p99 {s.get("itl_ms_p99")} ms, tpot p50 {s.get("tpot_ms_p50")}, '
                          f'errors {s.get("errors")}, completion mean {s.get("completion_tokens_mean")}', flush=True)
            stop.set()
            rec.update(foreign_sm_mean=round(statistics.mean(foreign), 1) if foreign else None,
                       foreign_sm_max=max(foreign) if foreign else None, gpu_after=AR.gpu_state())
            rec['tainted'] = bool(foreign) and (statistics.mean(foreign) > 5 or max(foreign) > 25)
            if rec['errors']:
                fails.append(f'{e}: {rec["errors"]} errors')
        except Exception as ex:
            print(f'ARM {e} r{a.round}: FAILED {ex}', flush=True)
            rec['failed'] = str(ex)[:500]
            fails.append(f'{e}: {ex}')
        finally:
            if proc:
                AR.stop_engine(proc)
            json.dump(rec, open(f, 'w'), indent=1)
    print('SERVE END ' + ('ok' if not fails else f'WITH FAILURES {fails}'), flush=True)


if __name__ == '__main__':
    main()
