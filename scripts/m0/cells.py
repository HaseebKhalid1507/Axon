#!/usr/bin/env python3
"""M0's multi-session cells (specs: docs/log/2026-12-01-m0-baseline-board.md, pre-registered there before any run).

    cells.py describe synaps|switch [--pool N] [--smoke] [--out FILE.json]   the schedule, no engine
    cells.py probe --model GGUF --kv f16|q8 --axon BIN [--clip N] [--arm ...]  start Axon once, print "POOL <tokens>"
    cells.py run synaps|switch --model GGUF --kv f16|q8 --engines A,B,.. [--arm NAME=KIND[:ARGS[:ENV]]]...
                 --round R --out DIR [--pool N] [--cap-s S --drain-s S] [--smoke] [engine options as agent_replay board]

Both cells are built here, not from a recorded trace, and replayed by agent_replay.py's own runner (_run_cell): the
same client, filler text (one-token words of the model's own vocabulary), prefix accounting, md5s and taint sampler
as every agent board since 10-27. One fresh engine process per arm per round, the arm order rotating by round
(round r starts at arm r mod n), so no engine always runs first.

synaps-4x8 (U1 / U2 in specs/multiuser-bigmodels-plan.md; the cell its section 5.3 names). Four Synaps main sessions
on one server, each primed (unmeasured) to SHARED + PRIME_OWN = 16,006 tokens and growing TURN_NEW = 1,110 per
request to ~30.4k; every prompt starts with the same SHARED = 6,006-token prefix (Synaps' system prompt and tool
catalog; the fan-out cell's S, the measured p50). Main session i starts at 15*i s and runs 13 requests:
    turn, turn, spawn -> burst (8 subagents) -> join, turn, IDLE G1, resume, turn, turn, spawn -> burst -> join,
    turn, IDLE G2, resume, turn
  turn / spawn: after the previous reply + 5 s (tool time); reply MAIN_OUT = 350 tokens (agent-workload p50 351)
  burst: 8 new subagents, sent within 100 ms right after the spawn turn's reply ends; each SHARED + 1,110 own tokens,
         reply 600, then 2 follow-up turns (+400 tokens, reply 300, 4 s tool time)
  join:  2 s after the last reply of the burst's 8 subagents (the main session reads their results)
  G1, G2 (idle, from the previous reply's end): main0 30 s / 5 min, main1 2 min / 30 s, main2 5 min / 2 min,
         main3 30 s / 2 min: 3 x 30 s, 3 x 2 min, 2 x 5 min
  other traffic: Axon has no TTL, so a gap tests eviction, not time. The 30-s and 2-min gaps get the cell's own
         traffic (the other sessions and their bursts); each 5-min gap also gets an evictor: ONE chain of unique
         8,192-token prompts (no shared prefix, reply 16 tokens, 3 s apart) starting 10 s into the gap, of
         ceil(1.25 * POOL / 8192) requests, POOL = the GPU KV budget the cell is sized for (--pool: Axon's pool,
         from `probe`), so >= 1.25 pools of new KV land while that session idles and an LRU cache of POOL tokens
         has evicted it whatever else happened.
  classes (r['cls']): turn (main turns, spawn included), join, resume-30s / resume-2m / resume-5m, new (a
         subagent's first request), subturn (its follow-ups), other (the evictors)
switch (U2's "a session switch re-prefills", M1's bar). Four sessions primed to SHARED + 17,000 = 23,006 tokens, then
  12 requests round-robin main0..main3 (3 rotations), ONE request in flight on the whole server (cell['serial']),
  each 2 s after the previous reply, +1,110 tokens, reply 128 tokens: every request is a switch to another session.
  class 'switch'. Its TTFT is the price of a switch alone (no queueing behind another reply).
--smoke: the same shapes with every token count / 10 and every time / 10 (mechanics only, never read).
"""
import argparse, json, math, os, sys, time

S = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(S))   # scripts/
import agent_replay as AR  # noqa: E402

# synaps-4x8 (pre-registered, docs/log/2026-12-01-m0-baseline-board.md)
SHARED, PRIME_OWN, TURN_NEW, MAIN_OUT, TOOL_S = 6006, 10000, 1110, 350, 5.0
SUB_NEW, SUB_OUT, SUB_TURNS, SUB_TURN_NEW, SUB_TURN_OUT, SUB_TOOL_S = 1110, 600, 2, 400, 300, 4.0
SUBS, SPREAD_S, JOIN_AFTER_S, STAGGER_S = 8, 0.1, 2.0, 15.0
GAPS = {0: (30, 300), 1: (120, 30), 2: (300, 120), 3: (30, 120)}
GAP_CLS = {30: 'resume-30s', 120: 'resume-2m', 300: 'resume-5m'}
EV_TOKENS, EV_OUT, EV_AFTER_S, EV_START_S, EV_FACTOR = 8192, 16, 3.0, 10.0, 1.25
# switch
SW_PRIME_OWN, SW_ROT, SW_OUT, SW_AFTER_S = 17000, 3, 128, 2.0


def _scale(smoke):
    """(token scale, time scale). AXON_M0_TIME_SCALE (the selftest's fake engines only) shrinks a smoke's times
    further; a real cell refuses it."""
    ts = float(os.environ.get('AXON_M0_TIME_SCALE', '1'))
    if ts != 1 and not smoke:
        raise SystemExit('STOP: AXON_M0_TIME_SCALE is set: a real cell takes the pre-registered schedule')
    return (lambda v: max(1, int(round(v / 10)))) if smoke else (lambda v: v), (0.1 * ts if smoke else 1.0)


def prompt_fn(texts, shared):
    """chain -> text stream: 'ev*' chains are unique from token 0; every other chain is the SHARED prefix + its own."""
    def prompt(chain, epoch, length):
        if str(chain).startswith('ev'):
            return texts.get(('ev', chain), length)
        pre = texts.get(('pool', shared), shared)
        if length <= shared:
            return pre[:length]
        return pre + texts.get(('own', chain), length - shared)
    return prompt


def build_synaps(nwords, seed, pool, smoke=False, cap_s=None, drain_s=None):
    T, tf = _scale(smoke)
    shared = T(SHARED)
    texts = AR.Texts(nwords, seed)
    reqs, primes = [], []
    k = [0]

    def add(**r):
        r.setdefault('at', 0.0)
        r.setdefault('epoch', 0)
        r.setdefault('deps', [])
        r.setdefault('after', 0.0)
        r.setdefault('new', False)
        r.setdefault('depth', 0)
        r['k'] = k[0]
        k[0] += 1
        reqs.append(r)
        return r['k']

    n_ev = max(1, math.ceil(EV_FACTOR * pool / T(EV_TOKENS)))
    for i in range(4):
        m = f'main{i}'
        L = shared + T(PRIME_OWN)
        primes.append((m, 0, L))
        g1, g2 = GAPS[i]

        def turn(cls='turn', after=TOOL_S * tf, deps=(), gap=None, at=0.0):
            nonlocal L
            L += T(TURN_NEW)
            return add(chain=m, length=L, max_tokens=T(MAIN_OUT), cls=cls, after=after, deps=list(deps),
                       gap=TOOL_S * tf if gap is None else gap, at=at)

        def burst(b, spawn):
            last = []
            for j in range(SUBS):
                c = f'sub{i}.{b}.{j}'
                Ls = shared + T(SUB_NEW)
                x = add(chain=c, length=Ls, max_tokens=T(SUB_OUT), cls='new', new=True, deps=[spawn],
                        after=j * SPREAD_S * tf / (SUBS - 1), gap=None, burst=f'{i}.{b}')
                for _ in range(SUB_TURNS):
                    Ls += T(SUB_TURN_NEW)
                    x = add(chain=c, length=Ls, max_tokens=T(SUB_TURN_OUT), cls='subturn', after=SUB_TOOL_S * tf,
                            gap=SUB_TOOL_S * tf, burst=f'{i}.{b}')
                last.append(x)
            return last

        def idle(g, before):
            """the resume after an idle gap g (s), and the 5-min gap's evictor chain"""
            if g == 300:
                for e in range(n_ev):
                    add(chain=f'ev{i}.{before}', length=T(EV_TOKENS), max_tokens=EV_OUT, cls='other',
                        deps=[before] if e == 0 else [], after=(EV_START_S if e == 0 else EV_AFTER_S) * tf, gap=None)
            return turn(GAP_CLS[g], after=g * tf, gap=g * tf)

        turn(at=STAGGER_S * i * tf, after=0.0)
        turn()
        sp = turn()
        last = burst(0, sp)
        turn('join', after=JOIN_AFTER_S * tf, deps=last)
        before = turn()
        idle(g1, before)
        turn()
        turn()
        sp = turn()
        last = burst(1, sp)
        turn('join', after=JOIN_AFTER_S * tf, deps=last)
        before = turn()
        idle(g2, before)
        turn()
    for r in reqs:
        r.setdefault('burst', None)
    cell = dict(name='synaps-4x8' + ('-smoke' if smoke else ''), requests=reqs, primes=primes,
                prompt=prompt_fn(texts, shared), speed=1.0, sessions=None, pool=pool, evictors_per_gap=n_ev,
                window=(0, len(reqs), 0))
    if cap_s:
        cell.update(cap_s=cap_s, drain_s=drain_s or 300)
    return cell


def build_switch(nwords, seed, smoke=False):
    T, tf = _scale(smoke)
    shared = T(SHARED)
    texts = AR.Texts(nwords, seed)
    L = {f'main{i}': shared + T(SW_PRIME_OWN) for i in range(4)}
    primes = [(m, 0, v) for m, v in L.items()]
    reqs = []
    for rot in range(SW_ROT):
        for i in range(4):
            m = f'main{i}'
            L[m] += T(TURN_NEW)
            reqs.append(dict(k=len(reqs), chain=m, epoch=0, length=L[m], max_tokens=T(SW_OUT), cls='switch',
                             at=0.0, deps=[], after=SW_AFTER_S * tf, new=False, gap=None, depth=0, burst=None))
    return dict(name='switch' + ('-smoke' if smoke else ''), requests=reqs, primes=primes,
                prompt=prompt_fn(texts, shared), speed=1.0, sessions=None, serial=True, window=(0, len(reqs), 0))


def describe(cell):
    cls = {}
    for r in cell['requests']:
        c = cls.setdefault(r['cls'], dict(n=0, prompt_tokens=0, max_tokens=0))
        c['n'] += 1
        c['prompt_tokens'] += r['length']
        c['max_tokens'] += r['max_tokens']
    return dict(name=cell['name'], requests=len(cell['requests']), sessions=len({r['chain'] for r in cell['requests']}),
                primes=[(c, L) for c, _, L in cell['primes']], prime_tokens=sum(L for _, _, L in cell['primes']),
                max_prompt=max(r['length'] for r in cell['requests']), classes=cls,
                pool=cell.get('pool'), evictors_per_gap=cell.get('evictors_per_gap'), serial=bool(cell.get('serial')),
                cap_s=cell.get('cap_s'), drain_s=cell.get('drain_s'))


def schedule_json(cell):
    """The schedule without text (the reviewable 'trace': scripts/examples/m0-*.json)."""
    keep = ('k', 'chain', 'cls', 'length', 'max_tokens', 'at', 'deps', 'after', 'new', 'burst')
    return dict(describe=describe(cell), requests=[{x: r.get(x) for x in keep} for r in cell['requests']])


def engine_ns(a):
    """The attributes agent_replay's start_engine / run_cell read."""
    a.arm_map = AR.parse_arms(a.arm, getattr(a, 'arm_env', None))
    a.words = AR.word_list(a.model)
    a.nwords = len(a.words)
    for x, v in (('llama_parallel', 0), ('llama_args', ''), ('llama_env', None), ('cpu', False), ('ollama', 'ollama'),
                 ('ollama_models', None), ('ollama_model', None), ('speed', 1.0)):
        if not hasattr(a, x):
            setattr(a, x, v)
    return a


def cmd_probe(a):
    AR.install_guards()
    engine_ns(a)
    os.makedirs(a.out, exist_ok=True)
    proc, eng, tokens, cfg = AR.start_engine(a.engines.split(',')[0], a, a.kv, a.port, a.out, 0)
    AR.stop_engine(proc)
    print(f'POOL {tokens}  ({cfg})', flush=True)


def cmd_run(a):
    AR.install_guards()
    engine_ns(a)
    os.makedirs(a.out, exist_ok=True)
    if a.cell == 'synaps':
        if not a.pool:
            raise SystemExit('synaps: --pool (the KV budget the evictors are sized for: `probe`)')
        cell = build_synaps(a.nwords, a.seed, a.pool, a.smoke, a.cap_s, a.drain_s)
    else:
        cell = build_switch(a.nwords, a.seed, a.smoke)
    engines = a.engines.split(',')
    k = a.round % len(engines)
    order = engines[k:] + engines[:k]
    bpt = AR.kv_bytes_per_token(a.model)
    meta = dict(cell=describe(cell), model=os.path.basename(a.model), model_sha256=AR.file_sha256(a.model), kv=a.kv,
                engines=engines, order=order, round=a.round, arms={e: AR.arm_of(a, e) for e in engines},
                started=time.strftime('%Y-%m-%d %H:%M:%S'), gpu=AR.gpu_name(), harness=AR.harness_provenance(
                    os.path.join(os.path.dirname(S), 'agent_replay.py')), failures=[], runs=[])
    mp = os.path.join(a.out, f'meta-{cell["name"]}-r{a.round}.json')
    json.dump(meta, open(mp, 'w'), indent=1, default=str)
    print(f'cell {json.dumps(meta["cell"])}', flush=True)
    port = a.port
    for e in order:
        port += 1
        proc = None
        f = os.path.join(a.out, f'{"start" if a.start_only else "run"}-{e}-{cell["name"]}-r{a.round}.json')
        if os.path.exists(f):
            raise SystemExit(f'STOP: {f} exists (never overwritten)')
        try:
            # llama on a dense model takes release 0.1's board rule (agent_replay cmd_board): its own buffers may not
            # fit next to Axon's KV budget, so a failed start shrinks the budget x0.85 (to 256 tokens) and retries, at
            # most 3 starts, said here and recorded (kv_tokens, budget_shrinks). 12-01's start check: B2's llama at
            # Axon's 178,496-token pool (-c 163840 -np 5) ran out of CUDA memory; B1's board shrank the same start to
            # -c 131072 -np 4. A MoE's llama keeps its --n-cpu-moe ladder as its only fit rule.
            budget, shrinks = a.kv_tokens or a.pool or 0, 0
            can_shrink = AR.arm_of(a, e)['kind'] == 'llama' and not getattr(a, 'llama_ncmoe', None)
            while True:
                try:
                    t0 = time.time()
                    proc, eng, tokens, cfg = AR.start_engine(e, a, a.kv, port, a.out, budget)
                    break
                except RuntimeError as ex:
                    if not can_shrink or shrinks == 2:
                        raise
                    budget, shrinks = int(budget * 0.85) // 256 * 256, shrinks + 1
                    port += 1
                    print(f'{e}: start failed ({ex}); retrying with {budget} KV tokens (release 0.1\'s board rule, '
                          f'shrink {shrinks})', flush=True)
            if shrinks:
                cfg += f'; KV budget shrunk {shrinks} x (x0.85) from {a.kv_tokens or a.pool} to {budget} tokens'
            st = round(time.time() - t0, 2)
            if a.start_only:   # the start check: the cell's own start, one short request, no measurement
                rec = AR.start_check(e, a, eng, tokens, cfg, st, a.out, port, a.kv)
                json.dump(rec, open(f, 'w'), indent=1)
                if not rec['ok']:
                    meta['failures'].append(f'{e}: start check request: {rec["error"]}')
                continue
            g0 = AR.gpu_state()
            t = time.time()
            s = AR.run_cell(eng, a.words, cell, a, (tokens or 0) * bpt * AR.KV_BYTES[a.kv] / 1e9 or None)
            s.update(engine=e, engine_kind=AR.arm_of(a, e)['kind'], kv=a.kv, round=a.round, cell=cell['name'],
                     config=cfg, kv_tokens=tokens, engine_pid=proc.pid, engine_start_s=st, gpu_before=g0,
                     gpu_after=AR.gpu_state(), plan_requests=len(cell['requests']),
                     ncmoe=getattr(a, '_ncmoe', None) if AR.arm_of(a, e)['kind'] == 'llama' else None)
            json.dump(s, open(f, 'w'), indent=1)
            meta['runs'].append(os.path.basename(f))
            cl = s.get('classes', {})
            print(f'RUN {e} {cell["name"]} round {a.round}: ' + ' '.join(
                f'{c}={v["ttft_p50"]}{"(inf)" if v.get("ttft_p50_inf") else ""}/{v["n"]}' for c, v in cl.items()
                if not c.startswith('_')) + f' bursts={cl.get("_bursts", {}).get("burst_tok_s_p50")} '
                f'itl_burst_p99={cl.get("_bursts", {}).get("itl_main_in_burst_p99_ms")} unserved={s.get("unserved")} '
                f'errors={s["errors"]} tainted={s["tainted"]} foreign={s["foreign_sm_mean"]}/{s["foreign_sm_max"]} '
                f'({time.time() - t:.0f} s; engine started in {st:.1f} s)', flush=True)
        except Exception as ex:  # one arm failing must not lose the others
            print(f'RUN {e} {cell["name"]} round {a.round}: FAILED {ex}', flush=True)
            meta['failures'].append(f'{e}: {ex}')
            if a.start_only:
                json.dump(AR.start_failed(e, a, ex), open(f, 'w'), indent=1)
        finally:
            if proc:
                AR.stop_engine(proc)
            json.dump(meta, open(mp, 'w'), indent=1, default=str)
    meta['ended'] = time.strftime('%Y-%m-%d %H:%M:%S')
    json.dump(meta, open(mp, 'w'), indent=1, default=str)
    print('CELL END ' + ('ok' if not meta['failures'] else f'WITH FAILURES {meta["failures"]}'), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('describe')
    p.add_argument('cell', choices=['synaps', 'switch'])
    p.add_argument('--pool', type=int, default=191488)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--out')
    for name in ('probe', 'run'):
        p = sub.add_parser(name)
        if name == 'run':
            p.add_argument('cell', choices=['synaps', 'switch'])
            p.add_argument('--round', type=int, required=True)
            p.add_argument('--pool', type=int, help='synaps: the KV budget its evictors are sized for (probe)')
            p.add_argument('--cap-s', type=float)
            p.add_argument('--drain-s', type=float)
            p.add_argument('--smoke', action='store_true')
        p.add_argument('--model', required=True)
        p.add_argument('--kv', default='f16', choices=['f16', 'q8'])
        p.add_argument('--engines', default='axon')
        p.add_argument('--axon')
        p.add_argument('--axon-parallel', type=int, default=16, help='0: no --parallel (a MoE model)')
        p.add_argument('--llama-server')
        p.add_argument('--llama-parallel', type=int, default=0)
        p.add_argument('--llama-args', default='')
        p.add_argument('--llama-env', action='append')
        p.add_argument('--kv-tokens', type=int, help="llama-server's KV budget (default: --pool)")
        p.add_argument('--clip', type=int, default=32768)
        p.add_argument('--seed', type=int, default=1234)
        p.add_argument('--port', type=int, default=19100)
        p.add_argument('--cpu', action='store_true')
        p.add_argument('--out', required=True)
        AR.add_m0_engine_args(p)
    a = ap.parse_args()
    if a.cmd == 'describe':
        c = (build_synaps(4096, 1234, a.pool, a.smoke) if a.cell == 'synaps' else build_switch(4096, 1234, a.smoke))
        j = schedule_json(c)
        if a.out:
            json.dump(j, open(a.out, 'w'), indent=1)
        print(json.dumps(j['describe'], indent=1))
    elif a.cmd == 'probe':
        cmd_probe(a)
    else:
        cmd_run(a)


if __name__ == '__main__':
    main()
