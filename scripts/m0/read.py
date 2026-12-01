#!/usr/bin/env python3
"""read.py: M0's reader (docs/log/2026-12-01-m0-baseline-board.md: the cells, rounds, taint rule and R1-R6).

    read.py check DIR                       one job's outputs: every run file under DIR, its faults, and every run
                                            the job should have left but didn't (MISSING; DIR = .../CELL/rR) (the job log)
    read.py state CELL [--res DIR] [--pod DIR] [--jobs FILE]   each round of CELL: counted | taint | lost: why
    read.py board [--res DIR] [--pod DIR] [--jobs FILE] [--json OUT] [--md OUT]   readings, verdicts, recommendation
    read.py startcheck DIR                  the start check's arms (bella.sh startcheck; DIR = .../startcheck/rR)
    read.py --selftest

A round counts when every arm's run in it is present and untainted, with no other fault. A round whose faulty runs
all have taint as their only fault is 'taint' (queue.py replaces it). Any other fault makes it 'lost' (never rerun,
reported). A round in VOID (a harness bug: the job did not run the pre-registered configuration) is 'void': never
read, not counted, not lost, and the next round number replaces it. Rules read the median over counted rounds; a ratio is the ratio of medians; a 2-round rule needs both
rounds on the same side of its threshold (else SPLIT). Fewer counted rounds than a rule needs: NOT READ.
Unserved / cut requests in the capped synaps cells are part of the measurement (TTFT = infinity), not faults."""
import glob, json, math, os, statistics, sys

RES = os.path.expanduser('~/.cache/axon-m0/results')
POD = os.path.expanduser('~/.cache/axon-m0/results/pod')
SHARED = 6006
ARMS3 = ['axon', 'axon-cram', 'llama']
DC = ['axon', 'vllm-awq', 'sglang-awq']
# cell -> wanted rounds, rounds a verdict needs, where its runs are: [(subdir, arms, file tags)]
CELLS = {
    'B4a': dict(wanted=1, need=1, gen=True),
    'B3a': dict(wanted=3, need=2, sub=[('switch-oss', ['axon', 'llama'], ['switch'])]),
    'B2': dict(wanted=3, need=2, sub=[('synaps-7b-q8', ARMS3, ['synaps-4x8'])]),
    'B3b': dict(wanted=2, need=1, sub=[('synaps-oss', ['axon', 'llama'], ['synaps-4x8'])]),
    'B1': dict(wanted=3, need=2, sub=[('board-7b-q8', ARMS3, ['q8-s1', 'q8-s4'])]),
    'B4b': dict(wanted=1, need=1, gen=True),
    'B1x': dict(wanted=3, need=2, sub=[('board-7b-f16', ARMS3, ['f16-s1']), ('board-q3-8b-q8', ARMS3, ['q8-s1'])]),
    'P1': dict(wanted=2, need=2, pod=True, sub=[('P1', DC, ['serve'])]),
    'P3': dict(wanted=2, need=2, pod=True, sub=[('P3', ['axon', 'llama'], ['serve'])]),
    'P2': dict(wanted=2, need=2, pod=True, sub=[('P2', DC, ['f16-s1', 'f16-s4'])]),
}
INF = float('inf')
# Rounds made void by a harness bug: the job did not run the pre-registered configuration, so the round is neither
# counted nor lost, does not count toward the 2 x wanted jobs, and the next round number replaces it. Every entry is a
# dated clarification in docs/log/2026-12-01-m0-baseline-board.md, committed before the replacement rounds ran. No
# rule reads any run of a void round (Axon's included).
_P3_BUG = ("harness bug: pod.sh's P3 ran llama-server without the pre-registered --n-cpu-moe ladder, so it put all 48 "
           "layers' experts on the 4090 and could not allocate its 6 GiB f16 KV (cudaMalloc 6144 MiB failed); fixed in "
           "the commit that added this entry")
VOID = {('P3', 0): f'12-01, job 1201-074402-6cae: {_P3_BUG}', ('P3', 1): f'12-01, job 1201-074935-2f54: {_P3_BUG}'}
# bella.sh smoke R: every arm of every cell must leave its run file. An engine that refuses to start writes none, so a
# check of the files that exist passes it (12-01: smoke 9d8c lost Axon's two MoE arms that way and its check said
# clean). The same layout as CELLS' sub: (subdir, arms, file tags).
SMOKE = [('board-05b-q8', ARMS3, ['q8-s1']), ('synaps-05b-q8', ARMS3, ['synaps-4x8-smoke']),
         ('switch-moe', ['axon', 'llama'], ['switch-smoke']), ('synaps-moe', ['axon', 'llama'], ['synaps-4x8-smoke'])]


def expected_runs(cell, r, d):
    """The run files a bella job of CELL round r must leave under its output dir d: {relpath: path}. The pod cells'
    and the gen cells' (B4a / B4b: res.tsv, gen30b.sh's own check) are read elsewhere: {}."""
    spec = SMOKE if cell == 'smoke' else [] if CELLS.get(cell, {}).get('pod') else CELLS.get(cell, {}).get('sub', [])
    return {os.path.join(sub, f'run-{arm}-{tag}-r{r}.json'): os.path.join(d, sub, f'run-{arm}-{tag}-r{r}.json')
            for sub, arms, tags in spec for arm in arms for tag in tags}


def gen_faults(p):
    """gen30b.sh's res.tsv: [] if every row has rc=0 and a value, else what isn't so ('missing' without the file)."""
    if not os.path.exists(p):
        return ['missing']
    rows = [ln.rstrip('\n').split('\t') for ln in open(p) if ln.strip()]
    bad = [f'{x[2]} {x[3]}: {x[5]} {x[4]}' for x in rows if len(x) < 6 or x[5] != 'rc=0' or x[4] == 'NA']
    return ([] if rows else ['no rows']) + bad[:3]


# bella.sh startcheck R (12-01): every engine arm the bella cells start, on its real model, through the cell's own
# lines with --start-only: CELL -> [(subdir, arms, the start file's tag)] (cells.py: start-ARM-CELLNAME-rR.json, the
# board: start-ARM-KV-rR.json), or the gen cells' configs (gen30b.sh start: res.tsv rows).
STARTCHECK = {
    'B3a': [('switch-oss', ['axon', 'llama'], 'switch')], 'B3b': [('synaps-oss', ['axon', 'llama'], 'synaps-4x8')],
    'B4a': ['axon-a8k', 'axon-a32k', 'llama-ncmoe'],
    'B2': [('synaps-7b-q8', ARMS3, 'synaps-4x8')], 'B1': [('board-7b-q8', ARMS3, 'q8')],
    'B1x': [('board-7b-f16', ARMS3, 'f16'), ('board-q3-8b-q8', ARMS3, 'q8')],
}


# Cells the pre-registration lets go unrun, and why (a dated reason; the board lists them, no rule reads them).
NOT_RUN = {'B4b': (
    "RAM (12-01's start check, job 1201-114659-6c63): the pre-registration runs B4b only if it can be placed. Axon "
    "--gpu-experts 0 on the 30B refuses: 'the CPU experts needs about 18.20 GiB of RAM (its repacked experts 16.70 "
    "GiB) and only 18.11 GiB is available' (bella's MemAvailable with the owner's session up, as it is at night too); "
    "an honest claim (>= 19.5 GB anon) is never placed next to it. llama-bench -ncmoe 48 came up (it runs from the "
    "mmap'd file). Not shrunk, not re-configured: not run")}


def startcheck_rows(d, r):
    """[(cell, arm, record or None, faults)] of the start check under d: a server arm's start record; a gen cell's
    res.tsv rows of each config (record: dict of its rows)."""
    out = []
    for cell, spec in STARTCHECK.items():
        if cell.startswith('B4'):
            p = os.path.join(d, cell, 'res.tsv')
            rows = [ln.rstrip('\n').split('\t') for ln in open(p) if ln.strip()] if os.path.exists(p) else []
            for cfg in spec:
                mine = [x for x in rows if len(x) > 6 and x[2].startswith(cfg)]
                f = ['missing'] if not mine else [f'{x[2]} {x[3]}: {x[5]} {x[4]}' for x in mine
                                                  if x[5] != 'rc=0' or x[4] == 'NA'][:2]
                out.append((cell, cfg, dict(rows=mine) if mine else None, f))
            continue
        for sub, arms, tag in spec:
            for arm in arms:
                rec = load(os.path.join(d, cell, sub, f'start-{arm}-{tag}-r{r}.json'))
                f = ['missing'] if rec is None else [] if rec.get('ok') else [f'failed: {str(rec.get("error"))[:160]}']
                out.append((cell, f'{sub}/{arm}', rec, f))
    return out


def startcheck_faults(d, r):
    """{CELL/arm: faults} of the start check: a missing or failed start is a fault."""
    return {f'{c}/{a}': f for c, a, _, f in startcheck_rows(d, r)}


def startcheck_table(d, r):
    """One line per arm: ok / FAILED, start time, llama's rung, Axon's placement (the start record)."""
    lines = []
    for cell, arm, rec, f in startcheck_rows(d, r):
        st = 'ok' if not f else 'FAILED: ' + '; '.join(f)
        if rec and 'rows' in rec:
            det = '; '.join(f'{x[2]} {x[3]} {x[4]} tok/s{" (" + x[7] + ")" if x[7] != "-" else ""}' for x in rec['rows'])
            lines.append(f'STARTCHECK {cell} {arm}: {st}: {det}')
        elif rec:
            pl = next((x for x in rec.get('placement') or [] if x.lower().startswith('moe:') or 'resident' in x),
                      (rec.get('placement') or ['-'])[-1])
            rung = f'--n-cpu-moe {rec["ncmoe"]}; ' if rec.get('ncmoe') is not None else ''
            lines.append(f'STARTCHECK {cell} {arm}: {st} ({rec.get("start_s")} s): {rung}{pl}; KV {rec.get("kv_tokens")} '
                         f'tokens; decode '
                         f'{rec.get("decode_tok_s")} tok/s; GPU memory used/total {rec.get("gpu_mem_used_total_mib")}')
        else:
            lines.append(f'STARTCHECK {cell} {arm}: {st}')
    return lines


def smoke_faults(d, r):
    """The smoke's outputs under d (results-smoke/smoke/rR): {run or gen/res.tsv: faults}. A missing run is a fault."""
    out = {k: faults(load(p)) for k, p in expected_runs('smoke', r, d).items()}
    out['gen/res.tsv'] = gen_faults(os.path.join(d, 'gen', 'res.tsv'))
    return out


def med(v):
    v = [x for x in v if x is not None]
    return statistics.median(v) if v else None


def load(p):
    try:
        return json.load(open(p))
    except (OSError, ValueError):
        return None


def run_path(cell, r, sub, arm, tag, res=RES, pod=POD):
    if CELLS[cell].get('pod'):
        return os.path.join(pod, sub, f'run-{arm}-{tag}-r{r}.json')
    return os.path.join(res, cell, f'r{r}', sub, f'run-{arm}-{tag}-r{r}.json')


def faults(run):
    """A run's faults: [] = clean. 'taint' alone = replaceable."""
    if run is None:
        return ['missing']
    f = []
    if run.get('failed'):
        f.append('failed: ' + str(run['failed'])[:80])
    if run.get('tainted'):
        f.append('taint')
    err = (run.get('errors') or 0) - (run.get('cut') or 0)
    if err > 0:
        f.append(f'{err} request errors ({str(run.get("first_error"))[:60]})')
    if run.get('prompt_mismatch'):
        f.append(f'{run["prompt_mismatch"]} prompt-count mismatches')
    return f


def jobs_index(jobs_file):
    """queue.py's jobs.jsonl: (cell, round) -> the job record (rc, tainted)."""
    out = {}
    for p in ([jobs_file] if jobs_file else []):
        if p and os.path.exists(p):
            for ln in open(p):
                x = json.loads(ln)
                if x.get('cell') is not None and x.get('round') is not None:
                    out[(x['cell'], x['round'])] = x
    return out


def round_state(cell, r, res=RES, pod=POD, job=None):
    """('counted' | 'taint' | 'lost: why' | 'void: why', {run name: faults})."""
    if (cell, r) in VOID:
        return 'void: ' + VOID[(cell, r)], {}
    c = CELLS[cell]
    if c.get('gen'):
        tsv = os.path.join(res, cell, f'r{r}', 'res.tsv')
        if not os.path.exists(tsv):
            return 'lost: no res.tsv', {}
        f = []
        if job and job.get('rc') not in (0, None):
            f.append(f'job rc {job["rc"]}')
        if job and job.get('tainted'):
            f.append('taint')
        if not f:
            return 'counted', {}
        return ('taint' if f == ['taint'] else 'lost: ' + '; '.join(f)), {cell: f}
    allf = {}
    for sub, arms, tags in c['sub']:
        for arm in arms:
            for tag in tags:
                p = run_path(cell, r, sub, arm, tag, res, pod)
                fs = faults(load(p))
                if fs:
                    allf[f'{sub}/{arm}/{tag}'] = fs
    if not allf:
        return 'counted', {}
    if all(fs == ['taint'] for fs in allf.values()):
        return 'taint', allf
    return 'lost: ' + '; '.join(f'{k}: {", ".join(v)}' for k, v in allf.items()), allf


def rounds_of(cell, res=RES, pod=POD):
    """Round numbers that have any output."""
    c = CELLS[cell]
    if c.get('pod'):
        rs = set()
        for sub, _, _ in c['sub']:
            for p in glob.glob(os.path.join(pod, sub, 'run-*-r*.json')):
                rs.add(int(p.rsplit('-r', 1)[1].split('.')[0]))
        return sorted(rs)
    return sorted(int(os.path.basename(d)[1:]) for d in glob.glob(os.path.join(res, cell, 'r[0-9]')))


def counted(cell, res=RES, pod=POD, jobs=None):
    jobs = jobs or {}
    return [r for r in rounds_of(cell, res, pod) if round_state(cell, r, res, pod, jobs.get((cell, r)))[0] == 'counted']


# --------------------------------------------------------------------------------------------- readings


def cls(run, name, key='ttft_p50'):
    c = (run or {}).get('classes', {}).get(name)
    if not c:
        return None
    if key == 'ttft_p50' and c.get('ttft_p50_inf'):
        return INF
    if key == 'ttft_p99' and c.get('ttft_p99_inf'):
        return INF
    return c.get(key)


def synaps_reading(run):
    b = (run or {}).get('classes', {}).get('_bursts', {})
    return dict(turn_p50=cls(run, 'u1turn'), turn_p99=cls(run, 'u1turn', 'ttft_p99'),
                resume_30s=cls(run, 'resume-30s'), resume_2m=cls(run, 'resume-2m'), resume_5m=cls(run, 'resume-5m'),
                resume_p50=cls(run, 'resume'), resume_p99=cls(run, 'resume', 'ttft_p99'),
                new_p50=cls(run, 'new'), new_p99=cls(run, 'new', 'ttft_p99'), join_p50=cls(run, 'join'),
                burst_tok_s=b.get('burst_tok_s_p50'), itl_burst_p99_ms=b.get('itl_main_in_burst_p99_ms'),
                itl_p99_ms=run.get('itl_p99_ms') if run else None, output_tok_s=run.get('output_tok_s') if run else None,
                reprefill_share=run.get('reprefill_share') if run else None,
                warm_sessions=run.get('warm_sessions') if run else None, unserved=run.get('unserved') if run else None,
                kv_tokens=run.get('kv_tokens') if run else None)


def evicted_share(run):
    """The axon arm's resume-5m requests: median computed / (prompt - shared prefix)."""
    xs = [x for x in (run or {}).get('per_request', []) if x.get('cls') == 'resume-5m' and x.get('computed') is not None]
    v = [x['computed'] / max(1, x['prompt'] - SHARED) for x in xs]
    return med(v)


def md5s(run):
    return {x['k']: x.get('md5') for x in (run or {}).get('per_request', [])}


def per_round(cell, rs, sub, arm, tag, fn, res, pod):
    return {r: fn(load(run_path(cell, r, sub, arm, tag, res, pod))) for r in rs}


def agg(rec, wl, c):
    for s in (rec or {}).get('cells', []):
        if s.get('workload') == wl and int(s.get('c', -1)) == c:
            return s.get('agg_tok_s')
    return None


def gen_rows(res, cell):
    """B4: {(engine-config, metric): [values over every counted job's rounds]}."""
    out = {}
    for tsv in sorted(glob.glob(os.path.join(res, cell, 'r*', 'res.tsv'))):
        for ln in open(tsv):
            f = ln.rstrip('\n').split('\t')
            if len(f) >= 5 and f[4] != 'NA':
                out.setdefault((f[2], f[3]), []).append(float(f[4]))
    return out


def side(v, thr, below):
    return None if v is None else (v < thr if below else v >= thr)


def fmt(v, nd=3):
    if v is None:
        return 'n/a'
    if v == INF:
        return '∞ (unserved)'
    return f'{v:.{nd}f}' if isinstance(v, float) else str(v)


def board(res=RES, pod=POD, jobs=None):
    """Every cell's reading and the verdict of each rule: a dict (read by --md)."""
    jobs = jobs or {}
    B = dict(cells={}, rules={})
    for cell in CELLS:
        rs_all = rounds_of(cell, res, pod)
        st = {r: round_state(cell, r, res, pod, jobs.get((cell, r)))[0] for r in rs_all}
        B['cells'][cell] = dict(rounds=st, counted=[r for r, s in st.items() if s == 'counted'],
                                void={r: s[6:] for r, s in st.items() if s.startswith('void: ')})
    R = B['rules']
    # ---- R1: B3a, Axon's switch p50 < 2.0 s -> M1 drops behind M2
    cr = B['cells']['B3a']['counted']
    ax = per_round('B3a', cr, 'switch-oss', 'axon', 'switch', lambda x: cls(x, 'switch'), res, pod)
    ll = per_round('B3a', cr, 'switch-oss', 'llama', 'switch', lambda x: cls(x, 'switch'), res, pod)
    v = med(list(ax.values()))
    sides = {r: (x < 2.0) for r, x in ax.items() if x is not None}
    R['R1'] = dict(cell='B3a', rounds=cr, axon_switch_p50_s=v, llama_switch_p50_s=med(list(ll.values())),
                   per_round=ax, verdict=('NOT READ (%d counted rounds, need 2)' % len(cr)) if len(cr) < 2 or v is None else
                   f'SPLIT (rounds {ax}): no change' if len(cr) == 2 and len(set(sides.values())) > 1 else
                   ('FIRES: M1 drops behind M2' if v < 2.0 else 'holds: M1 stays first (switch p50 >= 2.0 s)'))
    # ---- R2: B2, axon-cram meets every U1 target B2 measures
    cr = B['cells']['B2']['counted']
    rd = {arm: per_round('B2', cr, 'synaps-7b-q8', arm, 'synaps-4x8', synaps_reading, res, pod) for arm in ARMS3}
    medr = {arm: {k: med([rd[arm][r][k] for r in cr]) for k in (rd[arm][cr[0]] if cr else {})} for arm in ARMS3}
    targets = [('turn_p50', '<=', 0.15), ('turn_p99', '<=', 1.0), ('resume_30s', '<=', 0.5), ('resume_2m', '<=', 0.5),
               ('resume_5m', '<=', 0.5), ('new_p50', '<=', 1.5), ('burst_tok_s', '>=', 390.0),
               ('itl_burst_p99_ms', '<=', 150.0), ('reprefill_share', '<=', 0.02)]

    def meets(m):
        out = {}
        for k, op, t in targets:
            x = m.get(k)
            out[k] = None if x is None else (x <= t if op == '<=' else x >= t)
        return out
    md5ok = all(md5s(load(run_path('B2', r, 'synaps-7b-q8', 'axon', 'synaps-4x8', res, pod))) ==
                md5s(load(run_path('B2', r, 'synaps-7b-q8', 'axon-cram', 'synaps-4x8', res, pod))) for r in cr) if cr else None
    ev = med([evicted_share(load(run_path('B2', r, 'synaps-7b-q8', 'axon', 'synaps-4x8', res, pod))) for r in cr])
    mc = meets(medr.get('axon-cram', {})) if cr else {}
    missed = [k for k, ok in mc.items() if ok is False] + ([] if md5ok else ['md5 (axon-cram != axon)'])
    unknown = [k for k, ok in mc.items() if ok is None]
    per_fire = {}
    if len(cr) == 2:   # with exactly 2 rounds, each round's own outcome must agree
        for r in cr:
            m1 = meets(rd['axon-cram'][r])
            per_fire[r] = all(m1.values()) and md5s(load(run_path('B2', r, 'synaps-7b-q8', 'axon', 'synaps-4x8', res, pod))) == \
                md5s(load(run_path('B2', r, 'synaps-7b-q8', 'axon-cram', 'synaps-4x8', res, pod)))
    if len(cr) < 2:
        verdict = 'NOT READ (%d counted rounds, need 2)' % len(cr)
    elif len(set(per_fire.values())) > 1:
        verdict = f'SPLIT (per round fires: {per_fire}): no change'
    elif ev is None or ev < 0.5:
        verdict = f'NOT READ (no eviction: the axon arm\'s 5-min resumes recomputed {fmt(ev)} of their own tokens, need >= 0.5)'
    elif unknown:
        verdict = f'NOT READ (no value for {", ".join(unknown)})'
    elif not missed:
        verdict = 'FIRES: M2 is only the flip, and M4 moves up'
    else:
        verdict = 'does not fire: axon-cram misses ' + ', '.join(missed) + ' (M2\'s work)'
    R['R2'] = dict(cell='B2', rounds=cr, medians=medr, cram_meets=mc, default_meets=meets(medr.get('axon', {})) if cr else {},
                   md5_equal=md5ok, evicted_share=ev, verdict=verdict)
    # ---- R3: P1, axon / vllm-awq classic C=32
    cr = B['cells']['P1']['counted']
    rat = {}
    for r in cr:
        a = agg(load(run_path('P1', r, 'P1', 'axon', 'serve', res, pod)), 'classic', 32)
        b = agg(load(run_path('P1', r, 'P1', 'vllm-awq', 'serve', res, pod)), 'classic', 32)
        rat[r] = (a / b) if a and b else None
    tab = {}
    for e in DC:
        for wl in ('classic', 'mix'):
            for c in (1, 8, 16, 32):
                tab[f'{e} {wl} C={c}'] = med([agg(load(run_path('P1', r, 'P1', e, 'serve', res, pod)), wl, c) for r in cr])
    q = (tab['axon classic C=32'] / tab['vllm-awq classic C=32']) if tab.get('axon classic C=32') and tab.get('vllm-awq classic C=32') else None
    sides = {r: ('>=0.95' if x >= 0.95 else '<0.80' if x < 0.80 else 'mid') for r, x in rat.items() if x is not None}
    if len(cr) < 2 or q is None:
        verdict = 'NOT READ (%d counted rounds, need 2)' % len(cr)
    elif len(set(sides.values())) > 1:
        verdict = f'SPLIT (rounds {sides}): no change'
    elif q >= 0.95:
        verdict = 'FIRES (>= 0.95): Track U starts with M12 and M13'
    elif q < 0.80:
        verdict = 'FIRES (< 0.80): M14 first'
    else:
        verdict = 'between 0.80 and 0.95: the plan\'s order (M12, M13, M14)'
    mq = (tab['axon mix C=32'] / tab['vllm-awq mix C=32']) if tab.get('axon mix C=32') and tab.get('vllm-awq mix C=32') else None
    R['R3'] = dict(cell='P1', rounds=cr, ratio_classic_c32=q, per_round=rat, ratio_mix_c32=mq, table=tab, verdict=verdict)
    # ---- R4: P3, llama / axon at C=8
    cr = B['cells']['P3']['counted']
    t3 = {f'{e} C={c}': med([agg(load(run_path('P3', r, 'P3', e, 'serve', res, pod)), 'classic', c) for r in cr])
          for e in ('axon', 'llama') for c in (1, 4, 8)}
    rr = {}
    for r in cr:
        a = agg(load(run_path('P3', r, 'P3', 'axon', 'serve', res, pod)), 'classic', 8)
        b = agg(load(run_path('P3', r, 'P3', 'llama', 'serve', res, pod)), 'classic', 8)
        rr[r] = (b / a) if a and b else None
    q4 = (t3['llama C=8'] / t3['axon C=8']) if t3.get('llama C=8') and t3.get('axon C=8') else None
    sd = {r: x > 2.0 for r, x in rr.items() if x is not None}
    nc = {r: (load(run_path('P3', r, 'P3', 'llama', 'serve', res, pod)) or {}).get('ncmoe') for r in cr}
    R['R4'] = dict(cell='P3', rounds=cr, ratio_llama_over_axon_c8=q4, per_round=rr, table=t3, llama_ncmoe=nc,
                   axon_c8_over_c1=(t3['axon C=8'] / t3['axon C=1']) if t3.get('axon C=8') and t3.get('axon C=1') else None,
                   llama_c8_over_c1=(t3['llama C=8'] / t3['llama C=1']) if t3.get('llama C=8') and t3.get('llama C=1') else None,
                   verdict='NOT READ (%d counted rounds, need 2)' % len(cr) if len(cr) < 2 or q4 is None else
                   (f'SPLIT (rounds {rr}): no change' if len(set(sd.values())) > 1 else
                    'FIRES: M3a is also Track U\'s first item' if q4 > 2.0 else 'holds: llama -np 8 is not > 2x Axon'))
    # ---- R5: B4a, axon tg128 auto ctx 8k < 25 tok/s
    g = gen_rows(res, 'B4a') if B['cells']['B4a']['counted'] else {}
    v5 = med(g.get(('axon-a8k', 'tg128'), []))
    llama = {k: med(v) for k, v in g.items() if k[0].startswith('llama')}
    R['R5'] = dict(cell='B4a', rounds=B['cells']['B4a']['counted'], axon_tg128_auto8k=v5,
                   table={f'{k[0]} {k[1]}': med(v) for k, v in sorted(g.items())},
                   verdict='NOT READ (no clean B4a job)' if v5 is None else
                   ('FIRES: U5\'s bella target becomes gpt-oss-20b, and M7 moves ahead of M8' if v5 < 25 else
                    'holds: U5\'s bella target stays the 30B (>= 40 tok/s)'))
    if B['cells']['B4b']['counted']:
        R['R5']['cpu_table'] = {f'{k[0]} {k[1]}': med(v) for k, v in sorted(gen_rows(res, 'B4b').items())}
    # ---- R6: P2, axon turn p50 / best of vllm, sglang at speed 1
    cr = B['cells']['P2']['counted']
    per = {}
    for r in cr:
        x = {e: load(run_path('P2', r, 'P2', e, 'f16-s1', res, pod)) for e in DC}
        best = min([(x[e] or {}).get('ttft_turn_p50') or INF for e in ('vllm-awq', 'sglang-awq')])
        be = min(('vllm-awq', 'sglang-awq'), key=lambda e: (x[e] or {}).get('ttft_turn_p50') or INF)
        a = (x['axon'] or {}).get('ttft_turn_p50')
        gp = (x['axon'] or {}).get('goodput_tok_s'), (x[be] or {}).get('goodput_tok_s')
        per[r] = dict(q=(a / best) if a and best not in (None, INF) else None, best=be,
                      goodput_ratio=(gp[0] / gp[1]) if gp[0] and gp[1] else None)
    qs = [p['q'] for p in per.values() if p['q'] is not None]
    t6 = {}
    for e in DC:
        for sp in ('1', '4'):
            runs = [load(run_path('P2', r, 'P2', e, f'f16-s{sp}', res, pod)) or {} for r in cr]
            for k in ('ttft_turn_p50', 'ttft_new_p50', 'ttft_resume_p50', 'goodput_tok_s', 'itl_p99_ms', 'reprefill_share', 'kv_tokens'):
                t6[f'{e} s{sp} {k}'] = med([x.get(k) for x in runs])
    if len(cr) < 2 or len(qs) < 2:
        v6 = 'NOT READ (%d counted rounds, need 2)' % len(cr)
    elif all(x > 1.25 for x in qs):
        v6 = 'FIRES (> 1.25 both rounds): M12\'s premise fails on a 4090; Track U starts with M14 whatever R3 says'
    elif all(x <= 1.0 for x in qs) and all((p['goodput_ratio'] or 0) >= 0.9 for p in per.values()):
        v6 = 'holds (<= 1.0 both rounds, goodput >= 0.9x): M12\'s premise holds; R3 decides Track U\'s start'
    else:
        v6 = 'no change (between the thresholds or rounds differ)'
    R['R6'] = dict(cell='P2', rounds=cr, per_round=per, q_median=med(qs), table=t6, verdict=v6)
    # ---- B1 / B3b readings (no rule of their own)
    B['readings'] = {}
    cr = B['cells']['B1']['counted']
    B['readings']['B1'] = {f'{e} s{sp}': {k: med([(load(run_path('B1', r, 'board-7b-q8', e, f'q8-s{sp}', res, pod)) or {}).get(k) for r in cr])
                                          for k in ('ttft_turn_p50', 'ttft_new_p50', 'ttft_resume_p50', 'ttft_resume_30s-2m_p50',
                                                    'ttft_resume_2-10m_p50', 'itl_p99_ms', 'goodput_tok_s', 'reprefill_share', 'warm_per_gb')}
                           for e in ARMS3 for sp in ('1', '4')}
    cr = B['cells']['B3b']['counted']
    B['readings']['B3b'] = {e: {k: med([synaps_reading(load(run_path('B3b', r, 'synaps-oss', e, 'synaps-4x8', res, pod)))[k] for r in cr])
                                for k in ('turn_p50', 'turn_p99', 'resume_p50', 'new_p50', 'join_p50', 'burst_tok_s', 'output_tok_s', 'unserved')}
                            for e in ('axon', 'llama')}
    B['recommendation'] = recommend(R)
    return B


def recommend(R):
    s = 'M1'
    if R['R1']['verdict'].startswith('FIRES'):
        s = 'M2 (R1: the gpt-oss switch is already cheap), then M1'
    if R['R2']['verdict'].startswith('FIRES'):
        s += '; M2 shrinks to the default flip, M4a/M4b move up on the tier line (R2)'
    u = 'M12 (plan order)'
    if R['R6']['verdict'].startswith('FIRES'):
        u = 'M14 (R6)'
    elif R['R3']['verdict'].startswith('FIRES (>= 0.95)'):
        u = 'M12 and M13 (R3)'
    elif R['R3']['verdict'].startswith('FIRES (< 0.80)'):
        u = 'M14 (R3)'
    if R['R4']['verdict'].startswith('FIRES'):
        u = 'M3a, then ' + u + ' (R4)'
    b = 'M8 after M1 (plan order)'
    if R['R5']['verdict'].startswith('FIRES'):
        b = 'M7 ahead of M8; bella\'s big-model target is gpt-oss-20b (R5)'
    pend = [k for k, v in R.items() if v['verdict'].startswith(('NOT READ', 'SPLIT'))]
    return dict(track_s=s, track_u=u, track_b=b, not_read=pend)


def cmd_check(d):
    n = 0
    for p in sorted(glob.glob(os.path.join(d, '**', 'run-*.json'), recursive=True)):
        r = load(p)
        n += 1
        print(f'CHECK {os.path.relpath(p, d)}: ' + (', '.join(faults(r)) or 'clean'))
    for p in sorted(glob.glob(os.path.join(d, '**', 'res.tsv'), recursive=True)):
        print(f'CHECK {os.path.relpath(p, d)}: {sum(1 for _ in open(p))} rows')
    print(f'CHECK {n} run file(s)')
    cell, rr = os.path.basename(os.path.dirname(os.path.abspath(d))), os.path.basename(os.path.abspath(d))
    if rr[:1] == 'r' and rr[1:].isdigit():
        exp = expected_runs(cell, int(rr[1:]), d)
        miss = [k for k, p in exp.items() if not os.path.exists(p)]
        for k in miss:
            print(f'CHECK MISSING {k}: the job left no run file (an engine that never started?)')
        if exp:
            print(f'CHECK {len(exp) - len(miss)} of {len(exp)} expected run file(s) present ({cell} r{rr[1:]})')


def to_md(B):
    L = ['| rule | cell | counted rounds | reading | verdict |', '|---|---|---|---|---|']
    R = B['rules']
    L.append(f"| R1 | B3a | {R['R1']['rounds']} | Axon switch p50 {fmt(R['R1']['axon_switch_p50_s'], 2)} s; llama -np 4 "
             f"{fmt(R['R1']['llama_switch_p50_s'], 2)} s | {R['R1']['verdict']} |")
    m = R['R2']['medians'].get('axon-cram', {})
    L.append(f"| R2 | B2 | {R['R2']['rounds']} | axon-cram: turn p50 {fmt(m.get('turn_p50'))} s, p99 {fmt(m.get('turn_p99'))}; "
             f"resume 30s/2m/5m {fmt(m.get('resume_30s'))}/{fmt(m.get('resume_2m'))}/{fmt(m.get('resume_5m'))} s; new "
             f"{fmt(m.get('new_p50'))} s; burst {fmt(m.get('burst_tok_s'), 1)} tok/s; ITL {fmt(m.get('itl_burst_p99_ms'), 1)} ms; "
             f"re-prefill {fmt(m.get('reprefill_share'))}; md5 {R['R2']['md5_equal']}; evicted {fmt(R['R2']['evicted_share'])} "
             f"| {R['R2']['verdict']} |")
    L.append(f"| R3 | P1 | {R['R3']['rounds']} | Axon/vLLM-AWQ classic C=32 {fmt(R['R3']['ratio_classic_c32'])} "
             f"(mix {fmt(R['R3']['ratio_mix_c32'])}) | {R['R3']['verdict']} |")
    L.append(f"| R4 | P3 | {R['R4']['rounds']} | llama -np 8 / Axon at C=8 {fmt(R['R4']['ratio_llama_over_axon_c8'])} "
             f"(llama --n-cpu-moe per round {R['R4'].get('llama_ncmoe')}) | {R['R4']['verdict']} |")
    L.append(f"| R5 | B4a | {R['R5']['rounds']} | Axon tg128 auto/8k {fmt(R['R5']['axon_tg128_auto8k'], 1)} tok/s "
             f"| {R['R5']['verdict']} |")
    L.append(f"| R6 | P2 | {R['R6']['rounds']} | Axon / best TTFT-turn p50 at speed 1: {fmt(R['R6']['q_median'])} "
             f"| {R['R6']['verdict']} |")
    rc = B['recommendation']
    vo = [f'{c} r{r}: {why}' for c, x in B['cells'].items() for r, why in sorted(x.get('void', {}).items())]
    if vo:
        L += ['', 'Void rounds (harness bugs: not read, not counted; replaced by the next round numbers):', '']
        L += [f'- {v}' for v in vo]
    L += ['', 'Not run (the pre-registration lets them go unrun; no rule reads them):', '']
    L += [f'- **{c}: NOT RUN** ({why})' for c, why in NOT_RUN.items()]
    L += ['', f"Recommendation: Track S first: **{rc['track_s']}**. Track U first: **{rc['track_u']}**. Track B: **{rc['track_b']}**."
          + (f" Not read yet: {', '.join(rc['not_read'])}." if rc['not_read'] else '')]
    return '\n'.join(L)


def selftest():
    import tempfile, shutil
    t = tempfile.mkdtemp()
    try:
        res, pod = os.path.join(t, 'res'), os.path.join(t, 'pod')

        def put(cell, r, sub, arm, tag, obj):
            p = run_path(cell, r, sub, arm, tag, res, pod)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            json.dump(obj, open(p, 'w'))

        def syn(turn=0.1, p99=0.8, res_=0.3, new=1.0, burst=400, itl=120, rp=0.01, ev=0.9, md5='a', tainted=False):
            pr = [dict(k=1, cls='resume-5m', prompt=SHARED + 1000, computed=int(1000 * ev), md5=md5)]
            c = {n: dict(ttft_p50=v, ttft_p99=v, n=3) for n, v in (('u1turn', turn), ('resume-30s', res_),
                 ('resume-2m', res_), ('resume-5m', res_), ('resume', res_), ('new', new), ('join', turn), ('switch', 30.0))}
            c['u1turn']['ttft_p99'] = p99
            c['_bursts'] = dict(burst_tok_s_p50=burst, itl_main_in_burst_p99_ms=itl)
            return dict(classes=c, reprefill_share=rp, per_request=pr, errors=0, cut=0, tainted=tainted)
        # B2: three clean rounds, axon-cram meets everything, axon evicted -> R2 fires
        for r in (0, 1, 2):
            for arm in ARMS3:
                put('B2', r, 'synaps-7b-q8', arm, 'synaps-4x8', syn())
        B = board(res, pod)
        assert B['rules']['R2']['verdict'].startswith('FIRES'), B['rules']['R2']['verdict']
        # one target missed -> does not fire, named
        put('B2', 2, 'synaps-7b-q8', 'axon-cram', 'synaps-4x8', syn(res_=0.9))
        put('B2', 1, 'synaps-7b-q8', 'axon-cram', 'synaps-4x8', syn(res_=0.9))
        v = board(res, pod)['rules']['R2']['verdict']
        assert v.startswith('does not fire') and 'resume_5m' in v, v
        # exactly 2 counted rounds that disagree -> SPLIT (round 2 lost to an error)
        put('B2', 2, 'synaps-7b-q8', 'llama', 'synaps-4x8', dict(syn(), errors=2, first_error='x'))
        v = board(res, pod)['rules']['R2']['verdict']   # r0 meets everything, r1 misses resume: SPLIT
        assert v.startswith('SPLIT'), v
        put('B2', 2, 'synaps-7b-q8', 'llama', 'synaps-4x8', syn())
        # no eviction -> NOT READ
        for r in (0, 1, 2):
            put('B2', r, 'synaps-7b-q8', 'axon', 'synaps-4x8', syn(ev=0.1))
        assert 'no eviction' in board(res, pod)['rules']['R2']['verdict']
        # taint: rounds tainted -> state 'taint'; then not enough rounds -> NOT READ
        for r in (0, 1, 2):
            put('B2', r, 'synaps-7b-q8', 'llama', 'synaps-4x8', syn(tainted=True))
        assert round_state('B2', 0, res, pod)[0] == 'taint'
        assert board(res, pod)['rules']['R2']['verdict'].startswith('NOT READ (0')
        # an errored run is lost, not taint
        put('B2', 0, 'synaps-7b-q8', 'llama', 'synaps-4x8', dict(syn(), errors=3, first_error='HTTP 500'))
        assert round_state('B2', 0, res, pod)[0].startswith('lost')
        # R1: switch 30 s -> holds; 1.5 s -> fires
        for r in (0, 1):
            for arm in ('axon', 'llama'):
                put('B3a', r, 'switch-oss', arm, 'switch', dict(classes={'switch': dict(ttft_p50=30.0 if arm == 'axon' else 1.0)}, errors=0))
        assert board(res, pod)['rules']['R1']['verdict'].startswith('holds')
        put('B3a', 0, 'switch-oss', 'axon', 'switch', dict(classes={'switch': dict(ttft_p50=1.5)}, errors=0))
        assert board(res, pod)['rules']['R1']['verdict'].startswith('SPLIT')
        for r in (0, 1):
            put('B3a', r, 'switch-oss', 'axon', 'switch', dict(classes={'switch': dict(ttft_p50=1.5)}, errors=0))
        assert board(res, pod)['rules']['R1']['verdict'].startswith('FIRES')
        # R3: ratios on both sides of a threshold -> SPLIT; both >= 0.95 -> fires
        def serve(v32):
            return dict(cells=[dict(workload='classic', c=32, agg_tok_s=v32), dict(workload='mix', c=32, agg_tok_s=v32)], errors=0)
        put('P1', 0, 'P1', 'axon', 'serve', serve(2900)); put('P1', 0, 'P1', 'vllm-awq', 'serve', serve(3000))
        put('P1', 1, 'P1', 'axon', 'serve', serve(2000)); put('P1', 1, 'P1', 'vllm-awq', 'serve', serve(3000))
        for r in (0, 1):
            put('P1', r, 'P1', 'sglang-awq', 'serve', serve(2800))
        assert board(res, pod)['rules']['R3']['verdict'].startswith('SPLIT'), board(res, pod)['rules']['R3']
        put('P1', 1, 'P1', 'axon', 'serve', serve(2950))
        assert board(res, pod)['rules']['R3']['verdict'].startswith('FIRES (>= 0.95)')
        # R4
        def s3(v1, v8):
            return dict(cells=[dict(workload='classic', c=1, agg_tok_s=v1), dict(workload='classic', c=8, agg_tok_s=v8)], errors=0)
        # 12-01: P3 r0 / r1 are void (harness bug): their runs exist (Axon's clean, llama's failed) and are never read;
        # r2 / r3 carry the verdict
        for r in (0, 1):
            put('P3', r, 'P3', 'axon', 'serve', s3(240, 9999)); put('P3', r, 'P3', 'llama', 'serve', dict(failed='engine exited 1'))
        assert round_state('P3', 0, res, pod)[0].startswith('void: 12-01, job 1201-074402-6cae')
        assert board(res, pod)['rules']['R4']['verdict'].startswith('NOT READ (0'), board(res, pod)['rules']['R4']
        for r in (2, 3):
            put('P3', r, 'P3', 'axon', 'serve', s3(240, 240))
            put('P3', r, 'P3', 'llama', 'serve', dict(s3(230, 800), ncmoe=8 + r - 2))
        B = board(res, pod)
        assert B['rules']['R4']['verdict'].startswith('FIRES') and B['rules']['R4']['rounds'] == [2, 3], B['rules']['R4']
        assert B['rules']['R4']['llama_ncmoe'] == {2: 8, 3: 9} and sorted(B['cells']['P3']['void']) == [0, 1]
        assert 'Void rounds' in to_md(B) and 'P3 r1: 12-01, job 1201-074935-2f54' in to_md(B)
        assert '**B4b: NOT RUN** (RAM' in to_md(B)
        # R6: axon 1.5x slower both rounds -> fires; a tainted vllm run makes the round 'taint'
        for r in (0, 1):
            put('P2', r, 'P2', 'axon', 'f16-s1', dict(ttft_turn_p50=0.15, goodput_tok_s=100, errors=0))
            put('P2', r, 'P2', 'axon', 'f16-s4', dict(errors=0))
            for e in ('vllm-awq', 'sglang-awq'):
                put('P2', r, 'P2', e, 'f16-s1', dict(ttft_turn_p50=0.10 if e == 'vllm-awq' else 0.2, goodput_tok_s=100, errors=0))
                put('P2', r, 'P2', e, 'f16-s4', dict(errors=0))
        assert board(res, pod)['rules']['R6']['verdict'].startswith('FIRES')
        put('P2', 1, 'P2', 'vllm-awq', 'f16-s4', dict(errors=0, tainted=True))
        assert round_state('P2', 1, res, pod)[0] == 'taint'
        assert board(res, pod)['rules']['R6']['verdict'].startswith('NOT READ')
        # R5 from res.tsv, a tainted job doesn't count
        d = os.path.join(res, 'B4a', 'r0')
        os.makedirs(d)
        open(os.path.join(d, 'res.tsv'), 'w').write('B4\tr1\taxon-a8k\ttg128\t21.5\trc=0\tmd5=x\t-\n'
                                                    'B4\tr2\taxon-a8k\ttg128\t22.5\trc=0\tmd5=x\t-\n')
        assert board(res, pod, {('B4a', 0): dict(rc=0, tainted=True)})['rules']['R5']['verdict'].startswith('NOT READ')
        assert board(res, pod, {('B4a', 0): dict(rc=0)})['rules']['R5']['verdict'].startswith('FIRES')
        rc = board(res, pod, {('B4a', 0): dict(rc=0)})['recommendation']
        assert rc['track_u'].startswith('M3a') and 'M12 and M13 (R3)' in rc['track_u'] and 'M7' in rc['track_b'], rc
        assert 'R6' in rc['not_read'] and rc['track_s'].startswith('M2'), rc   # R6 lost its 2nd round to taint
        put('P2', 1, 'P2', 'vllm-awq', 'f16-s4', dict(errors=0))
        rc = board(res, pod, {('B4a', 0): dict(rc=0)})['recommendation']
        assert rc['track_u'] == 'M3a, then M14 (R6) (R4)', rc   # R6 overrides R3; R4 puts M3a in front
        assert to_md(board(res, pod)).count('| R') == 6
        # the smoke's expected runs: a refused engine leaves no file, and that is a fault, not a pass (12-01, 9d8c)
        sd = os.path.join(t, 'results-smoke', 'smoke', 'r1')
        exp = expected_runs('smoke', 1, sd)
        assert len(exp) == 10 and 'switch-moe/run-axon-switch-smoke-r1.json' in exp, sorted(exp)
        for k, p in exp.items():
            if k != 'synaps-moe/run-axon-synaps-4x8-smoke-r1.json':
                os.makedirs(os.path.dirname(p), exist_ok=True)
                json.dump(dict(errors=0, tainted='board' in k), open(p, 'w'))
        os.makedirs(os.path.join(sd, 'gen'))
        open(os.path.join(sd, 'gen', 'res.tsv'), 'w').write('B4\tr1\taxon-a8k\ttg128\t945.0\trc=0\tmd5=x\t-\n')
        f = smoke_faults(sd, 1)
        assert f['synaps-moe/run-axon-synaps-4x8-smoke-r1.json'] == ['missing'], f
        assert f['board-05b-q8/run-axon-q8-s1-r1.json'] == ['taint'] and f['gen/res.tsv'] == [], f
        assert sum(1 for v in f.values() if v == []) == 7, f
        import io, contextlib
        o = io.StringIO()
        with contextlib.redirect_stdout(o):
            cmd_check(sd)
        assert 'CHECK MISSING synaps-moe/run-axon-synaps-4x8-smoke-r1.json' in o.getvalue(), o.getvalue()
        assert 'CHECK 9 of 10 expected run file(s) present (smoke r1)' in o.getvalue(), o.getvalue()
        open(os.path.join(sd, 'gen', 'res.tsv'), 'a').write('B4\tr1\tllama-ncmoe0\tall\tNA\trc=1\tmd5=-\t-\n')
        assert smoke_faults(sd, 1)['gen/res.tsv'] == ['llama-ncmoe0 all: rc=1 NA'], smoke_faults(sd, 1)['gen/res.tsv']
        # a real bella cell's expected runs (B1x: two subdirs); the pod and gen cells have none here
        assert len(expected_runs('B1x', 2, '/x/B1x/r2')) == 6 and expected_runs('P3', 2, '/x') == {} \
            and expected_runs('B4a', 0, '/x') == {}
    finally:
        shutil.rmtree(t)
    print('SELFTEST read OK: R1-R6 fire / hold / SPLIT / NOT READ on synthetic results; taint vs lost vs void rounds; '
          'R2\'s eviction validity and missed targets; R5 ignores a tainted job; the recommendation; the smoke\'s '
          'expected runs (missing = a fault) and check\'s MISSING lines')


def main():
    a = sys.argv[1:]
    if a == ['--selftest']:
        return selftest()
    if not a:
        sys.exit(__doc__)
    opt = lambda k, d=None: a[a.index(k) + 1] if k in a else d
    res, pod = opt('--res', RES), opt('--pod', POD)
    jobs = jobs_index(opt('--jobs'))
    if a[0] == 'check':
        cmd_check(a[1])
    elif a[0] == 'startcheck':
        d = a[1].rstrip('/')
        for ln in startcheck_table(d, int(os.path.basename(d)[1:])):
            print(ln)
    elif a[0] == 'state':
        for r in rounds_of(a[1], res, pod):
            st, f = round_state(a[1], r, res, pod, jobs.get((a[1], r)))
            print(f'{a[1]} r{r}: {st}')
    elif a[0] == 'board':
        B = board(res, pod, jobs)
        if opt('--json'):
            json.dump(B, open(opt('--json'), 'w'), indent=1, default=str)
        md = to_md(B)
        if opt('--md'):
            open(opt('--md'), 'w').write(md + '\n')
        print(md)
    else:
        sys.exit(__doc__)


if __name__ == '__main__':
    main()
