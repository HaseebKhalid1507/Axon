#!/usr/bin/env python3
"""M3a PR C's serving cells (pre-registered in docs/log/2026-12-03-moe-pool-tune.md). Stdlib only.

    m3a_bench.py calib URL                                     tokens per filler word (prints "CALIB <ratio>")
    m3a_bench.py classic URL --c C --round R --tag T --out DIR [--n N] [--prompt 512] [--max-tokens 256]
    m3a_bench.py inflight URL --round R --tag T --out DIR [--session 6000] [--turns 64,256,1110] [--pairs 3]
                 [--bg 3] [--bg-new 64] [--bg-out 256] [--turn-out 16] [--wait-s 5]

Requests: POST /v1/completions, stream, stream_options.include_usage, temperature 0 (greedy: every arm must
give every request the same text; its md5 is in requests.jsonl). Prompts are filler words from a fixed list,
seeded by (round, cell, request): every arm gets the same requests in the same order; a fresh server per arm.

classic (C = 1 / 2 / 4 / 8): C client threads pull requests 0..N-1 (N = max(4, 2C)) from one counter; each a
  unique salted prompt of --prompt tokens (no request reuses another's prefix), --max-tokens out. agg_tok_s =
  sum(completion_tokens) / wall (first send -> last stream end); ttft (send -> first text chunk) p50/p99; itl
  (gaps between text chunks, all streams pooled) p50/p99.
inflight ("turn in flight", 4 sessions x <= 8k): 4 sessions of --session tokens are primed (unmeasured, 1 token
  out each, session 0 last). Then --pairs pairs per turn size N in --turns, the sizes interleaved: a pair is
  - alone: session 0's turn (its prefix + N new tokens, --turn-out out) with nothing else in flight;
  - in flight: --bg turns on sessions 1..3 (their prefix + --bg-new new tokens, --bg-out out) are sent, and once
    every one of them streams text (or --wait-s passed: a one-at-a-time server streams one), session 0's turn of
    N new tokens goes; then every request is waited for.
  Each turn's new tokens are its own (the pair's two turns differ in text, not in size), so both reuse exactly
  the session's prefix: cached_tokens is recorded per request. Within a pair the order alternates (alone first
  on even pairs). diff = ttft(in flight) - ttft(alone), per pair. The background streams' ITL is split by
  whether the gap overlaps the in-flight turn's prefill (its send -> its first chunk).
Output: one JSON line per cell on stdout and in OUT/cells.jsonl; per request OUT/requests.jsonl.
"""
import hashlib, http.client, json, os, random, statistics, sys, threading, time, urllib.parse

WORDS = ("time year people way day man thing woman life child world school state family student group country "
         "problem hand part place case week company system program question work government number night point "
         "home water room mother area money story fact month lot right study book eye job word business issue "
         "side kind head house service friend father power hour game line end member law car city community name "
         "president team minute idea kid body information back parent face others level office door health person "
         "art war history party result change morning reason research girl guy moment air teacher force education").split()


def opts(argv):
    o, pos, i = {}, [], 0
    while i < len(argv):
        if argv[i].startswith('--'):
            o[argv[i][2:]] = argv[i + 1]
            i += 2
        else:
            pos.append(argv[i])
            i += 1
    return pos, o


def filler(n_words, seed):
    r = random.Random(seed)
    return ' '.join(r.choice(WORDS) for _ in range(n_words))


def stream(url, prompt, max_tokens, timeout=1800, on_first=None):
    """One streamed completion: dict(t0, times=[text chunk times], end, md5, usage, finish); on_first() at its
    first text chunk."""
    u = urllib.parse.urlparse(url)
    c = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=timeout)
    body = {'prompt': prompt, 'max_tokens': max_tokens, 'temperature': 0, 'stream': True,
            'stream_options': {'include_usage': True}}
    t0 = time.perf_counter()
    c.request('POST', '/v1/completions', json.dumps(body), {'Content-Type': 'application/json'})
    r = c.getresponse()
    if r.status != 200:
        raise RuntimeError(f'HTTP {r.status}: {r.read()[:300]!r}')
    times, usage, finish, buf, h = [], None, None, b'', hashlib.md5()
    while True:
        chunk = r.read1(65536)
        if not chunk:
            break
        buf += chunk
        while b'\n\n' in buf:
            ev, buf = buf.split(b'\n\n', 1)
            for line in ev.split(b'\n'):
                line = line.rstrip(b'\r')
                if not line.startswith(b'data:'):
                    continue
                d = line[5:].strip()
                if d == b'[DONE]':
                    continue
                j = json.loads(d)
                if j.get('usage'):
                    usage = j['usage']
                for ch in j.get('choices') or []:
                    t = ch.get('text') or ''
                    if t:
                        times.append(time.perf_counter())
                        h.update(t.encode())
                        if on_first and len(times) == 1:
                            on_first()
                    if ch.get('finish_reason'):
                        finish = ch['finish_reason']
    end = time.perf_counter()
    c.close()
    return dict(t0=t0, times=times, end=end, md5=h.hexdigest()[:12], usage=usage or {}, finish=finish)


def pct(v, q):
    if not v:
        return None
    v = sorted(v)
    return v[min(len(v) - 1, int(round(q / 100 * (len(v) - 1))))]


def gaps(times):
    return [b - a for a, b in zip(times, times[1:])]


def rec(r, **kw):
    u = r['usage']
    return dict(kw, ttft_ms=(r['times'][0] - r['t0']) * 1e3 if r['times'] else None, n_chunks=len(r['times']),
                prompt_tokens=u.get('prompt_tokens'), completion_tokens=u.get('completion_tokens'),
                cached=(u.get('prompt_tokens_details') or {}).get('cached_tokens'), finish=r['finish'],
                md5=r['md5'], dur_ms=(r['end'] - r['t0']) * 1e3)


def emit(out, cell, reqs):
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, 'requests.jsonl'), 'a') as f:
        for q in reqs:
            f.write(json.dumps(q) + '\n')
    with open(os.path.join(out, 'cells.jsonl'), 'a') as f:
        f.write(json.dumps(cell) + '\n')
    print(json.dumps(cell), flush=True)


def ratio(o):
    return float(o.get('ratio') or os.environ.get('M3A_RATIO') or 1.0)


def words(tokens, o):
    return max(1, int(round(tokens / ratio(o))))


def calib(url):
    n = 2000
    r = stream(url, filler(n, 'calib'), 1)
    pt = r['usage'].get('prompt_tokens')
    print(f'CALIB {pt / n:.4f}', flush=True)


def classic(url, o):
    C, R, tag = int(o['c']), int(o['round']), o['tag']
    N = int(o.get('n', max(4, 2 * C)))
    pw, mt = words(int(o.get('prompt', 512)), o), int(o.get('max-tokens', 256))
    nxt, lock, res = [0], threading.Lock(), [None] * N

    def worker():
        while True:
            with lock:
                g = nxt[0]
                nxt[0] += 1
            if g >= N:
                return
            salt = f'[m3a classic r{R} c{C} #{g}] '
            res[g] = stream(url, salt + filler(pw, f'classic-{R}-{C}-{g}'), mt)

    ts = [threading.Thread(target=worker) for _ in range(C)]
    t0 = time.perf_counter()
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    wall = max(r['end'] for r in res) - min(r['t0'] for r in res)
    toks = sum(r['usage'].get('completion_tokens') or 0 for r in res)
    ttft = [(r['times'][0] - r['t0']) * 1e3 for r in res if r['times']]
    itl = [g * 1e3 for r in res for g in gaps(r['times'])]
    reqs = [rec(r, cell='classic', tag=tag, round=R, c=C, i=g) for g, r in enumerate(res)]
    emit(o['out'], dict(cell='classic', tag=tag, round=R, c=C, n=N, wall_s=round(wall, 3),
                        agg_tok_s=round(toks / wall, 2), completion_tokens=toks,
                        ttft_p50_ms=pct(ttft, 50), ttft_p99_ms=pct(ttft, 99),
                        itl_p50_ms=pct(itl, 50), itl_p99_ms=pct(itl, 99),
                        md5=hashlib.md5(''.join(q['md5'] for q in reqs).encode()).hexdigest()[:12],
                        t_start=t0), reqs)


def session_prefix(s, o):
    return f'Session {s}. ' + filler(words(int(o.get('session', 6000)), o), f'session-{s}')


def inflight(url, o):
    R, tag = int(o['round']), o['tag']
    turns = [int(x) for x in o.get('turns', '64,256,1110').split(',')]
    pairs, nbg = int(o.get('pairs', 3)), int(o.get('bg', 3))
    bg_new, bg_out, turn_out = int(o.get('bg-new', 64)), int(o.get('bg-out', 256)), int(o.get('turn-out', 16))
    wait_s = float(o.get('wait-s', 5))
    pre = {s: session_prefix(s, o) for s in range(nbg + 1)}
    # Prime: every session's prefix (session 0 last), unmeasured.
    for s in list(range(1, nbg + 1)) + [0]:
        stream(url, pre[s] + '\n', 1)

    def turn(s, n, key):
        return pre[s] + f'\nTurn {key}: ' + filler(words(n, o), f'turn-{R}-{s}-{key}')

    reqs = []

    def alone(n, p):
        r = stream(url, turn(0, n, f'a-{n}-{p}'), turn_out)
        q = rec(r, cell='inflight', tag=tag, round=R, turn=n, pair=p, arm='alone', role='turn')
        reqs.append(q)
        return q

    def busy(n, p):
        bg, first = [None] * nbg, threading.Semaphore(0)

        def go(i):
            bg[i] = stream(url, turn(i + 1, bg_new, f'b-{n}-{p}-{i}'), bg_out, on_first=first.release)

        started = [threading.Thread(target=go, args=(i,)) for i in range(nbg)]
        t_bg = time.perf_counter()
        for t in started:
            t.start()
        # Until every background request streams, or wait_s (a one-at-a-time server streams one of them).
        streaming = 0
        while streaming < nbg and first.acquire(timeout=max(0.0, t_bg + wait_s - time.perf_counter())):
            streaming += 1
        r = stream(url, turn(0, n, f'i-{n}-{p}'), turn_out)
        for t in started:
            t.join()
        q = rec(r, cell='inflight', tag=tag, round=R, turn=n, pair=p, arm='inflight', role='turn',
                bg_lead_ms=(r['t0'] - t_bg) * 1e3, bg_streaming=streaming)
        reqs.append(q)
        win = (r['t0'], r['times'][0] if r['times'] else r['end'])
        during, other = [], []
        for i, b in enumerate(bg):
            reqs.append(rec(b, cell='inflight', tag=tag, round=R, turn=n, pair=p, arm='inflight', role='bg', i=i))
            for a, c in zip(b['times'], b['times'][1:]):
                (during if a < win[1] and c > win[0] else other).append((c - a) * 1e3)
        q['_itl_during'], q['_itl_other'] = during, other
        return q

    rows = []
    for p in range(pairs):
        for n in turns:
            a, b = (alone(n, p), busy(n, p)) if p % 2 == 0 else tuple(reversed((busy(n, p), alone(n, p))))
            rows.append((n, a, b))
    cells = []
    for n in turns:
        mine = [(a, b) for m, a, b in rows if m == n]
        diffs = [b['ttft_ms'] - a['ttft_ms'] for a, b in mine]
        during = [g for _, b in mine for g in b['_itl_during']]
        other = [g for _, b in mine for g in b['_itl_other']]
        cells.append(dict(cell='inflight', tag=tag, round=R, turn=n, pairs=len(mine), diffs_ms=diffs,
                          diff_p50_ms=statistics.median(diffs),
                          alone_ttft_ms=[a['ttft_ms'] for a, _ in mine],
                          inflight_ttft_ms=[b['ttft_ms'] for _, b in mine],
                          cached_alone=[a['cached'] for a, _ in mine], cached_inflight=[b['cached'] for _, b in mine],
                          new_tokens=[a['prompt_tokens'] - (a['cached'] or 0) for a, _ in mine],
                          bg_itl_during_p50_ms=pct(during, 50), bg_itl_during_p99_ms=pct(during, 99),
                          bg_itl_other_p50_ms=pct(other, 50), bg_itl_other_p99_ms=pct(other, 99)))
    for q in reqs:
        q.pop('_itl_during', None)
        q.pop('_itl_other', None)
    for i, c in enumerate(cells):
        emit(o['out'], c, reqs if i == 0 else [])


def main():
    pos, o = opts(sys.argv[1:])
    if len(pos) < 2:
        sys.exit(__doc__)
    what, url = pos[0], pos[1]
    {'calib': lambda: calib(url), 'classic': lambda: classic(url, o), 'inflight': lambda: inflight(url, o)}[what]()


if __name__ == '__main__':
    main()
