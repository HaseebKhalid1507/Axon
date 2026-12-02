#!/usr/bin/env python3
"""H100 serving showdown client: one closed-loop load generator for every engine (Axon, vLLM, SGLang). Stdlib only.

    sd_client.py cell URL --workload mix|classic --c C [--n N] [--round R] [--set FILE] [--tag T] [--out DIR]
                         [--slo-itl-ms 50] [--slo-ttft-ms 2000] [--slo-ttft-ms-per-ktok 250] [--timeout S]
    sd_client.py warm URL [--c 4] [--n 8] [--set FILE] [--long 0] [--ctx N]   untimed warm-up (short; --long K adds K long)
    --ctx N: the engine's context; any request that could overflow it is refused before sending (cell) or skipped (warm)

Closed loop: C client threads pull request numbers 0..N-1 from one shared counter; each sends its request, reads the
whole stream, then pulls the next. N defaults to max(16, 2C) for mix and 2C for classic (2 requests per client,
the 4090 cell's serve_load workload). Request g of a cell is the published set's entry (g + off) mod len(set), with
off fixed by (round, C): every engine gets the same requests in the same order at a given cell.

Every prompt starts with a unique salt ("[sd r1 c32 #17 3f2a91] "), so no request reuses another's prefix from a
cache, across rounds or engines (only the chat template's own system prefix can be shared, on every engine alike).
Requests: POST /v1/chat/completions, stream, stream_options.include_usage, temperature 0, the entry's max_tokens.
No ignore_eos (Axon has none): completion lengths are reported, so a short-stopping engine shows.

Metrics (one JSON line per cell on stdout and in OUT/cells.jsonl; per request in OUT/requests.jsonl):
  agg_tok_s      sum(completion_tokens) / wall; wall = first send -> last stream end
  in_tok_s       sum(prompt_tokens) / wall
  ttft_ms        send -> first content chunk; p50/p99 overall, p50/p99 short-only and long-only
  itl_ms         gaps between content chunks, all streams pooled; p50/p99
  tpot_ms        per request (last chunk - first chunk) / (completion_tokens - 1); p50/p99
  goodput_tok_s  completion tokens of the requests that met the SLO / wall; slo_ok = their fraction.
                 SLO: tpot <= --slo-itl-ms AND ttft <= --slo-ttft-ms + --slo-ttft-ms-per-ktok x prompt_ktok
  tok_per_chunk  completion_tokens / content chunks (1.0 = one token per SSE event; > 1 makes itl coarser)
"""
import hashlib, http.client, json, os, random, statistics, sys, threading, time, urllib.parse

SENT = "The quick brown fox jumps over the lazy dog near the river bank."   # = scripts/serve_load.py
HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_SET = os.path.join(HERE, "prompts-mix-v2.jsonl")
# Token budget (Qwen2.5 tokenizer through its chat template; check_prompts.py verifies all three):
CLASSIC_PROMPT_TOKENS = 519   # classic_entry(), counted with the AWQ and the FP8 repos' tokenizers
SALT_TOKENS = 24              # "[sd r2 c128 m1a2b3c #255] " is 16
MARGIN = 64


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


def stream(url, body, timeout=900):
    """One streamed chat request: dict(t0, times=[content chunk times], end, text_len, usage, finish)."""
    u = urllib.parse.urlparse(url)
    c = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=timeout)
    body = dict(body, stream=True, stream_options={'include_usage': True})
    t0 = time.perf_counter()
    c.request('POST', '/v1/chat/completions', json.dumps(body), {'Content-Type': 'application/json'})
    r = c.getresponse()
    if r.status != 200:
        raise RuntimeError(f'HTTP {r.status}: {r.read()[:300]!r}')
    times, nchar, usage, finish, buf, h = [], 0, None, None, b'', hashlib.sha256()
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
                    dl = ch.get('delta') or {}
                    piece = (dl.get('content') or '') + (dl.get('reasoning_content') or '')
                    if piece:
                        times.append(time.perf_counter())
                        nchar += len(piece)
                        h.update(piece.encode())
                    if ch.get('finish_reason'):
                        finish = ch['finish_reason']
    end = time.perf_counter()
    c.close()
    return {'t0': t0, 'times': times, 'end': end, 'chars': nchar, 'usage': usage, 'finish': finish,
            'text_sha': h.hexdigest()[:16]}


def model_id(url, timeout=30):
    u = urllib.parse.urlparse(url)
    c = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=timeout)
    c.request('GET', '/v1/models')
    return json.loads(c.getresponse().read())['data'][0]['id']


def pct(xs, p):
    """Nearest-rank percentile (scripts/serve_load.py's)."""
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p / 100 * len(xs)))]


def r1(x, nd=1):
    return None if x is None else round(x, nd)


def load_set(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def classic_entry():
    base = ' '.join([SENT] * (400 // 12 + 1))   # serve_load --prompt-words 400: ~560 tokens
    return {'id': 'classic', 'kind': 'classic', 'max_tokens': 512, 'prompt_tokens': CLASSIC_PROMPT_TOKENS, 'messages': [{'role': 'user', 'content':
            f'{base}\nWrite a long, detailed essay about the history of the Roman Empire.'}]}


def fits(e, ctx, max_tokens=None):
    """Whether entry e (with its max_tokens, or this one) fits a context of ctx tokens, salt and margin included."""
    pt = CLASSIC_PROMPT_TOKENS if e['kind'] == 'classic' else e.get('prompt_tokens')
    if pt is None:
        return False   # an uncounted prompt is never sent where a cap applies
    return pt + SALT_TOKENS + (max_tokens or e['max_tokens']) + MARGIN <= ctx


def plan(workload, C, n, rnd, entries, ctx=None):
    """[(g, entry)] for one cell: the same list for every engine at (workload, C, round). With ctx, refuses
    (SystemExit, nothing sent) if any request could overflow it."""
    if workload == 'classic':
        e = classic_entry()
        items = [(g, e) for g in range(n)]
    else:
        off = (rnd * 7919 + C * 31) % len(entries)
        items = [(g, entries[(g + off) % len(entries)]) for g in range(n)]
    if ctx:
        over = [e['id'] for _, e in items if not fits(e, ctx)]
        if over:
            sys.exit(f'sd_client: {len(over)} requests would overflow ctx {ctx} (ids {sorted(set(over))[:8]}): '
                     'refusing the cell before sending anything')
    return items


def run(url, items, C, salt, timeout):
    """Closed loop over items with C threads. Returns (results, t_start)."""
    mid = model_id(url)
    nxt, lock, out = [0], threading.Lock(), []

    def client():
        while True:
            with lock:
                if nxt[0] >= len(items):
                    return
                g, e = items[nxt[0]]
                nxt[0] += 1
            msgs = [dict(m) for m in e['messages']]
            msgs[-1]['content'] = f'[sd {salt} #{g}] ' + msgs[-1]['content']
            body = {'model': mid, 'messages': msgs, 'max_tokens': e['max_tokens'], 'temperature': 0}
            rec = {'g': g, 'id': e['id'], 'kind': e['kind'], 'max_tokens': e['max_tokens']}
            try:
                rec.update(stream(url, body, timeout))
            except Exception as ex:  # noqa: BLE001 (reported per request)
                rec['error'] = repr(ex)[:300]
            with lock:
                out.append(rec)

    ts = [threading.Thread(target=client, daemon=True) for _ in range(C)]
    t_start = time.perf_counter()
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    return out, t_start


def summarize(recs, t_start, C, o):
    ok = [r for r in recs if 'error' not in r and r['times']]
    slo_itl = float(o.get('slo-itl-ms', 50))
    slo_ttft = float(o.get('slo-ttft-ms', 2000))
    slo_k = float(o.get('slo-ttft-ms-per-ktok', 250))
    itl, rows = [], []
    for r in ok:
        u = r.get('usage') or {}
        ct = u.get('completion_tokens') or len(r['times'])
        pt = u.get('prompt_tokens')
        ttft = (r['times'][0] - r['t0']) * 1e3
        gaps = [(b - a) * 1e3 for a, b in zip(r['times'], r['times'][1:])]
        itl += gaps
        tpot = (r['times'][-1] - r['times'][0]) * 1e3 / (ct - 1) if ct > 1 else None
        good = (tpot is None or tpot <= slo_itl) and ttft <= slo_ttft + slo_k * (pt or 0) / 1000
        rows.append({'g': r['g'], 'id': r['id'], 'kind': r['kind'], 'prompt_tokens': pt, 'completion_tokens': ct,
                     'chunks': len(r['times']), 'ttft_ms': r1(ttft, 2), 'tpot_ms': r1(tpot, 3),
                     'itl_p50_ms': r1(pct(gaps, 50), 3), 'itl_max_ms': r1(max(gaps), 3) if gaps else None,
                     'finish': r['finish'], 'slo_ok': good, 'chars': r['chars'], 'text_sha': r['text_sha'],
                     't_send': r1(r['t0'] - t_start, 4), 't_end': r1(r['end'] - t_start, 4)})
    errs = [{'g': r['g'], 'error': r.get('error', 'no content')} for r in recs if 'error' in r or not r['times']]
    wall = max((r['end'] for r in ok), default=t_start) - t_start
    tok = sum(x['completion_tokens'] for x in rows)
    ptok = sum(x['prompt_tokens'] or 0 for x in rows)
    gtok = sum(x['completion_tokens'] for x in rows if x['slo_ok'])
    ttft = [x['ttft_ms'] for x in rows]
    tts = [x['ttft_ms'] for x in rows if x['kind'] in ('short', 'classic')]
    ttl = [x['ttft_ms'] for x in rows if x['kind'].startswith('long')]
    tpot = [x['tpot_ms'] for x in rows if x['tpot_ms'] is not None]
    cts = [x['completion_tokens'] for x in rows]
    fin = {}
    for x in rows:
        fin[x['finish']] = fin.get(x['finish'], 0) + 1
    s = {
        'c': C, 'requests': len(recs), 'ok': len(rows), 'errors': len(errs), 'error_sample': errs[:3],
        'wall_s': r1(wall, 3), 'completion_tokens': tok, 'prompt_tokens': ptok,
        'agg_tok_s': r1(tok / wall) if wall > 0 else None, 'in_tok_s': r1(ptok / wall) if wall > 0 else None,
        'ttft_ms_p50': r1(pct(ttft, 50)), 'ttft_ms_p99': r1(pct(ttft, 99)),
        'ttft_short_ms_p50': r1(pct(tts, 50)), 'ttft_short_ms_p99': r1(pct(tts, 99)),
        'ttft_long_ms_p50': r1(pct(ttl, 50)), 'ttft_long_ms_p99': r1(pct(ttl, 99)),
        'itl_ms_p50': r1(pct(itl, 50), 2), 'itl_ms_p99': r1(pct(itl, 99), 2),
        'tpot_ms_p50': r1(pct(tpot, 50), 2), 'tpot_ms_p99': r1(pct(tpot, 99), 2),
        'goodput_tok_s': r1(gtok / wall) if wall > 0 else None,
        'slo_ok': r1(sum(x['slo_ok'] for x in rows) / len(rows), 3) if rows else None,
        'slo': {'itl_ms': slo_itl, 'ttft_ms': slo_ttft, 'ttft_ms_per_ktok': slo_k},
        'tok_per_chunk': r1(tok / max(1, sum(x['chunks'] for x in rows)), 3),
        'completion_tokens_mean': r1(statistics.mean(cts)) if cts else None,
        'completion_tokens_min': min(cts) if cts else None, 'finish': fin,
    }
    return s, rows


def cmd_cell(url, o):
    workload = o.get('workload', 'mix')
    C = int(o.get('c', 8))
    rnd = int(o.get('round', 1))
    n = int(o['n']) if 'n' in o else (2 * C if workload == 'classic' else max(16, 2 * C))
    entries = load_set(o.get('set', DEFAULT_SET)) if workload == 'mix' else None
    salt = f"r{rnd} c{C} {workload[0]}{random.SystemRandom().getrandbits(24):06x}"
    items = plan(workload, C, n, rnd, entries, int(o['ctx']) if 'ctx' in o else None)
    recs, t0 = run(url, items, C, salt, float(o.get('timeout', 900)))
    s, rows = summarize(recs, t0, C, o)
    meta = {'tag': o.get('tag', ''), 'workload': workload, 'round': rnd, 'url': url, 'salt': salt,
            'set': os.path.basename(o.get('set', DEFAULT_SET)) if workload == 'mix' else 'serve_load-classic',
            'ts': round(time.time(), 3)}
    s = dict(meta, **s)
    if 'out' in o:
        os.makedirs(o['out'], exist_ok=True)
        with open(os.path.join(o['out'], 'requests.jsonl'), 'a') as f:
            for x in sorted(rows, key=lambda x: x['g']):
                f.write(json.dumps(dict(meta, **x)) + '\n')
        with open(os.path.join(o['out'], 'cells.jsonl'), 'a') as f:
            f.write(json.dumps(s) + '\n')
    print(json.dumps(s), flush=True)
    return s


def cmd_warm(url, o):
    C, n, nl = int(o.get('c', 4)), int(o.get('n', 8)), int(o.get('long', 0))
    entries = load_set(o.get('set', DEFAULT_SET))
    ctx = int(o['ctx']) if 'ctx' in o else None
    sh = [e for e in entries if e['kind'] == 'short' and (not ctx or fits(e, ctx, 32))]
    lg = sorted((e for e in entries if e['kind'] != 'short' and (not ctx or fits(e, ctx, 16))),
                key=lambda e: -(e['prompt_tokens'] or 0))
    if nl and not lg:
        nl = 0   # no long prompt fits this context: warm with short ones only
    items = [(g, dict(sh[g % len(sh)], max_tokens=32)) for g in range(n)]
    items += [(n + g, dict(lg[g % len(lg)], max_tokens=16)) for g in range(nl)]
    recs, t0 = run(url, items, C, f"warm {random.SystemRandom().getrandbits(24):06x}", float(o.get('timeout', 900)))
    bad = [r for r in recs if 'error' in r]
    print(json.dumps({'warm': len(recs), 'errors': len(bad), 's': round(time.perf_counter() - t0, 2),
                      'error_sample': [r['error'] for r in bad[:2]]}), flush=True)
    return 1 if bad else 0


def main():
    pos, o = opts(sys.argv[1:])
    if len(pos) != 2 or pos[0] not in ('cell', 'warm'):
        sys.exit(__doc__)
    if pos[0] == 'cell':
        s = cmd_cell(pos[1], o)
        sys.exit(0 if s['errors'] == 0 else 1)
    sys.exit(cmd_warm(pos[1], o))


if __name__ == '__main__':
    main()
