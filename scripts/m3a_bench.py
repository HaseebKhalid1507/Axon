#!/usr/bin/env python3
"""M3a PR C's serving cells (pre-registered in docs/log/2026-12-03-moe-pool-tune.md, amended 12-03). Stdlib only.

    m3a_bench.py calib URL                tokens per unit of every prompt kind (prints "CALIB <json>")
    m3a_bench.py classic URL --c C --round R --tag T --out DIR [--n N] [--prompt 512] [--max-tokens 256]
    m3a_bench.py inflight URL --round R --tag T --out DIR [--session 6000] [--turns 64,256,1110] [--pairs 3]
                 [--bg 3] [--bg-new 64] [--bg-out 256] [--turn-out 16] [--wait-s 5] [--warm 1]
    common: [--ratio CALIB] [--prompts diverse|filler] [--profile-log SERVER_STDERR] [--experts N_EXPERT,K]

Requests: POST /v1/completions, stream, stream_options.include_usage, temperature 0 (greedy: every arm must
give every request the same text; its md5 is in requests.jsonl). Every arm gets the same requests in the same
order (seeded by round, cell, request); a fresh server per arm.

Prompts (--prompts diverse, the default since the 12-03 amendment): each request is one of KINDS (18 kinds of
text: code, maths, French, German, Spanish, Russian, Chinese, a CSV table, JSON records, a recipe, law, medicine,
sports, astronomy, chemistry, finance, music, history), its own seeded text of that kind and an instruction of its
own. The requests of a classic cell are all of different kinds (N <= 18), as are the inflight cell's sessions, so
concurrent requests route through different experts and give different replies (the filler prompts of before
gave byte-identical replies to "unique" prompts, and rows that route alike are the MoE pool's best case). The
request index leads the prompt: no two requests share more than a token or two of prefix. A kind's tokens per
unit are calibrated on the job's first server (`calib`, a function of the tokenizer alone; --ratio takes its
JSON, or one number for every kind). --prompts filler: the prompts of before, exactly (filler words, the salt
first), to reproduce the earlier runs.

classic (C = 1 / 2 / 4 / 8): C client threads pull requests 0..N-1 (N = max(4, 2C)) from one counter; each
  --prompt tokens, --max-tokens out. agg_tok_s = sum(completion_tokens) / wall (first send -> last stream end);
  ttft (send -> first text chunk) p50/p99; itl (gaps between text chunks, all streams pooled) p50/p99;
  distinct_replies = distinct reply md5s of the n (a cell with fewer than n is flagged DUP on stderr).
inflight ("turn in flight", 4 sessions x <= 8k): 4 sessions of --session tokens are primed (unmeasured, 1 token
  out each, session 0 last). Then --warm unmeasured warm-ups (the 12-03 amendment): the background turns below
  with 16 out, and once they stream a turn of 256 new tokens on session 0 (1 out): a two-pass feed of >= LEARN_MIN
  tokens, so the server knows a prompt token's cost before the measured pairs and its chunk floor applies to them
  (unlearned, a busy step feeds SEED_CHUNK = 512 tokens whatever the floor). Then --pairs pairs per turn size N
  in --turns, the sizes interleaved: a pair is
  - alone: session 0's turn (its prefix + N new tokens, --turn-out out) with nothing else in flight;
  - in flight: --bg turns on sessions 1..3 (their prefix + --bg-new new tokens, --bg-out out) are sent, and once
    every one of them streams text (or --wait-s passed: a one-at-a-time server streams one), session 0's turn of
    N new tokens goes; then every request is waited for.
  Each turn's new tokens are its own (the pair's two turns differ in text, not in size), so both reuse exactly
  the session's prefix: cached_tokens is recorded per request. Within a pair the order alternates (alone first
  on even pairs). diff = ttft(in flight) - ttft(alone), per pair. The background streams' ITL is split by
  whether the gap overlaps the in-flight turn's prefill (its send -> its first chunk).
--profile-log: the server's stderr under AXON_MOE_PROFILE; a classic cell records the pool step reports written
  during it (`used_by_rows`: rows -> the "experts used X a CPU layer" of each report; an inflight run, on its
  first cell, for all its pairs) and, with --experts, D(B) for uniform routing (n_e (1 - (1 - k/n_e)^B)) beside them.
Output: one JSON line per cell on stdout and in OUT/cells.jsonl; per request OUT/requests.jsonl.
"""
import hashlib, http.client, json, os, random, re, statistics, sys, threading, time, urllib.parse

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


def _w(t):
    return t.split()


V = {
    'french': _w("le la les un une des maison jardin ville rivière montagne soleil lune pain fromage vin livre "
                 "école enfant mère père ami voiture train gare marché rue fenêtre porte table chaise lumière nuit "
                 "matin soir hiver été printemps automne mer plage bateau chanson musique histoire travail "
                 "toujours jamais souvent ici là-bas très bien petit grand beau vieux nouveau rouge vert bleu "
                 "mange regarde parle marche chante écrit lit dort court pense"),
    'german': _w("der die das ein eine Haus Garten Stadt Fluss Berg Sonne Mond Brot Käse Bier Buch Schule Kind "
                 "Mutter Vater Freund Auto Zug Bahnhof Markt Straße Fenster Tür Tisch Stuhl Licht Nacht Morgen "
                 "Abend Winter Sommer Frühling Herbst Meer Strand Schiff Lied Musik Geschichte Arbeit immer nie "
                 "oft hier dort sehr gut klein groß schön alt neu rot grün blau isst schaut spricht geht singt "
                 "schreibt liest schläft läuft denkt und aber weil"),
    'spanish': _w("el la los las un una casa jardín ciudad río montaña sol luna pan queso vino libro escuela niño "
                  "madre padre amigo coche tren estación mercado calle ventana puerta mesa silla luz noche mañana "
                  "tarde invierno verano primavera otoño mar playa barco canción música historia trabajo siempre "
                  "nunca aquí allí muy bien pequeño grande bonito viejo nuevo rojo verde azul come mira habla "
                  "camina canta escribe lee duerme corre piensa y pero porque"),
    'russian': _w("дом сад город река гора солнце луна хлеб сыр книга школа ребёнок мать отец друг машина поезд "
                  "вокзал рынок улица окно дверь стол стул свет ночь утро вечер зима лето весна осень море пляж "
                  "корабль песня музыка история работа всегда никогда здесь там очень хорошо маленький большой "
                  "красивый старый новый красный зелёный синий ест смотрит говорит идёт поёт пишет читает спит"),
    'chinese': list("我们你他她这那是的了在有不人大中国上下天地日月水火山风雨花草树木学校老师学生朋友家庭工作生活时间今天明天"
                    "昨天吃饭喝茶看书写字说话走路跑步唱歌音乐电影城市农村历史文化科学技术经济社会世界和平"),
    'legal': _w("whereas hereinafter party parties agreement covenant indemnify liability breach termination "
                "jurisdiction arbitration clause herein thereof pursuant statute plaintiff defendant tort "
                "negligence damages warranty lessee lessor estoppel fiduciary injunction remedy consideration "
                "severability counterpart notwithstanding obligation assignment successor licensor licensee "
                "confidential proprietary governing waiver amendment executed"),
    'medical': _w("patient presents fever cough dyspnea tachycardia hypertension diabetes mellitus insulin "
                  "creatinine hemoglobin platelets leukocytosis sepsis pneumonia myocardial infarction troponin "
                  "electrocardiogram stenosis anticoagulation heparin warfarin biopsy carcinoma metastasis "
                  "chemotherapy radiotherapy prognosis differential diagnosis auscultation crackles edema renal "
                  "hepatic jaundice bilirubin antibiotic dosage contraindicated"),
    'music': _w("C G Am F Dm Em Bb E7 A7 D G7 Cmaj7 Fmaj7 verse chorus bridge tempo allegro andante crescendo "
                "staccato legato forte piano melody harmony rhythm syncopation bassline riff guitar drums violin "
                "cello saxophone trumpet octave fifth minor major key signature bar beat"),
    'history': _w("empire dynasty revolution treaty war battle king queen emperor parliament republic colony "
                  "independence reform crusade siege alliance armistice constitution revolt monarchy feudal "
                  "industrial renaissance enlightenment migration trade route silk spice plague famine "
                  "conquest annexation partition abdication coronation"),
}
NAMES = _w("Alice Bruno Chen Daria Elif Farid Greta Hiro Ines Jonas Kaito Lena Mateo Nadia Omar Priya "
           "Quentin Rosa Sven Tara Umar Vera Wen Yusuf Zoe")
TOPICS = _w("volcanoes bees glaciers bridges lighthouses chess comets tides orchards railways deserts "
            "coral jazz pottery satellites forests windmills caves")


def _prose(r, n, vocab, sep=' ', stop='.'):
    out, k = [], 0
    while k < n:
        m = r.randint(6, 14)
        out.append(sep.join(r.choice(vocab) for _ in range(m)) + stop)
        k += m
    return ' '.join(out)


def _python(r, n):
    out, k = [], 0
    while k < n:
        f, a, b = r.choice(TOPICS)[:-1], r.choice('xyzuvw'), r.randint(2, 99)
        out.append(f'def {f}_{r.randint(0, 999)}({a}, n={b}):\n    total = 0\n'
                   f'    for i in range({a}):\n        total += i * {r.randint(2, 9)} % n\n'
                   f'    return total + {r.randint(0, 500)}\n')
        k += 34
    return '\n'.join(out)


def _math(r, n):
    out, k = [], 0
    while k < n:
        x, y, z = r.randint(10, 990), r.randint(2, 60), r.randint(3, 40)
        out.append(f'Problem {len(out) + 1}. A {r.choice(TOPICS)[:-1]} survey counts {x} items in {y} days, '
                   f'then {z} more each day. How many after {r.randint(5, 90)} days?')
        k += 24
    return '\n'.join(out)


def _csv(r, n):
    out, k = ['id,name,city,amount,date'], 5
    while k < n:
        out.append(f'{len(out)},{r.choice(NAMES)},{r.choice(TOPICS)},{r.randint(1, 99999) / 100:.2f},'
                   f'2026-{r.randint(1, 12):02d}-{r.randint(1, 28):02d}')
        k += 5
    return '\n'.join(out)


def _json(r, n):
    out, k = [], 0
    while k < n:
        out.append(json.dumps({'user': r.choice(NAMES), 'score': r.randint(0, 100), 'tags': r.sample(TOPICS, 2),
                               'active': r.random() < 0.5}))
        k += 8
    return '\n'.join(out)


def _recipe(r, n):
    ing = _w("flour sugar butter eggs milk salt yeast garlic onion tomato basil rice lentils cumin ginger lemon "
             "honey cinnamon carrots potatoes")
    out, k = [], 0
    while k < n:
        out.append(f'- {r.randint(1, 500)} g {r.choice(ing)}, then {r.choice(["stir", "fold", "whisk", "bake"])} '
                   f'for {r.randint(1, 60)} minutes at {r.randint(120, 240)} C')
        k += 12
    return '\n'.join(out)


def _sports(r, n):
    out, k = [], 0
    while k < n:
        out.append(f'{r.choice(NAMES)} United {r.randint(0, 5)} - {r.randint(0, 5)} {r.choice(NAMES)} City: '
                   f'goal in minute {r.randint(1, 90)}, {r.randint(10000, 90000)} fans, a red card.')
        k += 18
    return '\n'.join(out)


def _astro(r, n):
    out, k = [], 0
    while k < n:
        out.append(f'Exoplanet K{r.randint(100, 9999)}b: mass {r.uniform(0.1, 30):.2f} Earth, radius '
                   f'{r.uniform(0.3, 12):.2f}, period {r.uniform(0.5, 900):.1f} days, star type '
                   f'{r.choice("OBAFGKM")}{r.randint(0, 9)}.')
        k += 16
    return '\n'.join(out)


def _chem(r, n):
    el = _w("H2 O2 N2 CO2 H2O NaCl HCl NaOH CH4 C2H6 NH3 Fe Fe2O3 Cu CuSO4 Zn ZnCl2 KMnO4 H2SO4 CaCO3 CaO")
    out, k = [], 0
    while k < n:
        out.append(f'{r.randint(1, 4)}{r.choice(el)} + {r.randint(1, 4)}{r.choice(el)} -> '
                   f'{r.randint(1, 4)}{r.choice(el)} + {r.choice(el)}  (dH = {r.randint(-900, 400)} kJ/mol)')
        k += 12
    return '\n'.join(out)


def _finance(r, n):
    out, k = [], 0
    while k < n:
        t = ''.join(r.choice('ABCDEFGHIKLMNOPRSTUVWXYZ') for _ in range(r.randint(3, 4)))
        o = r.uniform(5, 900)
        out.append(f'{t} 2026-{r.randint(1, 12):02d}-{r.randint(1, 28):02d} open {o:.2f} close '
                   f'{o * r.uniform(0.9, 1.1):.2f} volume {r.randint(1000, 9000000)}')
        k += 12
    return '\n'.join(out)


# kind -> (text of about n units from rng r, the instruction after it; {t} a topic, {p} a name)
KINDS = {
    'python': (_python, '# Task: add a function `{t}_summary` that calls each function above, with tests.\n'),
    'math': (_math, 'Solve the last problem step by step, then check the answer.\nSolution:'),
    'french': (lambda r, n: _prose(r, n, V['french']), 'Traduisez ce texte en anglais, puis résumez-le.\n'),
    'german': (lambda r, n: _prose(r, n, V['german']), 'Fasse diesen Text in drei Sätzen zusammen.\n'),
    'spanish': (lambda r, n: _prose(r, n, V['spanish']), 'Escribe un poema corto sobre {t} con estas palabras.\n'),
    'russian': (lambda r, n: _prose(r, n, V['russian']), 'Перескажи этот текст и объясни его смысл.\n'),
    'chinese': (lambda r, n: _prose(r, n, V['chinese'], sep='', stop='。'), '请用英文总结上面的内容。\n'),
    'csv': (_csv, 'Write a SQL query over this table (named sales) that totals the amount by city for {p}.\n'),
    'json': (_json, 'Summarize these records in one paragraph: who scores highest, and which tags recur?\n'),
    'recipe': (_recipe, 'Rewrite these steps as a recipe card for a dish named after {p}, with a title.\n'),
    'legal': (lambda r, n: _prose(r, n, V['legal']), 'Draft a confidentiality clause between {p} and a '
              'supplier of {t}.\n'),
    'medical': (lambda r, n: _prose(r, n, V['medical']), 'Give a differential diagnosis for this patient, '
                '{p}, with the tests to order.\n'),
    'sports': (_sports, 'Write a newspaper match report of the last game, quoting {p}.\n'),
    'astronomy': (_astro, 'Which of these planets could be habitable? Explain for a student.\n'),
    'chemistry': (_chem, 'Balance the last equation and say whether it releases heat.\n'),
    'finance': (_finance, 'Compute each ticker\'s daily return and name the best one.\n'),
    'music': (lambda r, n: _prose(r, n, V['music'], stop=' |'), 'Write lyrics for a chorus over these chords, '
              'about {t}.\n'),
    'history': (lambda r, n: _prose(r, n, V['history']), 'Write a short essay on the causes of the last event '
                'named, as {p} would tell it.\n'),
}
KIND_NAMES = list(KINDS)


def kind_text(kind, n_units, seed):
    """Seeded text of `kind`, about n_units units (`calib` measures tokens per unit), then its instruction."""
    r = random.Random(f'{kind}-{seed}')
    gen, instr = KINDS[kind]
    return gen(r, n_units) + '\n\n' + instr.format(t=r.choice(TOPICS), p=r.choice(NAMES))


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


def ratio(o, kind='filler'):
    """Tokens per unit of `kind`: --ratio's JSON (calib's), or one number for every kind."""
    v = o.get('ratio') or os.environ.get('M3A_RATIO') or '1.0'
    if v.lstrip().startswith('{'):
        d = json.loads(v)
        return float(d.get(kind) or d.get('filler') or 1.0)
    return float(v)


def words(tokens, o, kind='filler'):
    return max(1, int(round(tokens / ratio(o, kind))))


def calib(url):
    """Tokens per unit: the filler's (2000 words) and every kind's (400 units, the instruction's tokens out)."""
    out = {}
    r = stream(url, filler(2000, 'calib'), 1)
    out['filler'] = round(r['usage'].get('prompt_tokens') / 2000, 4)
    for k, (gen, instr) in KINDS.items():
        n = 400
        rr = random.Random(f'calib-{k}')
        base = stream(url, '\n\n' + instr.format(t=TOPICS[0], p=NAMES[0]), 1)['usage'].get('prompt_tokens')
        full = stream(url, gen(rr, n) + '\n\n' + instr.format(t=TOPICS[0], p=NAMES[0]), 1)['usage']
        out[k] = round(max(1, full.get('prompt_tokens') - base) / n, 4)
    print('CALIB ' + json.dumps(out, separators=(',', ':')), flush=True)


def diverse(o):
    return o.get('prompts', 'diverse') != 'filler'


def prof_mark(o):
    """--profile-log's size now (None: no log), for `prof_used` after a cell."""
    f = o.get('profile-log')
    return (f, os.path.getsize(f) if os.path.exists(f) else 0) if f else None


def prof_used(o, mark, cell):
    """The pool step reports written to --profile-log since `mark`: rows -> experts used a CPU layer (and with
    --experts N_E,K, uniform routing's D(B))."""
    if not mark:
        return
    time.sleep(0.5)
    f, at = mark
    with open(f, errors='replace') as fh:
        fh.seek(at)
        text = fh.read()
    pat = re.compile(r'^\[moe profile\] pool step of (\d+) rows, (\d+) steps,.*experts used ([\d.]+) a CPU layer',
                     re.M)
    used = {}
    for m in pat.finditer(text):
        used.setdefault(m.group(1), []).append(float(m.group(3)))
    cell['used_by_rows'] = used
    if o.get('experts'):
        ne, k = (int(x) for x in o['experts'].split(','))
        cell['used_uniform'] = {b: round(ne * (1 - (1 - k / ne) ** int(b)), 2) for b in used}


def classic(url, o):
    C, R, tag = int(o['c']), int(o['round']), o['tag']
    N = int(o.get('n', max(4, 2 * C)))
    pt, mt = int(o.get('prompt', 512)), int(o.get('max-tokens', 256))
    pw = words(pt, o)
    if diverse(o) and N > len(KIND_NAMES):
        sys.exit(f'classic: {N} requests, {len(KIND_NAMES)} kinds (every request of a cell a different kind)')
    nxt, lock, res = [0], threading.Lock(), [None] * N
    mark = prof_mark(o)

    def worker():
        while True:
            with lock:
                g = nxt[0]
                nxt[0] += 1
            if g >= N:
                return
            if diverse(o):
                kind = KIND_NAMES[(g + 5 * R + C) % len(KIND_NAMES)]
                prompt = f'#{g} [m3a classic r{R} c{C}] ' + kind_text(kind, words(pt, o, kind), f'{R}-{C}-{g}')
            else:
                prompt = f'[m3a classic r{R} c{C} #{g}] ' + filler(pw, f'classic-{R}-{C}-{g}')
            res[g] = stream(url, prompt, mt)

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
    distinct = len({q['md5'] for q in reqs})
    if distinct < N:
        print(f'DUP classic {tag} r{R} c{C}: {distinct} distinct replies of {N}', file=sys.stderr, flush=True)
    cell = dict(cell='classic', tag=tag, round=R, c=C, n=N, wall_s=round(wall, 3),
                agg_tok_s=round(toks / wall, 2), completion_tokens=toks,
                ttft_p50_ms=pct(ttft, 50), ttft_p99_ms=pct(ttft, 99),
                itl_p50_ms=pct(itl, 50), itl_p99_ms=pct(itl, 99),
                md5=hashlib.md5(''.join(q['md5'] for q in reqs).encode()).hexdigest()[:12],
                distinct_replies=distinct, prompts=o.get('prompts', 'diverse'),
                prompt_tokens=[q['prompt_tokens'] for q in reqs], t_start=t0)
    prof_used(o, mark, cell)
    emit(o['out'], cell, reqs)


def session_kind(s):
    return KIND_NAMES[(7 * s + 3) % len(KIND_NAMES)]


def session_prefix(s, o):
    if diverse(o):
        k = session_kind(s)
        return f'Session {s}. ' + kind_text(k, words(int(o.get('session', 6000)), o, k), f'session-{s}')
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
        if diverse(o):
            k = session_kind(s)
            return pre[s] + f'\nTurn {key}: ' + kind_text(k, words(n, o, k), f'turn-{R}-{s}-{key}')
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

    # Warm-ups (unmeasured): the background turns, then a two-pass feed of >= LEARN_MIN tokens on session 0, so
    # the prompt cost is learned and the floor applies to the measured pairs (else a busy step feeds 512 tokens).
    for w in range(int(o.get('warm', 1))):
        bg, first = [None] * nbg, threading.Semaphore(0)

        def gow(i):
            bg[i] = stream(url, turn(i + 1, bg_new, f'w-{w}-{i}'), 16, on_first=first.release)

        ws = [threading.Thread(target=gow, args=(i,)) for i in range(nbg)]
        t_bg = time.perf_counter()
        for t in ws:
            t.start()
        streaming = 0
        while streaming < nbg and first.acquire(timeout=max(0.0, t_bg + wait_s - time.perf_counter())):
            streaming += 1
        stream(url, turn(0, 256, f'w-{w}'), 1)
        for t in ws:
            t.join()

    mark = prof_mark(o)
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
    bg_md5 = [q['md5'] for q in reqs if q.get('role') == 'bg']
    for c in cells:
        c['bg_distinct_replies'], c['bg_replies'] = len(set(bg_md5)), len(bg_md5)
        c['prompts'] = o.get('prompts', 'diverse')
    if cells:
        prof_used(o, mark, cells[0])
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
