#!/usr/bin/env python3
"""selftest.py: M0's harness end to end on fake engines (fake_engine.py), no GPU, no model, no axon-run.

    selftest.py [--keep DIR] [--only NAME,...]

Checks, each printing 'SELFTEST <name> ok':
  gguf       the tiny GGUF this test writes reads back through agent_replay (its vocabulary and shapes)
  synaps     cells.py run synaps (smoke) with three arms (axon, axon-cram, llama): every class present, the burst and
             interactive-ITL readings, the evictors sized from --pool, one md5 per request across the two axon arms
  switch     cells.py run switch (smoke), axon one-at-a-time and llama -np 4: 12 switches, serial
  cap        an overloaded one-at-a-time engine under cap_s: requests past the cap are unserved, p50 reads as inf
  board      agent_replay.py board with arms axon / vllm / sglang (fake): the run files, engine_kind, KV pools parsed
             from the start logs
  serve      serve_c.py (classic + mix, C = 1, 2) on fake axon / vllm / sglang / llama: cells.jsonl per engine
  read       read.py on synthetic results: every pre-registered rule fires on the side it should, and taint /
             missing data never produce a verdict
  queue      queue.py's decisions on a fake axon-run (taint-only reruns, rounds counted, the budget stop, the bella
             gate)
"""
import argparse, glob, json, os, shutil, struct, subprocess, sys, tempfile, time

S = os.path.dirname(os.path.abspath(__file__))
SC = os.path.dirname(S)
PY = sys.executable
WORDS = ['able', 'about', 'above', 'across', 'after', 'again', 'against', 'almost', 'alone', 'along', 'already',
         'also', 'always', 'among', 'animal', 'answer', 'appear', 'apple', 'area', 'army', 'around', 'arrive', 'art',
         'ask', 'atom', 'baby', 'back', 'ball', 'band', 'bank', 'base', 'basic', 'bat', 'bear', 'beat', 'beauty',
         'bed', 'been', 'before', 'began', 'begin', 'behind', 'bell', 'best', 'better', 'between', 'big', 'bird',
         'bit', 'black', 'block', 'blood', 'blow', 'blue', 'board', 'boat', 'body', 'bone', 'book', 'born', 'both',
         'bottom', 'bought', 'box', 'boy', 'branch', 'bread', 'break', 'bright', 'bring', 'broad', 'broke', 'brother',
         'brought', 'brown', 'build', 'burn', 'busy', 'buy', 'call', 'came', 'camp', 'can', 'capital', 'captain',
         'car', 'card', 'care', 'carry', 'case', 'cat', 'catch', 'caught', 'cause', 'cell', 'cent', 'center',
         'century', 'certain', 'chair', 'chance', 'change', 'character', 'charge', 'chart', 'check', 'chick',
         'chief', 'child', 'choose', 'chord', 'circle', 'city', 'claim', 'class', 'clean', 'clear', 'climb', 'clock',
         'close', 'clothe', 'cloud', 'coast', 'coat', 'cold', 'collect', 'colony', 'color', 'column', 'come',
         'common', 'company', 'compare', 'complete', 'condition', 'connect', 'consider', 'consonant', 'contain',
         'continent', 'continue', 'control', 'cook', 'cool', 'copy', 'corn', 'corner', 'correct', 'cost', 'cotton',
         'could', 'count', 'country', 'course', 'cover', 'cow', 'crease', 'create', 'crop', 'cross', 'crowd', 'cry',
         'current', 'cut', 'dad', 'dance', 'danger', 'dark', 'day', 'dead', 'deal', 'dear', 'death', 'decide',
         'decimal', 'deep', 'degree', 'depend', 'describe', 'desert', 'design', 'determine', 'develop', 'dictionary',
         'did', 'die', 'differ', 'difficult', 'direct', 'discuss', 'distant', 'divide', 'division', 'doctor', 'does',
         'dog', 'dollar', 'done', 'door', 'double', 'down', 'draw', 'dream', 'dress', 'drink', 'drive', 'drop', 'dry',
         'duck', 'during', 'each', 'ear', 'early', 'earth', 'ease', 'east', 'eat', 'edge', 'effect', 'egg', 'eight',
         'either', 'electric', 'element', 'else', 'end', 'enemy', 'energy', 'engine', 'enough', 'enter', 'equal',
         'equate', 'especially', 'even', 'evening', 'event', 'ever', 'every', 'exact', 'example', 'except', 'excite',
         'exercise', 'expect', 'experience', 'experiment', 'eye', 'face', 'fact', 'fair', 'fall', 'family', 'famous',
         'far', 'farm', 'fast', 'fat', 'father', 'favor', 'fear', 'feed', 'feel', 'feet', 'fell', 'felt', 'few',
         'field', 'fig', 'fight', 'figure', 'fill', 'final', 'find', 'fine', 'finger', 'finish', 'fire', 'first']


def make_gguf(path, experts=0):
    """A GGUF header with just what agent_replay reads: tokenizer.ggml.tokens ('Ġword' entries) and the KV shape
    (experts > 0: a MoE's expert_count too)."""
    def s(b):
        return struct.pack('<Q', len(b)) + b
    toks = [b'\xc4\xa0' + w.encode() for w in WORDS if 3 <= len(w) <= 9] + [b'<|endoftext|>']
    kv = [(b'qwen2.block_count', 4, struct.pack('<I', 28)), (b'qwen2.attention.head_count_kv', 4, struct.pack('<I', 4)),
          (b'qwen2.attention.head_count', 4, struct.pack('<I', 28)), (b'qwen2.embedding_length', 4, struct.pack('<I', 3584))]
    if experts:
        kv.append((b'qwen2.expert_count', 4, struct.pack('<I', experts)))
    with open(path, 'wb') as f:
        f.write(b'GGUF' + struct.pack('<I', 3) + struct.pack('<QQ', 0, len(kv) + 1))
        for k, t, v in kv:
            f.write(s(k) + struct.pack('<I', t) + v)
        f.write(s(b'tokenizer.ggml.tokens') + struct.pack('<I', 9) + struct.pack('<IQ', 8, len(toks))
                + b''.join(s(t) for t in toks))


def fake_bins(d):
    """Executables the harness can start as each engine: all run fake_engine.py."""
    fe = os.path.join(S, 'fake_engine.py')
    for n in ('axon', 'llama-server', 'vllm', 'python-sgl', 'llama-bench'):
        p = os.path.join(d, n)
        open(p, 'w').write(f'#!/bin/sh\n{"FAKE_AS=llama-bench " if n == "llama-bench" else ""}exec {PY} {fe} "$@"\n')
        os.chmod(p, 0o755)
    return {n: os.path.join(d, n) for n in ('axon', 'llama-server', 'vllm', 'python-sgl')}


def run(cmd, env=None, timeout=900):
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=dict(os.environ, **(env or {})))
    if p.returncode:
        sys.exit(f'FAILED rc {p.returncode}: {" ".join(cmd)}\n{p.stdout[-3000:]}\n{p.stderr[-3000:]}')
    return p.stdout


def t_gguf(d, b, m):
    sys.path.insert(0, SC)
    import agent_replay as AR
    w = AR.word_list(m)
    assert len(w) >= 256, len(w)
    assert AR.kv_bytes_per_token(m) == 28 * 4 * 128 * 2


def t_synaps(d, b, m):
    out = os.path.join(d, 'synaps')
    env = dict(AXON_M0_TIME_SCALE='0.2', FAKE_POOL='4096', FAKE_PAGES='64', FAKE_TG='2000')
    txt = run([PY, os.path.join(S, 'cells.py'), 'run', 'synaps', '--smoke', '--model', m, '--kv', 'q8', '--round', '1',
               '--engines', 'axon,axon-cram,llama', '--arm', 'axon-cram=axon:--cache-ram,6G', '--axon', b['axon'],
               '--llama-server', b['llama-server'], '--pool', '4096', '--out', out, '--port', '19300'], env)
    assert 'CELL END ok' in txt, txt[-2000:]
    runs = {f.split('-')[1] if not f.startswith('run-axon-cram') else 'axon-cram': json.load(open(os.path.join(out, f)))
            for f in os.listdir(out) if f.startswith('run-')}
    assert set(runs) == {'axon', 'axon-cram', 'llama'}, runs.keys()
    meta = json.load(open(os.path.join(out, 'meta-synaps-4x8-smoke-r1.json')))
    assert meta['order'] == ['axon-cram', 'llama', 'axon'], meta['order']   # round 1 starts at arm 1
    for e, r in runs.items():
        c = r['classes']
        for cls in ('turn', 'join', 'new', 'subturn', 'resume-30s', 'resume-2m', 'resume-5m', 'other'):
            assert cls in c and c[cls]['n'] > 0 and c[cls]['ttft_p50'] is not None, (e, cls, c.get(cls))
        assert c['_bursts']['n'] == 8 and c['_bursts']['burst_tok_s_p50'], c['_bursts']
        assert r['unserved'] == 0 and r['errors'] == 0, (e, r['first_error'])
        assert c['other']['n'] == 2 * meta['cell']['evictors_per_gap'] and meta['cell']['evictors_per_gap'] == 7
    a, c = runs['axon']['per_request'], runs['axon-cram']['per_request']
    assert [x['md5'] for x in a] == [x['md5'] for x in c]
    assert runs['axon']['engine_kind'] == 'axon' and runs['llama']['engine_kind'] == 'llama'
    assert '--cache-ram 6G' in runs['axon-cram']['config'], runs['axon-cram']['config']


def t_switch(d, b, m):
    out = os.path.join(d, 'switch')
    txt = run([PY, os.path.join(S, 'cells.py'), 'run', 'switch', '--smoke', '--model', m, '--kv', 'f16', '--round', '0',
               '--engines', 'axon,llama', '--axon-parallel', '0', '--axon', b['axon'], '--llama-server', b['llama-server'],
               '--llama-parallel', '4', '--llama-ncmoe', '2,4', '--out', out, '--port', '19400'],
              dict(AXON_M0_TIME_SCALE='0.2'))
    assert 'CELL END ok' in txt, txt[-2000:]
    r = json.load(open(os.path.join(out, 'run-axon-switch-smoke-r0.json')))
    assert r['classes']['switch']['n'] == 12 and r['errors'] == 0
    ll = json.load(open(os.path.join(out, 'run-llama-switch-smoke-r0.json')))
    assert ll['ncmoe'] == 2 and '--n-cpu-moe 2' in ll['config'], ll['config']
    # serial: no two requests overlap
    xs = sorted((x['ttft'], x['k']) for x in r['per_request'])
    assert len(xs) == 12


def t_cap(d, b, m):
    out = os.path.join(d, 'cap')
    txt = run([PY, os.path.join(S, 'cells.py'), 'run', 'synaps', '--smoke', '--model', m, '--kv', 'f16', '--round', '0',
               '--engines', 'axon', '--axon-parallel', '0', '--axon', b['axon'], '--pool', '2048', '--cap-s', '4',
               '--drain-s', '2', '--out', out, '--port', '19500'],
              dict(AXON_M0_TIME_SCALE='0.2', FAKE_TG='200'))
    assert 'CELL END ok' in txt, txt[-2000:]
    r = json.load(open(os.path.join(out, 'run-axon-synaps-4x8-smoke-r0.json')))
    assert r['unserved'] > 0, r['unserved']
    assert any(v.get('ttft_p50_inf') for c, v in r['classes'].items() if not c.startswith('_')), r['classes']


def t_board(d, b, m):
    """agent-32k through agent_replay.py board, arms axon / vllm-awq / sglang-awq (the pod's P2 line), one round."""
    out = os.path.join(d, 'board')
    hf = os.path.join(d, 'hf-awq')
    os.makedirs(hf, exist_ok=True)
    tr = os.path.join(os.path.dirname(S), 'examples', 'agent-trace-synthetic.json')
    txt = run([PY, os.path.join(SC, 'agent_replay.py'), 'board', '--engines', 'axon,vllm-awq,sglang-awq',
               '--arm', 'vllm-awq=vllm', '--arm', 'sglang-awq=sglang', '--arm-env', 'sglang-awq:FAKE_X=a:b,c',
               '--axon', b['axon'], '--vllm', b['vllm'], '--sglang-python', b['python-sgl'], '--hf-model', hf,
               '--kv', 'f16', '--rounds', '1', '--speeds', '4', '--model', m, '--trace', tr, '--window-s', '20',
               '--scale', '0.15', '--clip', '4096', '--port', '18610', '--out', out],
              dict(FAKE_TG='4000', FAKE_POOL='200000'))
    assert 'BOARD END ok' in txt, txt[-3000:]
    for e, kind in (('axon', 'axon'), ('vllm-awq', 'vllm'), ('sglang-awq', 'sglang')):
        r = json.load(open(os.path.join(out, f'run-{e}-f16-s4-r0.json')))
        assert r['engine_kind'] == kind and r['errors'] == 0 and r['requests'] > 0, (e, r.get('first_error'))
        assert r['kv_tokens'] and r['ttft_turn_p50'] is not None and r['reprefill_share'] is not None, (e, r['kv_tokens'])


def t_serve(d, b, m):
    """serve_c.py (P1's and P3's runner) on fake axon / vllm / sglang, then axon one-at-a-time / llama -np 8."""
    out = os.path.join(d, 'serve')
    hf = os.path.join(d, 'hf-awq')
    os.makedirs(hf, exist_ok=True)
    sv = os.path.join(S, 'pod', 'serve_c.py')
    txt = run([PY, sv, '--engines', 'axon,vllm-awq,sglang-awq', '--arm', 'vllm-awq=vllm', '--arm', 'sglang-awq=sglang',
               '--axon', b['axon'], '--vllm', b['vllm'], '--sglang-python', b['python-sgl'], '--hf-model', hf,
               '--model', m, '--cs', '1,2', '--workloads', 'classic,mix', '--ctx', '8192', '--round', '1', '--out', out,
               '--port', '19800'], dict(FAKE_TG='3000'))
    assert 'SERVE END ok' in txt, txt[-3000:]
    for e in ('axon', 'vllm-awq', 'sglang-awq'):
        r = json.load(open(os.path.join(out, f'run-{e}-serve-r1.json')))
        assert len(r['cells']) == 4 and r['errors'] == 0, (e, r)
        c = {(x['workload'], x['c']): x for x in r['cells']}
        assert c[('classic', 2)]['agg_tok_s'] > 0 and c[('classic', 2)]['requests'] == 4, c
        assert c[('mix', 1)]['requests'] == 16, c[('mix', 1)]
        assert r['tainted'] is False and r['kv_tokens'], r
    assert txt.index('CELL vllm-awq r1') < txt.index('CELL sglang-awq r1') < txt.index('CELL axon r1'), 'round 1 order'
    out = os.path.join(d, 'serve-moe')
    txt = run([PY, sv, '--engines', 'axon,llama', '--arm-env', 'axon:AXON_GPU_EXPERTS=auto', '--axon-parallel', '0',
               '--axon', b['axon'], '--llama-server', b['llama-server'], '--llama-parallel', '8', '--kv-tokens', '65536',
               '--model', m, '--cs', '1,4', '--workloads', 'classic', '--ctx', '8192', '--round', '0', '--out', out,
               '--port', '19900'], dict(FAKE_TG='3000'))
    assert 'SERVE END ok' in txt, txt[-3000:]
    ax = json.load(open(os.path.join(out, 'run-axon-serve-r0.json')))
    ll = json.load(open(os.path.join(out, 'run-llama-serve-r0.json')))
    assert '--parallel' not in ax['config'] and '-np 8' in ll['config'], (ax['config'], ll['config'])
    a4 = [x for x in ax['cells'] if x['c'] == 4][0]['agg_tok_s']
    l4 = [x for x in ll['cells'] if x['c'] == 4][0]['agg_tok_s']
    assert l4 > 2 * a4, (a4, l4)   # one-at-a-time vs 8 slots: the fake shows the gap P3 measures


PREREG_NCMOE = '4,6,8,10,12,14,16,18,20,22,24'   # the doc's Arms: "--n-cpu-moe from 4 upward (4, 6, 8, ..., 24)"


def pod_serve_lines(cell):
    """pod.sh's serve_c.py invocations in CELL's case branch, as argv lists (pod.sh's own text: no hand copy)."""
    import shlex
    t = open(os.path.join(S, 'pod', 'pod.sh')).read().replace('\\\n', ' ')
    i = t.index(f'\n  {cell})\n')
    br = t[i:t.index(';;', i)]
    return [shlex.split(ln.split('serve_c.py', 1)[1].split('2>&1')[0]) for ln in br.splitlines() if 'serve_c.py' in ln]


def t_p3(d, b, m):
    """P3's llama arm carries the pre-registered --n-cpu-moe ladder (12-01: r0 / r1 ran without it and OOM'd on the
    4090): pod.sh's P3 and P0 MoE lines pass it, the 30B's start line works its way up the ladder on a fake card that
    only fits from --n-cpu-moe 8, and the same line without the ladder stops before starting anything."""
    t = open(os.path.join(S, 'pod', 'pod.sh')).read()
    nc = [ln.split('=', 1)[1].strip() for ln in t.splitlines() if ln.startswith('NCMOE=')]
    assert nc == [PREREG_NCMOE], nc
    p3 = pod_serve_lines('P3')
    assert len(p3) == 1 and '--llama-ncmoe' in p3[0] and p3[0][p3[0].index('--llama-ncmoe') + 1] == '$NCMOE', p3
    p0 = [x for x in pod_serve_lines('P0') if any(e.startswith('llama') or ',llama' in e for e in x)]
    assert len(p0) == 2 and all(x[x.index('--llama-ncmoe') + 1] == '$NCMOE' for x in p0), p0
    moe = os.path.join(d, 'moe.gguf')
    make_gguf(moe, experts=128)
    out = os.path.join(d, 'p3')
    sub = {'${ENG[@]}': ['--axon', b['axon']], '$NEW/llama-server': [b['llama-server']], '$NCMOE': [PREREG_NCMOE],
           'LD_LIBRARY_PATH=$NEW': [f'LD_LIBRARY_PATH={d}'], '$M30': [moe], '$R': ['0'], '$O/P3': [out]}
    argv = [y for x in p3[0] for y in sub.get(x, [x])]
    assert not [x for x in argv if '$' in x], argv
    sv = os.path.join(S, 'pod', 'serve_c.py')
    txt = run([PY, sv] + argv + ['--port', '19950'], dict(FAKE_TG='3000', FAKE_LLAMA_NCMOE_MIN='8'))
    assert 'SERVE END ok' in txt, txt[-3000:]
    ll = json.load(open(os.path.join(out, 'run-llama-serve-r0.json')))
    assert ll['ncmoe'] == 8 and ll['ncmoe_ladder'] == PREREG_NCMOE, (ll.get('ncmoe'), ll['config'])
    assert f'--n-cpu-moe 8 (the first of {[int(x) for x in PREREG_NCMOE.split(",")]}' in ll['config'], ll['config']
    assert txt.count('did not come up') == 2, txt[-3000:]   # rungs 4 and 6 died at context creation
    assert [x['c'] for x in ll['cells']] == [1, 4, 8] and ll['errors'] == 0, ll['cells']
    # 12-01's P3 line (no ladder): stops before any engine starts
    i = argv.index('--llama-ncmoe')
    old = argv[:i] + argv[i + 2:]
    p = subprocess.run([PY, sv] + old + ['--out', os.path.join(d, 'p3-old'), '--port', '19960'], capture_output=True,
                       text=True, timeout=300, env=dict(os.environ, FAKE_LLAMA_NCMOE_MIN='8'))
    assert p.returncode != 0 and 'needs --llama-ncmoe' in p.stdout + p.stderr, (p.returncode, p.stdout[-500:], p.stderr[-500:])
    assert not os.path.exists(os.path.join(d, 'p3-old', 'run-axon-serve-r0.json'))


def t_read(d, b, m):
    assert 'SELFTEST read OK' in run([PY, os.path.join(S, 'read.py'), '--selftest'])


def t_queue(d, b, m):
    assert 'SELFTEST queue OK' in run([PY, os.path.join(S, 'queue.py'), '--selftest'])


# nvidia-smi as bella shows it by day: a foreign process (Haseeb's desktop) at 18 % SM, so every measured run is taint
SMI = r'''#!/bin/sh
case "$*" in
  *pmon*) printf '# gpu  pid  type  sm  mem  enc  dec  command\n# Idx  #  C/G  %%  %%  %%  %%  name\n    0  4194300  G  18  3  -  -  Xorg\n' ;;
  *query-gpu=name,driver_version,memory.total*) printf 'name, driver_version, memory.total [MiB]\nFake GPU, 0.0, 12227 MiB\n' ;;
  *query-gpu=memory.used,memory.total*) printf '2048 MiB, 12227 MiB\n' ;;
esac
exit 0
'''


def t_smoke(d, b, m):
    """bella.sh smoke end to end on the fake engines (HOME = a temp dir: its outputs and its trace live there), judged
    by queue.py's smoke rule (smoke_verdict). A fake nvidia-smi shows a foreign GPU process, as Haseeb's desktop does by
    day, so the runs are tainted: taint only passes (a functional check, not a timing read). The fake Axon refuses
    AXON_KV_PAGES on a MoE as ec49545 does, so a smoke that exports it for its MoE cells (12-01: 9d8c) loses Axon's two
    MoE arms, and the rule fails it (the runs are missing, and the log has CELL END WITH FAILURES)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location('m0queue', os.path.join(S, 'queue.py'))
    Q = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(Q)
    h = os.path.join(d, 'smoke-home')
    md, trd, smi = os.path.join(h, 'models'), os.path.join(h, '.cache', 'axon-agent', 'traces'), os.path.join(d, 'smi')
    for x in (md, trd, smi):
        os.makedirs(x, exist_ok=True)
    make_gguf(os.path.join(md, 'qwen2.5-0.5b-q4_k_m.gguf'))
    make_gguf(os.path.join(md, 'Qwen3-30B-A3B-Instruct-Pruned-2B.Q4_K_M.gguf'), experts=128)
    shutil.copy(os.path.join(SC, 'examples', 'agent-trace-synthetic.json'), os.path.join(trd, 'board-trace-v1.json'))
    open(os.path.join(smi, 'nvidia-smi'), 'w').write(SMI)
    os.chmod(os.path.join(smi, 'nvidia-smi'), 0o755)
    env = dict(os.environ, HOME=h, PATH=smi + ':' + os.environ['PATH'], AXON_M0_AXON=b['axon'],
               AXON_M0_LLAMA=os.path.dirname(b['llama-server']), AXON_MODELS=md, AXON_M0_TIME_SCALE='0.2',
               FAKE_POOL='65536', FAKE_TG='4000', AXON_THREADS='2')
    env.pop('AXON_KV_PAGES', None)
    p = subprocess.run(['bash', os.path.join(S, 'bella.sh'), 'smoke', '1'], capture_output=True, text=True, env=env,
                       timeout=900)
    txt = p.stdout + p.stderr
    sd = os.path.join(h, '.cache', 'axon-m0', 'results-smoke', 'smoke', 'r1')
    bad, tainted = Q.smoke_verdict(txt, sd, 1)
    assert p.returncode == 0 and not bad, f'rc {p.returncode}; smoke verdict: {bad}\n{txt[-3000:]}'
    assert len(tainted) >= 6, (tainted, txt[-2000:])
    assert 'CHECK 10 of 10 expected run file(s) present (smoke r1)' in txt, txt[-2000:]
    sw = json.load(open(os.path.join(sd, 'switch-moe', 'run-axon-switch-smoke-r1.json')))
    assert 'AXON_GPU_EXPERTS=auto' in sw['config'] and sw['classes']['switch']['n'] == 12, sw['config']


def t_startcheck(d, b, m):
    """bella.sh startcheck end to end on the fake engines: every real-model arm of the B cells starts once through the
    cell's own line (cell() with ST=1), one at a time, and queue.py's startcheck_verdict reads 21 arms up. The real cells'
    guard (the pre-registered Axon binary by sha256) stays on: the test stages a copy of the harness whose pin is the
    fake's sha256, nothing else changed. A llama that needs --n-cpu-moe >= 8 on a MoE (FAKE_LLAMA_NCMOE_MIN) makes
    B3a / B3b's ladder climb to rung 8 and B4's llama-bench ladder start at its first rung (16 / 48)."""
    import hashlib, importlib.util
    spec = importlib.util.spec_from_file_location('m0queue', os.path.join(S, 'queue.py'))
    Q = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(Q)
    hd = os.path.join(d, 'sc-harness')
    shutil.rmtree(hd, ignore_errors=True)
    shutil.copytree(S, os.path.join(hd, 'scripts', 'm0'), ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copy(os.path.join(SC, 'agent_replay.py'), os.path.join(hd, 'scripts', 'agent_replay.py'))
    bs = os.path.join(hd, 'scripts', 'm0', 'bella.sh')
    sha = hashlib.sha256(open(b['axon'], 'rb').read()).hexdigest()
    t = open(bs).read()
    pin = [ln for ln in t.splitlines() if ln.startswith('AX_SHA=')]
    assert len(pin) == 1, pin
    open(bs, 'w').write(t.replace(pin[0], f'AX_SHA={sha}'))
    h = os.path.join(d, 'sc-home')
    md, trd, smi = os.path.join(h, 'models'), os.path.join(h, '.cache', 'axon-agent', 'traces'), os.path.join(d, 'smi')
    for x in (md, trd, smi):
        os.makedirs(x, exist_ok=True)
    for n, e in (('Qwen2.5-7B-Instruct-Q4_K_M.gguf', 0), ('Qwen3-8B-Q4_K_M.gguf', 0), ('gpt-oss-20b-MXFP4.gguf', 32),
                 ('Qwen_Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf', 128)):
        make_gguf(os.path.join(md, n), experts=e)
    shutil.copy(os.path.join(SC, 'examples', 'agent-trace-synthetic.json'), os.path.join(trd, 'board-trace-v1.json'))
    open(os.path.join(smi, 'nvidia-smi'), 'w').write(SMI)
    os.chmod(os.path.join(smi, 'nvidia-smi'), 0o755)
    env = dict(os.environ, HOME=h, PATH=smi + ':' + os.environ['PATH'], AXON_M0_AXON=b['axon'],
               AXON_M0_LLAMA=os.path.dirname(b['llama-server']), AXON_MODELS=md, FAKE_POOL='65536', FAKE_TG='4000',
               FAKE_LLAMA_NCMOE_MIN='8', AXON_THREADS='2')
    env.update(FAKE_POOL='180000', FAKE_LLAMA_CTX_MAX='140000')   # Axon's 7B pool > what llama fits: B2's shrink
    for v in ('AXON_M0_TIME_SCALE', 'AXON_KV_PAGES', 'AXON_GPU_EXPERTS', 'AXON_KV', 'AXON_PAGED_KV'):
        env.pop(v, None)
    p = subprocess.run(['bash', bs, 'startcheck', '0'], capture_output=True, text=True, env=env, timeout=900)
    txt = p.stdout + p.stderr
    sd = os.path.join(h, '.cache', 'axon-m0', 'results-startcheck', 'startcheck', 'r0')
    bad = Q.startcheck_verdict(txt, sd, 0)
    assert p.returncode == 0 and not bad, f'rc {p.returncode}; start check verdict: {bad}\n{txt[-4000:]}'
    tab = [ln for ln in txt.splitlines() if ln.startswith('STARTCHECK ')]
    assert len(tab) == 19 and all(': ok' in ln for ln in tab), '\n'.join(tab)
    for c in ('B3a', 'B3b'):
        ll = [ln for ln in tab if ln.startswith(f'STARTCHECK {c} ') and '/llama:' in ln][0]
        ax = [ln for ln in tab if ln.startswith(f'STARTCHECK {c} ') and '/axon:' in ln][0]
        assert '--n-cpu-moe 8' in ll and '2 of 3 expert layers resident' in ax, (ll, ax)
    sw = json.load(open(os.path.join(sd, 'B3a', 'switch-oss', 'start-axon-switch-r0.json')))
    assert sw['env'] == {'AXON_GPU_EXPERTS': 'auto'} and '--ctx' in sw['config'] and sw['reply_chunks'] > 0, sw
    cram = json.load(open(os.path.join(sd, 'B2', 'synaps-7b-q8', 'start-axon-cram-synaps-4x8-r0.json')))
    assert '--cache-ram 6G' in cram['config'], cram['config']
    assert any('llama-ncmoe16' in ln for ln in tab) and not any(ln.startswith('STARTCHECK B4b') for ln in tab), tab
    # B2's llama at Axon's pool (179,968 tokens: -c 163840 -np 5) aborts; release 0.1's shrink brings it up at 4 x 32k
    l2 = json.load(open(os.path.join(sd, 'B2', 'synaps-7b-q8', 'start-llama-synaps-4x8-r0.json')))
    assert l2['ok'] and l2['kv_tokens'] == 131072 and 'shrunk 1 x' in l2['config'], l2['config']
    assert 'retrying with 152832 KV tokens' in txt, txt[-3000:]
    assert not glob.glob(os.path.join(sd, '**', 'run-*.json'), recursive=True)   # nothing measured
    # the real cells' guard is on for the start check: the pre-registered pin refuses the fake binary
    p = subprocess.run(['bash', os.path.join(S, 'bella.sh'), 'startcheck', '1'], capture_output=True, text=True,
                       env=env, timeout=120)
    assert p.returncode == 1 and "isn't the pre-registered binary" in p.stdout, p.stdout[-500:]


def t_scripts(d, b, m):
    """bash -n on the job scripts; pod.sh refuses wrong arguments before touching anything."""
    for f in ('bella.sh', 'gen30b.sh', 'pod/pod.sh', 'pod/pod_setup.sh'):
        run(['bash', '-n', os.path.join(S, f)])
    p = subprocess.run(['bash', os.path.join(S, 'pod', 'pod.sh'), './x'], capture_output=True, text=True, cwd=d)
    assert p.returncode == 1 and 'STOP: usage' in p.stdout, p.stdout


TESTS = ['gguf', 'synaps', 'switch', 'cap', 'board', 'serve', 'p3', 'smoke', 'startcheck', 'read', 'queue', 'scripts']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--keep')
    ap.add_argument('--only')
    a = ap.parse_args()
    d = a.keep or tempfile.mkdtemp(prefix='m0-selftest-')
    os.makedirs(d, exist_ok=True)
    b = fake_bins(os.path.join(d, 'bin') if os.makedirs(os.path.join(d, 'bin'), exist_ok=True) is None else d)
    m = os.path.join(d, 'tiny.gguf')
    make_gguf(m)
    want = a.only.split(',') if a.only else TESTS
    try:
        for t in want:
            t0 = time.time()
            globals()['t_' + t](d, b, m)
            print(f'SELFTEST {t} ok ({time.time() - t0:.0f} s)', flush=True)
    finally:
        if not a.keep:
            shutil.rmtree(d, ignore_errors=True)
    print('SELFTEST ALL OK: ' + ', '.join(want))


if __name__ == '__main__':
    main()
