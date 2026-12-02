#!/usr/bin/env python3
"""queue.py: M0's driver, one cell round per job (docs/log/2026-12-01-m0-baseline-board.md; release 0.1's queue.py
pattern: scripts/release/boards/queue.py, whose payload path it reuses).

    queue.py bella [--resume] [--dry]    the bella lane: smoke (a normal job, small models), then the timing cells
    queue.py pod [--resume] [--dry]      the 4090 lane: book one pod, P0 (setup + smoke), then the real cells
    queue.py status                      every cell's rounds (read.py state) and the pod spend so far
    queue.py --selftest                  the lanes' decisions on a fake axon-run (no GPU, no job, no pod)

Run on bella from a clean checkout of the PR's commit, detached:
    setsid nohup python3 scripts/m0/queue.py bella > ~/.cache/axon-m0/bella.log 2>&1 &
    setsid nohup python3 scripts/m0/queue.py pod   > ~/.cache/axon-m0/pod.log 2>&1 &

Each lane stages the harness once (`git archive` of the commit: scripts/agent_replay.py, scripts/m0,
scripts/release/boards/payload.py, scripts/examples/m0-*) and runs the cells in the pre-registered order, one job at
a time. After each job it reads the round's state (read.py): 'counted', 'taint' (every faulty run has taint as its
only fault, or Haseeb used bella during it: axon-run's OWNER_ACTIVE) or 'lost' (any other fault). A cell gets rounds
until `wanted` rounds have run that weren't taint-only, at most 2 x wanted jobs. A rerun depends on taint only.
A job with rc != 0 (a STOP, the bound, an OOM, a kill) stops its lane: nothing is retried blind.

bella: the smoke is a normal axon-run job (no --timing: small models, minutes), one per harness (smoke-rN, like P0).
It is a functional check, not a timing read (12-01): it passes on rc 0, 'M0 JOB END ok', no failure line in its log
(smoke_verdict) and every expected run present (read.SMOKE) with no fault but taint, which is logged (Haseeb's
desktop keeps bella's GPU busy by day). Any other fault, a missing run included, stops the lane. Then the start check
(12-01, one per harness, a normal job): bella.sh startcheck starts every real-model engine arm of the B cells with
the cell's own command line (--start-only), one short request, its placement recorded; any arm that doesn't come up
stops the lane (startcheck_verdict). Every real cell is `--timing bella`: axon-run starts it only inside
the owner-asleep window (case, 12-01). The lane submits no timing job until the window exists in axon-run
(`axon-run window` answers), or ~/.cache/axon-m0/GO-BELLA exists (the foreman's override; it never bypasses
axon-run's own gate).
pod: `axon-pods up 4090 --hours 5 --disk 90 --models (the four GGUFs)` right after P0 is submitted (so the timing
autoscaler's 50-GB pod is never needed); P0 must print SMOKE PASSED; every later job gets AXON_M0_SMOKE_OK. Spend
is logged to ~/.cache/axon-m0/pod-spend.log after every job; no pod job is submitted once M0's pods have spent
$5.50. At the end the lane downs its pod if no job is on it.
"""
import glob, hashlib, json, os, re, shutil, subprocess, sys, tarfile, tempfile, time

S = os.path.dirname(os.path.abspath(__file__))
W = os.path.dirname(os.path.dirname(S))
sys.path.insert(0, S)
sys.path.insert(0, os.path.join(W, 'scripts', 'release', 'boards'))
import payload  # noqa: E402
import read  # noqa: E402

M0 = os.path.expanduser('~/.cache/axon-m0')
AXON = os.path.join(M0, 'bin', 'axon-ec49545')
AX_SHA = '20c10fb46379d131feacd748c321775b66fce6e4f625b207751780e6f274a4fb'
TRACE = os.path.expanduser('~/.cache/axon-agent/traces/board-trace-v1.json')
HARNESS = ['scripts/agent_replay.py', 'scripts/m0', 'scripts/release/boards/payload.py', 'scripts/examples/m0-switch.json',
           'scripts/examples/m0-synaps-4x8.json']
RUN_LOGS = os.path.expanduser('~/.cache/axon-run/logs')
TAG = 'm0-board'
BUDGET_STOP = 5.50
POD_HOURS, POD_DISK = 5, 90
G7, G8, OSS, G30 = ('Qwen2.5-7B-Instruct-Q4_K_M.gguf', 'Qwen3-8B-Q4_K_M.gguf', 'gpt-oss-20b-MXFP4.gguf',
                    'Qwen_Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf')
G05, GMOE = 'qwen2.5-0.5b-q4_k_m.gguf', 'Qwen3-30B-A3B-Instruct-Pruned-2B.Q4_K_M.gguf'
POD_MODELS = [G05, GMOE, G7, G30]
# cell: (wanted rounds, --max-min, --ram MB, --ws MB, models)
JOB = {
    'B4a': (1, 60, 4000, 18700, [G30]), 'B4b': (1, 75, 6000, 18700, [G30]),
    'B3a': (3, 90, 8000, 13000, [OSS]), 'B3b': (2, 100, 8000, 13000, [OSS]),
    'B2': (3, 100, 8000, 4800, [G7]), 'B1': (3, 130, 8000, 4800, [G7]), 'B1x': (3, 130, 8000, 4800, [G7, G8]),
    'P1': (2, 60, 16000, 5000, [G7]), 'P3': (2, 45, 16000, 18700, [G30]), 'P2': (2, 120, 16000, 5000, [G7]),
    'P0': (1, 75, 16000, 18700, POD_MODELS),   # its smoke starts llama-server on the 30B through the ladder (12-01)
    # bella's start check (12-01): every real-model engine arm of the B cells, one at a time, a normal job. Its claims
    # are the cells' largest: B2 / B3's RAM, the 30B's working set, bella's whole GPU (--vram 11000, as every cell)
    'startcheck': (1, 75, 8000, 18700, [OSS, G30, G7, G8]),
}
# B4b is NOT RUN (read.NOT_RUN, 12-01's start check): the pre-registration runs it "only if it can be placed", and it can't be
BELLA_ORDER = ['B4a', 'B3a', 'B2', 'B3a', 'B2', 'B3a', 'B2', 'B3b', 'B3b', 'B1', 'B1', 'B1', 'B1x', 'B1x', 'B1x']
POD_ORDER = ['P1', 'P1', 'P3', 'P3', 'P2', 'P2']


class Stop(Exception):
    pass


def say_to(f):
    def say(msg):
        line = f'{time.strftime("%F %T")} {msg}'
        print(line, flush=True)
        if f:
            with open(f, 'a') as fh:
                fh.write(line + '\n')
    return say


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def harness_tar():
    st = subprocess.run(['git', '-C', W, 'status', '--porcelain', '--'] + HARNESS, capture_output=True, text=True)
    if st.returncode or st.stdout.strip():
        raise Stop(f'uncommitted changes in the harness: {st.stdout.strip()[:300]}')
    t = subprocess.run(['git', '-C', W, 'archive', '--format=tar', 'HEAD', '--'] + HARNESS, capture_output=True)
    if t.returncode:
        raise Stop(f'git archive: {t.stderr.decode()[:200]}')
    commit = subprocess.run(['git', '-C', W, 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    return t.stdout, hashlib.sha256(t.stdout).hexdigest(), commit


def stage(say, lane):
    """bella: the harness unpacked at M0/h-<sha12> (the jobs' cwd). pod: + the staged inputs pod.sh takes."""
    tar, hs, commit = harness_tar()
    d = os.path.join(M0, f'h-{hs[:12]}')
    if not os.path.exists(os.path.join(d, '.done')):
        if sha256_file(AXON) != AX_SHA:
            raise Stop(f'{AXON} is not the pre-registered binary')
        tmp = d + f'.tmp{os.getpid()}'
        shutil.rmtree(tmp, ignore_errors=True)
        os.makedirs(os.path.join(tmp, 'pod'))
        with tarfile.open(fileobj=__import__('io').BytesIO(tar)) as t:
            t.extractall(tmp, filter='data')
        open(os.path.join(tmp, 'pod', 'harness.tar'), 'wb').write(tar)
        shutil.copy(os.path.join(tmp, 'scripts', 'm0', 'pod', 'pod.sh'), os.path.join(tmp, 'pod', 'pod.sh'))
        os.chmod(os.path.join(tmp, 'pod', 'pod.sh'), 0o755)
        for src, n in ((AXON, 'axon'), (TRACE, 'board-trace-v1.json')):
            subprocess.run(['cp', '--reflink=auto', '-p', src, os.path.join(tmp, 'pod', n)], check=True)
        with open(os.path.join(tmp, 'pod', 'SHA256SUMS'), 'w') as f:
            for n in ('axon', 'board-trace-v1.json', 'harness.tar'):
                f.write(f'{sha256_file(os.path.join(tmp, "pod", n))}  {n}\n')
        open(os.path.join(tmp, '.done'), 'w').write(commit + '\n')
        os.rename(tmp, d)
        say(f'staged {d} (harness {hs[:16]}, commit {commit[:12]})')
    return dict(dir=d, harness=hs, commit=commit)


class AxonRun:
    """Submit / wait / collect through axon-run (bella) and axon-podjob (pod). Jobs already in the lane's
    jobs.jsonl are waited for, never submitted again (--resume)."""
    WAITING = ('queued', 'running', 'paused', 'starting', 'placed')

    def __init__(self, lane, say, st, dry=False, poll=30):
        self.lane, self.say, self.st, self.dry, self.poll = lane, say, st, dry, poll
        self.bin = shutil.which('axon-run') or os.path.expanduser('~/.local/bin/axon-run')
        self.podjob = shutil.which('axon-podjob') or os.path.expanduser('~/.local/bin/axon-podjob')
        self.jobs_f = os.path.join(M0, f'jobs-{lane}.jsonl')
        self.state = {}
        if os.path.exists(self.jobs_f):
            for ln in open(self.jobs_f):
                x = json.loads(ln)
                self.state[x['key']] = x

    def record(self, key, **kw):
        x = dict(self.state.get(key, {}), key=key, **kw)
        self.state[key] = x
        with open(self.jobs_f, 'a') as f:
            f.write(json.dumps(x) + '\n')
        return x

    def submit(self, key, cell, rnd, env, on=None):
        wanted, mm, ram, ws, models = JOB.get(cell, (1, 90, 6000, 2000, [G05, GMOE]))   # the smoke: ~45 min
        name = f'm0-{cell}-r{rnd}-{self.st["commit"][:7]}'
        if self.lane == 'bella':
            timing = [] if cell in ('smoke', 'startcheck') else ['--timing', 'bella']   # functional checks: normal jobs
            cmd = [self.bin, '--detach', *timing, '--vram', '11000', '--ram', str(ram), '--ws', str(ws), '--models',
                   ','.join(models), '--max-min', str(mm), '--name', name, '--tag', TAG, '--expect', 'M0 JOB END ok',
                   '--', os.path.join(self.st['dir'], 'scripts', 'm0', 'bella.sh'), cell, str(rnd)]
            cwd = self.st['dir']
        else:
            sd = os.path.join(self.st['dir'], 'pod')
            models = POD_MODELS if cell == 'P0' else models
            cmd = [self.podjob, '--detach', '--timing', '4090', *(['--on', on] if on else []), '--vram', '20000',
                   '--ram', str(ram), '--ws', str(ws),
                   '--models', ','.join(models), '--max-min', str(mm if cell != 'P0' else 75), '--name', name,
                   '--expect', 'POD END rc 0', '--', os.path.join(sd, 'pod.sh')] + \
                [os.path.join(sd, n) for n in ('axon', 'board-trace-v1.json', 'harness.tar', 'SHA256SUMS')] + [cell, str(rnd)]
            cwd = M0
        env = dict(os.environ, AXON_M0_HARNESS=self.st['harness'], AXON_M0_HARNESS_COMMIT=self.st['commit'], **env)
        if self.dry:
            self.say(f'DRY submit {name}: {" ".join(cmd)}')
            return None
        p = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=300)
        m = re.search(r'job (\d{4}-\d{6}-[0-9a-f]{4})', p.stdout + p.stderr)
        if not m:
            raise Stop(f'submit {name}: rc {p.returncode}: {(p.stdout + p.stderr)[-500:]}')
        jid = m.group(1)
        self.record(key, id=jid, name=name, cell=cell, round=rnd, harness=self.st['harness'], at=time.strftime('%F %T'))
        self.say(f'submitted {name}: {jid}')
        return jid

    def wait(self, jid):
        bad_since = None
        while True:
            d = None
            try:
                p = subprocess.run([self.bin, 'status', jid], capture_output=True, text=True, timeout=180)
                t = p.stdout
                i = t.find('--- log tail')
                d = json.loads(t[:i] if i >= 0 else t)
            except (subprocess.SubprocessError, ValueError, OSError):
                d = None
            if d is None:
                bad_since = bad_since or time.time()
                if time.time() - bad_since > 3600:
                    raise Stop(f'axon-run status {jid}: unreadable for an hour')
            else:
                bad_since = None
                if d.get('rc') is not None and d.get('state') not in self.WAITING:
                    return dict(id=jid, rc=d['rc'], tainted=d.get('tainted'), state=d.get('state'), host=d.get('host'),
                                pod=d.get('pod'), why=d.get('taint_why') or d.get('why'))
            time.sleep(self.poll)

    def log_text(self, jid):
        lp = os.path.join(RUN_LOGS, jid + '.log')
        return open(lp, errors='replace').read() if os.path.exists(lp) else ''

    def collect_pod(self, key, j, text):
        jd = os.path.join(M0, 'results', 'pod', 'jobs', key)
        if os.path.exists(os.path.join(jd, '.merged')):
            return
        try:
            data, _ = payload.extract(text)
        except ValueError as e:
            self.say(f'{key}: job {j["id"]} rc {j["rc"]}: no outputs in its log ({e})')
            return
        shutil.rmtree(jd, ignore_errors=True)
        payload.unpack(data, jd)
        payload.merge(os.path.join(jd, 'out'), os.path.join(M0, 'results', 'pod'))
        open(os.path.join(jd, '.merged'), 'w').write(json.dumps(j) + '\n')
        self.say(f'{key}: job {j["id"]} on {j.get("host")} (pod {j.get("pod")}): outputs merged')

    def run(self, key, cell, rnd, env=None):
        x = self.state.get(key)
        jid = x['id'] if x and x.get('id') else self.submit(key, cell, rnd, env or {}, getattr(self, 'on', None))
        if jid is None:
            return dict(id=None, rc=0, tainted=False, owner_active=False, text='')
        j = self.wait(jid)
        text = self.log_text(jid)
        j['owner_active'] = 'OWNER_ACTIVE' in text
        if self.lane == 'pod':
            self.collect_pod(key, j, text)
        self.record(key, id=jid, cell=cell, round=rnd, rc=j['rc'], tainted=j['tainted'], owner_active=j['owner_active'],
                    host=j.get('host'), pod=j.get('pod'), done=time.strftime('%F %T'))
        j['text'] = text
        return j


def window_live(ar):
    """case's owner-asleep gate is in axon-run (`axon-run window` answers), or the foreman's override exists."""
    if os.path.exists(os.path.join(M0, 'GO-BELLA')):
        return 'override file GO-BELLA'
    try:
        p = subprocess.run([ar.bin, 'window'], capture_output=True, text=True, timeout=120)
    except (subprocess.SubprocessError, OSError):
        return None
    t = p.stdout + p.stderr
    if p.returncode == 0 and re.search(r'ASLEEP|AWAKE|OUTSIDE HOURS', t):
        return 'axon-run window: ' + t.strip().splitlines()[0][:120]
    return None


def round_state(cell, rnd, job, smoke=False):
    """read.py's state, plus axon-run's OWNER_ACTIVE (Haseeb used bella during the run): taint."""
    res = os.path.join(M0, 'results-smoke' if smoke else 'results')
    st, f = read.round_state(cell, rnd, res, os.path.join(M0, 'results', 'pod'), job)
    if job and job.get('owner_active'):
        st = 'taint' if st in ('counted', 'taint') else st + '; OWNER_ACTIVE'
    return st


class Lane:
    def __init__(self, lane, say, ar, env=None):
        self.lane, self.say, self.ar, self.env = lane, say, ar, env or {}
        self.used = {}      # cell -> jobs used
        self.done = {}      # cell -> rounds that weren't taint-only
        self.next = {}      # cell -> next round number

    def one(self, cell):
        """One more round of cell, if it still needs one. False: nothing to do."""
        wanted = JOB[cell][0]
        if self.done.get(cell, 0) >= wanted or self.used.get(cell, 0) >= 2 * wanted:
            return False
        r = self.next.get(cell, 0)
        while (cell, r) in read.VOID:   # a harness bug's round: never rerun, never counted; the next number replaces it
            self.say(f'{cell} r{r}: void, not counted ({read.VOID[(cell, r)][:90]}...)')
            r += 1
        key = f'{cell}-r{r}'
        j = self.ar.run(key, cell, r, self.env)
        self.used[cell] = self.used.get(cell, 0) + 1
        self.next[cell] = r + 1
        if j['rc'] != 0:
            raise Stop(f'{cell} r{r}: job {j["id"]} rc {j["rc"]} ({j.get("state")}): the lane stops')
        st = 'counted' if self.ar.dry else round_state(cell, r, j)
        if st != 'taint':
            self.done[cell] = self.done.get(cell, 0) + 1
        self.say(f'{cell} r{r}: {st} (job {j["id"]}; {self.done.get(cell, 0)}/{wanted} rounds, '
                 f'{self.used[cell]}/{2 * wanted} jobs)')
        return True

    def cells(self, order, before=None):
        for c in order:
            if before:
                before(c)
            self.one(c)
        for c in dict.fromkeys(order):   # taint replacements, in the same cell order
            while True:
                if before:
                    before(c)
                if not self.one(c):
                    break


def notify(say, txt):
    n = shutil.which('axon-notify') or os.path.expanduser('~/.local/bin/axon-notify')
    try:
        p = subprocess.run([n, '--session', os.environ.get('AXON_FOREMAN') or 'axon', '--source', 'axon-gates',
                            '--severity', 'high', txt[:3800]], capture_output=True, text=True, timeout=180)
        say(f'notify rc {p.returncode}')
    except (subprocess.SubprocessError, OSError) as e:
        say(f'notify failed: {e}')


# --------------------------------------------------------------------------------------------- pod spend


def pods_ls():
    p = subprocess.run(['axon-pods', 'ls'], capture_output=True, text=True, timeout=120)
    return p.stdout


def spend_of(ls_text, pods):
    """Total spend of the pod ids in `axon-pods ls` output (alias, id, gpu, $/h, uptime, $ spend, ...)."""
    tot = 0.0
    for pid in pods:
        m = re.search(rf'^\S+\s+{re.escape(pid)}\s.*?\$\s*([0-9]+\.[0-9]+)', ls_text, re.M)
        if m:
            tot += float(m.group(1))
    return tot


def pod_spend(say, pods):
    """M0's pods (their ids in M0/pods.txt) -> total spend so far, logged to M0/pod-spend.log."""
    t = pods_ls()
    tot = spend_of(t, pods)
    with open(os.path.join(M0, 'pod-spend.log'), 'a') as f:
        f.write(f'{time.strftime("%F %T")} M0 pods {",".join(pods) or "none"}: ${tot:.2f}\n')
        f.write(''.join('    ' + ln + '\n' for ln in t.splitlines() if any(x in ln for x in pods)))
    say(f'pod spend (M0 pods {",".join(pods) or "none"}): ${tot:.2f}')
    return tot


def created_pods(out):
    """[(alias, id)] of every pod `axon-pods up` created (a re-roll creates more than one; each one costs)."""
    return re.findall(r'created (pod\d+) ([a-z0-9]{8,})\b', out)


def live_4090(ls_text):
    """[(alias, id)] of the 4090 pods `axon-pods ls` shows that haven't ended."""
    out = []
    for ln in ls_text.splitlines():
        f = ln.split()
        if len(f) > 3 and 'RTX 4090' in ln and re.match(r'pod\d+$', f[0]) and \
                not re.search(r'\b(TERMINATED|ENDED|EXITED|DEAD)\b', ln):
            out.append((f[0], f[1]))
    return out


def book_pod(say, dry, on_created=None):
    """`axon-pods up 4090 --hours 5 --disk 90 --models (the four GGUFs)`, streamed: on_created(alias) runs as soon as
    the pod exists (P0's submit: axon-run sees a live 4090 and books none of its own). Returns the last created
    (alias, id): a re-roll creates more than one, and every one is recorded (they all cost)."""
    cmd = ['axon-pods', 'up', '4090', '--hours', str(POD_HOURS), '--disk', str(POD_DISK), '--models', ','.join(POD_MODELS)]
    if dry:
        say('DRY ' + ' '.join(cmd))
        if on_created:
            on_created('pod-dry')
        return ('pod-dry', 'dry')
    logf = os.path.join(M0, f'pod-up-{time.strftime("%m%d-%H%M%S")}.log')
    made, out = [], []
    with open(logf, 'w') as lf:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for ln in p.stdout:
            lf.write(ln); lf.flush(); out.append(ln)
            for alias, pid in created_pods(ln):
                made.append((alias, pid))
                with open(os.path.join(M0, 'pods.txt'), 'a') as f:
                    f.write(f'{pid} {alias}\n')
                say(f'pod created: {alias} {pid}')
                if on_created and len(made) == 1:
                    on_created(alias)
        rc = p.wait()
    if rc or not made:
        raise Stop(f'axon-pods up: rc {rc}, created {made}: {"".join(out)[-500:]}')
    say(f'booked {made[-1][0]} {made[-1][1]} ({len(made)} created): {POD_HOURS} h reservation, {POD_DISK} GB, '
        f'models {",".join(POD_MODELS)} (log {logf})')
    return made[-1]


def m0_pods():
    f = os.path.join(M0, 'pods.txt')
    return [ln.split()[0] for ln in open(f) if ln.strip()] if os.path.exists(f) else []   # pod ids


# --------------------------------------------------------------------------------------------- lanes


def lane_bella(say, resume, dry):
    st = stage(say, 'bella')
    ar = AxonRun('bella', say, st, dry)
    L = Lane('bella', say, ar)
    key, rnd = smoke_key(ar.state, st['harness'], 'smoke')
    j = ar.run(key, 'smoke', rnd)
    if not dry:
        if j['rc'] != 0:
            raise Stop(f'bella smoke {key}: job {j["id"]} rc {j["rc"]}')
        bad, tainted = smoke_verdict(j.get('text', ''), os.path.join(M0, 'results-smoke', 'smoke', f'r{rnd}'), rnd)
        if tainted:
            say(f'bella smoke {key}: taint only (a functional check, not a timing read) in {len(tainted)} run(s): '
                + ', '.join(tainted))
        if bad:
            raise Stop(f'bella smoke {key} (job {j["id"]}): ' + ' | '.join(bad[:8]))
    say(f'bella smoke passed ({key}, job {j["id"]}); harness {st["harness"][:16]}')
    key, rnd = smoke_key(ar.state, st['harness'], 'startcheck')
    j = ar.run(key, 'startcheck', rnd)
    if not dry:
        if j['rc'] != 0:
            raise Stop(f'bella start check {key}: job {j["id"]} rc {j["rc"]}')
        d = os.path.join(M0, 'results-startcheck', 'startcheck', f'r{rnd}')
        for ln in read.startcheck_table(d, rnd):
            say(ln)
        bad = startcheck_verdict(j.get('text', ''), d, rnd)
        if bad:
            raise Stop(f'bella start check {key} (job {j["id"]}): ' + ' | '.join(bad[:8]))
    say(f'bella start check passed ({key}, job {j["id"]}): every real-model arm came up')
    t0 = time.time()
    while not dry:
        w = window_live(ar)
        if w:
            say(f'owner window: {w}')
            break
        if time.time() - t0 > 7 * 86400:
            raise Stop('no owner-asleep window in axon-run after 7 days')
        time.sleep(600)
    L.cells(BELLA_ORDER)
    return L


def smoke_key(state, harness, cell='P0'):
    """(key, round) of the smoke (P0, or bella's 'smoke') for this harness: its own record if there is one, else the
    next free CELL-rN. One smoke per harness (12-01: P3's ladder fix made a new harness after P0-r0 had passed on
    1038c5b's; bella's smoke-r0 ran e0d75d5's harness, whose smoke lost Axon's MoE arms)."""
    p0 = sorted((x.get('round', 0), k) for k, x in state.items() if x.get('cell') == cell)
    for rnd, k in p0:
        if state[k].get('harness') == harness:
            return k, rnd
    n = max([r for r, _ in p0], default=-1) + 1
    return f'{cell}-r{n}', n


# A failure the smoke's log shows whatever its files say: a cell's failed arm, a script's STOP, a non-zero rc of a
# cell's client, gen30b.sh's failure (bella.sh, cells.py, agent_replay.py, gen30b.sh).
SMOKE_FAIL = re.compile(r'^(?:CELL END WITH FAILURES|BOARD END WITH FAILURES|RUN .*: FAILED|STOP\b|smoke gen failed'
                        r'|(?:board|synaps|switch) rc |B4 FAIL|CHECK MISSING|START \S+ FAILED|STARTCHECK \S+ rc ).*$', re.M)


def smoke_verdict(text, d, rnd):
    """bella's smoke (12-01): a functional check, not a timing read. (bad, tainted): bad lists what fails it ('M0 JOB
    END ok' absent, a failure line in the log, an expected run missing or with any fault but taint); tainted lists the
    runs whose only fault is taint (logged, not fatal). rc != 0 is the caller's."""
    bad = [] if 'M0 JOB END ok' in text else ['no M0 JOB END ok']
    bad += ['log: ' + m.group(0)[:160] for m in SMOKE_FAIL.finditer(text)]
    f = read.smoke_faults(d, rnd)
    bad += [f'{k}: {", ".join(v)}' for k, v in f.items() if v and v != ['taint']]
    return bad, [k for k, v in f.items() if v == ['taint']]


def startcheck_verdict(text, d, rnd):
    """bella's start check (12-01): what fails it: 'M0 JOB END ok' absent, a failure line in the log, an expected arm
    missing or not up (read.startcheck_faults). Taint doesn't apply (nothing is measured)."""
    bad = [] if 'M0 JOB END ok' in text else ['no M0 JOB END ok']
    bad += ['log: ' + m.group(0)[:160] for m in SMOKE_FAIL.finditer(text)]
    bad += [f'{k}: {", ".join(v)}' for k, v in read.startcheck_faults(d, rnd).items() if v]
    return bad


def in_flight(state):
    """Keys of jobs submitted (an id) whose end was never recorded (no rc): an earlier driver's, still running."""
    return [k for k, x in state.items() if x.get('id') and x.get('rc') is None]


def wait_host(say, alias, dry, limit=2400):
    """Until axon-run lists pod `alias` as a host (bootstrap done): a job pinned to it never waits on 'no 4090'."""
    t0 = time.time()
    while not dry:
        t = subprocess.run(['axon-run', 'status'], capture_output=True, text=True, timeout=180).stdout
        if re.search(rf'^{re.escape(alias)}\s', t, re.M):
            say(f'{alias} is an axon-run host ({time.time() - t0:.0f} s)')
            return
        if time.time() - t0 > limit:
            raise Stop(f'{alias} not an axon-run host after {limit} s')
        time.sleep(20)


def lane_pod(say, resume, dry):
    st = stage(say, 'pod')
    ar = AxonRun('pod', say, st, dry)
    L = Lane('pod', say, ar)
    if not dry and pod_spend(say, m0_pods()) >= BUDGET_STOP:
        raise Stop('M0 pod spend is already at the stop')
    # An earlier driver's jobs still running (12-01: P2 r1 on 1038c5b's harness while P3's fix was made) finish and are
    # collected first: this harness's smoke never queues behind them, and the pod never idles between them.
    for k in in_flight(ar.state) if not dry else []:
        x = ar.state[k]
        say(f'{k}: job {x["id"]} in flight (harness {str(x.get("harness"))[:12]}): waiting for it')
        ar.run(k, x['cell'], x['round'])
    p0, n0 = smoke_key(ar.state, st['harness'])
    x = ar.state.get(p0)
    if not (x and x.get('id')):
        # 12-01 06:55 (job d5f0): P0 submitted unpinned while pod1 was still bootstrapping waited > 2 min for "a 4090"
        # and the timing autoscaler booked pod2. Now: our pod first (reuse a live one, else book and let `up` finish),
        # then wait until axon-run lists it as a host, then P0 pinned to it (--on).
        ours = [a for a in live_4090(pods_ls()) if a[1] in m0_pods()] if not dry else []
        if ours:
            alias = ours[-1][0]
            say(f'our pod {alias} {ours[-1][1]} is live: P0 goes there (no booking)')
        else:
            t0 = time.time()
            while not dry:   # one 4090 at a time
                other = [a for a in live_4090(pods_ls()) if a[1] not in m0_pods()]
                if not other:
                    break
                if time.time() - t0 > 6 * 3600:
                    raise Stop(f'another 4090 pod has been live for 6 h: {other}')
                say(f'waiting: another 4090 pod is live ({other}); one at a time')
                time.sleep(300)
            alias = book_pod(say, dry)[0]
        wait_host(say, alias, dry)
        ar.on = alias   # every pod job from here on is pinned (before() re-checks it per job)
        ar.submit(p0, 'P0', n0, {}, on=alias)
    j = ar.run(p0, 'P0', n0)
    m = re.search(r'^SMOKE PASSED pod harness tar sha256 ([0-9a-f]{64})', j.get('text', ''), re.M)
    if not dry and (j['rc'] != 0 or not m or m.group(1) != st['harness']):
        raise Stop(f'P0 smoke: job {j["id"]} rc {j["rc"]}: no SMOKE PASSED for this harness')
    sg = re.search(r'^engines: .*sglang (\S+);', j.get('text', ''), re.M)
    say(f'P0 passed (job {j["id"]}); sglang {sg.group(1) if sg else "?"}')

    def before(_c):
        """The budget stop, then: our pod is live (else book another: setup is per pod, idempotent), and pin to it."""
        if dry:
            ar.on = 'pod-dry'
            return
        s_ = pod_spend(say, m0_pods())
        if s_ >= BUDGET_STOP:
            raise Stop(f'M0 pod spend ${s_:.2f} >= ${BUDGET_STOP}: no more pod jobs (the rest: NOT READ, budget)')
        live = [a for a in live_4090(pods_ls()) if a[1] in m0_pods()]
        if not live:
            say('our pod is gone: booking another (its first job runs the setup again)')
            live = [book_pod(say, dry)]
        ar.on = live[-1][0]
    L.env = {'AXON_M0_SMOKE_OK': st['harness']}
    L.cells(POD_ORDER, before=before)
    return L


def pod_down(say):
    """Down our live pods that run no job (the idle guard would, 10 min later)."""
    st = subprocess.run(['axon-run', 'status'], capture_output=True, text=True, timeout=180).stdout.splitlines()
    for alias, pid in [a for a in live_4090(pods_ls()) if a[1] in m0_pods()]:
        busy = any(ln.startswith(alias + ' ') and i + 1 < len(st) and st[i + 1].lstrip().startswith('>')
                   for i, ln in enumerate(st))
        if busy:
            say(f'{alias} {pid}: a job is running on it: left up (the idle guard downs it)')
            continue
        p = subprocess.run(['axon-pods', 'down', pid], capture_output=True, text=True, timeout=600)
        say(f'axon-pods down {alias} {pid}: rc {p.returncode} {(p.stdout + p.stderr).strip()[-160:]}')


def main():
    a = sys.argv[1:]
    if a == ['--selftest']:
        return selftest()
    if not a or a[0] not in ('bella', 'pod', 'status'):
        sys.exit(__doc__)
    os.makedirs(M0, exist_ok=True)
    if a[0] == 'status':
        for c in read.CELLS:
            os.system(f'{sys.executable} {os.path.join(S, "read.py")} state {c}')
        pod_spend(print, m0_pods())
        return
    say = say_to(os.path.join(M0, f'queue-{a[0]}.log'))
    dry, resume = '--dry' in a, '--resume' in a
    ok, msg = True, ''
    try:
        L = (lane_bella if a[0] == 'bella' else lane_pod)(say, resume, dry)
        msg = f'done: jobs per cell {L.used}, rounds {L.done}'
    except Stop as e:
        ok, msg = False, f'STOPPED: {e}'
    say(f'M0 {a[0]} lane {msg}')
    if a[0] == 'pod' and not dry:
        pod_down(say)
        msg += f'; pod spend ${pod_spend(say, m0_pods()):.2f}'
    if not dry:
        notify(say, f'[axon-gates] m0-board {a[0]} lane {msg}')
    sys.exit(0 if ok else 1)


# --------------------------------------------------------------------------------------------- selftest


def selftest():
    """The lanes' round logic on a fake runner: taint replaces a round, lost doesn't, 2x wanted bounds the jobs,
    rc != 0 stops, the budget stop."""
    class FakeAR:
        dry = False

        def __init__(self, plan):
            self.plan, self.calls = plan, []

        def run(self, key, cell, rnd, env=None):
            self.calls.append(key)
            st = self.plan.get(key, 'counted')
            return dict(id='J' + key, rc=1 if st == 'rc1' else 0, state='done', text='', st=st)
    log = []
    say = log.append
    global round_state
    real = round_state
    try:
        def fake_state(cell, rnd, j, smoke=False):
            return j['st']
        round_state = fake_state
        ar = FakeAR({'B3a-r1': 'taint', 'B3a-r3': 'taint', 'B2-r0': 'lost: x', 'B1-r0': 'taint', 'B1-r1': 'taint',
                     'B1-r2': 'taint', 'B1-r3': 'taint', 'B1-r4': 'taint', 'B1-r5': 'taint'})
        L = Lane('bella', say, ar)
        L.cells(BELLA_ORDER)
        c = ar.calls
        assert [k for k in c if k.startswith('B3a')] == ['B3a-r0', 'B3a-r1', 'B3a-r2', 'B3a-r3', 'B3a-r4'], c
        assert [k for k in c if k.startswith('B2')] == ['B2-r0', 'B2-r1', 'B2-r2'], c   # lost counts, no rerun
        assert len([k for k in c if k.startswith('B1-')]) == 6, c                          # 2 x wanted
        assert c.index('B3a-r0') < c.index('B2-r0') < c.index('B3a-r1') < c.index('B2-r1') and c[0] == 'B4a-r0', c
        assert c.index('B1x-r2') < c.index('B3a-r3'), c   # replacements after the pre-registered order
        assert L.done.get('B1', 0) == 0 and L.done['B3a'] == 3
        # rc != 0 stops the lane
        ar = FakeAR({'B2-r1': 'rc1'})
        L = Lane('bella', say, ar)
        try:
            L.cells(BELLA_ORDER)
            raise AssertionError('rc 1 did not stop')
        except Stop:
            pass
        assert ar.calls[-1] == 'B2-r1'
        # budget stop before a pod job
        ar = FakeAR({})
        L = Lane('pod', say, ar)
        spent = [0.0]

        def budget(_c):
            spent[0] += 1.5
            if spent[0] >= BUDGET_STOP:
                raise Stop('budget')
        try:
            L.cells(POD_ORDER, before=budget)
            raise AssertionError('no budget stop')
        except Stop:
            pass
        assert ar.calls == ['P1-r0', 'P1-r1', 'P3-r2'], ar.calls   # P3 r0 / r1: void (read.VOID)
        # void rounds (read.VOID: P3 r0 / r1, 12-01's harness bug): never run, never counted; r2 / r3 replace them
        vo = dict(read.VOID)
        try:
            read.VOID.clear()
            read.VOID.update({('P3', 0): 'bug', ('P3', 1): 'bug'})
            ar = FakeAR({})
            L = Lane('pod', say, ar)
            L.cells(POD_ORDER)
            assert ar.calls == ['P1-r0', 'P1-r1', 'P3-r2', 'P3-r3', 'P2-r0', 'P2-r1'], ar.calls
            assert L.used['P3'] == 2 and L.done['P3'] == 2, (L.used, L.done)
            ar = FakeAR({'P3-r2': 'lost: x'})   # a real loss after the void rounds is still lost, not rerun
            L = Lane('pod', say, ar)
            L.cells(POD_ORDER)
            assert [k for k in ar.calls if k.startswith('P3')] == ['P3-r2', 'P3-r3'], ar.calls
        finally:
            read.VOID.clear()
            read.VOID.update(vo)
        # OWNER_ACTIVE turns a counted round into taint, keeps a lost one lost
        round_state = real
        t = tempfile.mkdtemp()
        try:
            global M0
            m0 = M0
            M0 = t
            d = os.path.join(t, 'results', 'B4a', 'r0')
            os.makedirs(d)
            open(os.path.join(d, 'res.tsv'), 'w').write('B4\tr1\taxon-a8k\ttg128\t30\trc=0\tmd5=x\t-\n')
            assert round_state('B4a', 0, dict(rc=0)) == 'counted'
            assert round_state('B4a', 0, dict(rc=0, owner_active=True)) == 'taint'
            assert round_state('B4a', 0, dict(rc=3, owner_active=True)).startswith('lost')
        finally:
            M0 = m0
            shutil.rmtree(t)
    finally:
        round_state = real
    # one P0 per harness; an earlier driver's job in flight is waited for
    stt = {'P0-r0': dict(cell='P0', round=0, harness='H1', id='a', rc=0), 'P2-r1': dict(cell='P2', round=1, id='b'),
           'P2-r0': dict(cell='P2', round=0, id='c', rc=0)}
    assert smoke_key(stt, 'H1') == ('P0-r0', 0) and smoke_key(stt, 'H2') == ('P0-r1', 1), smoke_key(stt, 'H2')
    stt['P0-r1'] = dict(cell='P0', round=1, harness='H2', id='d')
    assert smoke_key(stt, 'H2') == ('P0-r1', 1) and smoke_key(stt, 'H3') == ('P0-r2', 2) and smoke_key({}, 'H') == ('P0-r0', 0)
    assert in_flight(stt) == ['P2-r1', 'P0-r1'], in_flight(stt)
    # bella's smoke: one per harness too (smoke-r0 ran e0d75d5's harness)
    sb = {'smoke-r0': dict(cell='smoke', round=0, harness='H1', id='e', rc=0)}
    assert smoke_key(sb, 'H1', 'smoke') == ('smoke-r0', 0) and smoke_key(sb, 'H2', 'smoke') == ('smoke-r1', 1)
    # bella's start check: one per harness; an arm that didn't come up, a missing arm, a failure line stop it
    assert smoke_key(sb, 'H2', 'startcheck') == ('startcheck-r0', 0)
    t = tempfile.mkdtemp()
    try:
        d, okt = os.path.join(t, 'r0'), 'M0 JOB END ok (startcheck r0)\n'
        for cell, spec in read.STARTCHECK.items():
            os.makedirs(os.path.join(d, cell), exist_ok=True)
            if cell.startswith('B4'):
                open(os.path.join(d, cell, 'res.tsv'), 'w').write(''.join(
                    f'B4\tstart\t{c}{"16" if c == "llama-ncmoe" else ""}\ttg128\t20.5\trc=0\tmd5=x\t-\n' for c in spec))
                continue
            for sub, arms, tag in spec:
                os.makedirs(os.path.join(d, cell, sub), exist_ok=True)
                for arm in arms:
                    json.dump(dict(ok=True, ncmoe=8 if arm == 'llama' and cell.startswith('B3') else None,
                                   placement=['moe: 2 of 24 expert layers resident']),
                              open(os.path.join(d, cell, sub, f'start-{arm}-{tag}-r0.json'), 'w'))
        assert startcheck_verdict(okt, d, 0) == [], startcheck_verdict(okt, d, 0)
        assert len(read.startcheck_table(d, 0)) == 19 and '--n-cpu-moe 8' in read.startcheck_table(d, 0)[1]
        json.dump(dict(ok=False, error='llama: no --n-cpu-moe in [4, 6] came up'),
                  open(os.path.join(d, 'B3b', 'synaps-oss', 'start-llama-synaps-4x8-r0.json'), 'w'))
        assert startcheck_verdict(okt, d, 0) == ['B3b/synaps-oss/llama: failed: llama: no --n-cpu-moe in [4, 6] came up']
        assert 'B4b' not in BELLA_ORDER and 'B4b' not in read.STARTCHECK and 'B4b' in read.NOT_RUN
        os.remove(os.path.join(d, 'B3b', 'synaps-oss', 'start-llama-synaps-4x8-r0.json'))
        assert startcheck_verdict(okt, d, 0) == ['B3b/synaps-oss/llama: missing']
        json.dump(dict(ok=True), open(os.path.join(d, 'B3b', 'synaps-oss', 'start-llama-synaps-4x8-r0.json'), 'w'))
        open(os.path.join(d, 'B4a', 'res.tsv'), 'w').write('B4\tstart\taxon-a8k\ttg128\tNA\trc=2\tmd5=x\t-\n')
        assert startcheck_verdict(okt, d, 0) == ['B4a/axon-a8k: axon-a8k tg128: rc=2 NA', 'B4a/axon-a32k: missing',
                                                 'B4a/llama-ncmoe: missing'], startcheck_verdict(okt, d, 0)
        os.remove(os.path.join(d, 'B4a', 'res.tsv'))
        assert len(startcheck_verdict(okt + 'START axon FAILED: engine exited 2\nSTARTCHECK B2 rc 1\n', d, 0)) == 5
    finally:
        shutil.rmtree(t)
    # bella's smoke verdict: taint only passes (logged); taint + any other fault, a missing run, a failure line stop it
    t = tempfile.mkdtemp()
    try:
        sd = os.path.join(t, 'r1')
        ok = 'CELL END ok\nCHECK 10 of 10 expected run file(s) present (smoke r1)\nM0 JOB END ok (smoke r1)\n'

        def runs(fault=None, skip=None):
            shutil.rmtree(sd, ignore_errors=True)
            for k, p in read.expected_runs('smoke', 1, sd).items():
                if k != skip:
                    os.makedirs(os.path.dirname(p), exist_ok=True)
                    json.dump(dict(dict(errors=0, tainted=True), **(fault if k.startswith('synaps-moe/run-axon') and fault
                                                                     else {})), open(p, 'w'))
            os.makedirs(os.path.join(sd, 'gen'), exist_ok=True)
            open(os.path.join(sd, 'gen', 'res.tsv'), 'w').write('B4\tr1\taxon-a8k\ttg128\t945.0\trc=0\tmd5=x\t-\n')
        runs()
        bad, tn = smoke_verdict(ok, sd, 1)
        assert bad == [] and len(tn) == 10, (bad, tn)                                   # taint only: passes
        runs(dict(errors=2, first_error='HTTP 500'))
        bad, tn = smoke_verdict(ok, sd, 1)
        assert len(bad) == 1 and 'request errors' in bad[0] and len(tn) == 9, (bad, tn)  # taint + errors: stops
        runs(dict(failed='engine exited 2'))
        assert 'failed: engine exited 2' in smoke_verdict(ok, sd, 1)[0][0]
        runs(skip='switch-moe/run-axon-switch-smoke-r1.json')                             # 9d8c: a refused arm
        bad, tn = smoke_verdict(ok, sd, 1)
        assert bad == ['switch-moe/run-axon-switch-smoke-r1.json: missing'], bad
        runs()
        for ln in ("CELL END WITH FAILURES ['axon: engine exited 2; log x']", 'RUN axon switch-smoke round 1: FAILED x',
                   'STOP: no pool from the probe', 'smoke gen failed', 'synaps rc 1', 'B4 FAIL: 1 bad rows, 1 tg128 md5s'):
            bad, _ = smoke_verdict(ok + ln + '\n', sd, 1)
            assert bad == ['log: ' + ln], (ln, bad)
        assert smoke_verdict(ok.replace('M0 JOB END ok', 'M0 JOB END'), sd, 1)[0] == ['no M0 JOB END ok']
        # 9d8c's own log (12-01) fails it: two failed Axon arms
        nine = ('RUN axon switch-smoke round 0: FAILED engine exited 2; log /x/switch-moe/axon-f16-19411.log\n'
                "CELL END WITH FAILURES ['axon: engine exited 2; log /x/switch-moe/axon-f16-19411.log']\n"
                'CHECK switch-moe/run-llama-switch-smoke-r0.json: clean\nCHECK 8 run file(s)\nM0 JOB END ok (smoke r0)\n')
        assert len(smoke_verdict(nine, sd, 1)[0]) == 2
    finally:
        shutil.rmtree(t)
    # pod ids and spend: aliases are reused, so ids; a re-roll's pods all count
    up = ('re-rolling: pod3 downloaded models too slowly; booking another pod\n'
          '[axon-pods 07:01:02] created pod3 abcdefgh123456 NVIDIA GeForce RTX 4090 $0.89/h until 12:00\n'
          '[axon-pods 07:09:00] created pod4 zyxwvuts987654 NVIDIA GeForce RTX 4090 $0.89/h until 12:00\n')
    assert created_pods(up) == [('pod3', 'abcdefgh123456'), ('pod4', 'zyxwvuts987654')], created_pods(up)
    ls = ('alias  pod id           gpu                             $/h  uptime   spend status\n'
          'pod1   q6rlzapbsg2d8s   NVIDIA GeForce RTX 4090       0.890   0h15m $ 0.239 TERMINATED 10-16 00:45\n'
          'pod3   abcdefgh123456   NVIDIA GeForce RTX 4090       0.890   1h02m $ 0.921 RUNNING    12:00\n'
          'pod4   zyxwvuts987654   NVIDIA GeForce RTX 4090       0.890   0h06m $ 0.090 TERMINATED 12:00\n'
          'pod1   r00000000000aa   NVIDIA GeForce RTX 4090       0.890   0h06m $ 9.000 RUNNING    12:00\n')
    assert abs(spend_of(ls, ['abcdefgh123456', 'zyxwvuts987654']) - 1.011) < 1e-9, spend_of(ls, ['abcdefgh123456'])
    assert live_4090(ls) == [('pod3', 'abcdefgh123456'), ('pod1', 'r00000000000aa')], live_4090(ls)
    # the staged harness holds every file the jobs run
    tar, hs, commit = (None, None, None)
    t = subprocess.run(['git', '-C', W, 'archive', '--format=tar', 'HEAD', '--'] + HARNESS, capture_output=True)
    if t.returncode == 0:
        names = tarfile.open(fileobj=__import__('io').BytesIO(t.stdout)).getnames()
        for f in ('scripts/m0/bella.sh', 'scripts/m0/cells.py', 'scripts/m0/read.py', 'scripts/m0/gen30b.sh',
                  'scripts/m0/pod/pod.sh', 'scripts/m0/pod/serve_c.py', 'scripts/m0/pod/sd_client.py',
                  'scripts/m0/pod/pod_setup.sh', 'scripts/release/boards/payload.py', 'scripts/agent_replay.py'):
            assert f in names, f'{f} not in the harness tar (commit it)'
    print('SELFTEST queue OK: interleaved order; taint replaces a round, lost counts; 2x wanted bound; rc != 0 stops; '
          'budget stop before a pod job; void rounds skipped and uncounted; one P0 per harness; in-flight jobs first; '
          'OWNER_ACTIVE -> taint; the harness tar has every job file; bella\'s smoke: one per harness, taint only passes, '
          'any other fault / a missing run / a failure line stops; the start check: one per harness, an arm not up / '
          'missing / a failure line stops')


if __name__ == '__main__':
    main()
