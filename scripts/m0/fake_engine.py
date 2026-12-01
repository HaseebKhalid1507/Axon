#!/usr/bin/env python3
"""fake_engine.py: a stand-in for axon serve / llama-server / vllm serve / sglang.launch_server (M0's stub runs,
scripts/m0/selftest.py). Stdlib only, no model, no GPU. It answers the routes the M0 clients use, in each engine's
dialect: /health, /v1/models, /slots (axon), /v1/completions and /v1/chat/completions (streamed, one token per SSE
chunk, usage with prompt_tokens and prompt_tokens_details.cached_tokens; llama-server's `timings` with prompt_n /
cache_n), and prints the start-log lines the harness parses (vLLM's "GPU KV cache size", SGLang's
"max_total_num_tokens"). A prompt's tokens are its whitespace-separated words (the replay's filler words are one
token each in a real vocabulary). A prefix cache of POOL tokens (16-token blocks, LRU) gives cached_tokens. Replies
are deterministic words from the prompt's md5, so two arms that get the same prompt return the same text.
Speeds: FAKE_PP (prompt tok/s, default 100000), FAKE_TG (tok/s per stream, default 1000); axon without --parallel
(a MoE) and llama-server with -np 1 serve one request at a time.
Its mode comes from its argv, the way the harness starts each engine:
  fake serve MODEL ... --kv ...                 axon      fake -m MODEL ... -np N ...            llama-server
  fake serve DIR ... --max-model-len N ...      vllm      fake -m sglang.launch_server ...       sglang
and, not a server (bella.sh's hw(), gen30b.sh): fake --version; fake gen MODEL PROMPT -n N ... (Axon's gen: the reply
on stdout, its rate lines on stderr); FAKE_AS=llama-bench fake -m MODEL ... -p A,B -n N -o json (llama-bench's rows).
Axon's start refusals it copies (ec49545): AXON_KV_PAGES=N on a MoE (no paged pool there: exit 2, 12-01's smoke 9d8c).
"""
import hashlib, json, os, sys, threading, time
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

argv = sys.argv[1:]


def opt(name, default=None):
    return argv[argv.index(name) + 1] if name in argv else default


def experts(path):
    """A GGUF's expert_count (0: dense, or not a GGUF), through agent_replay's reader."""
    try:
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        import agent_replay
        return agent_replay.gguf_meta(path, (b'expert_count',)).get('expert_count') or 0
    except Exception:
        return 0


def reply(prompt, n):
    seed = hashlib.md5(prompt.encode()).hexdigest()
    return ' '.join('w' + hashlib.md5(f'{seed}{i}'.encode()).hexdigest()[:6] for i in range(n))


if argv[:1] == ['--version']:
    print('axon 0.1.0 (fake)')
    sys.exit(0)
if os.environ.get('FAKE_AS') == 'llama-bench':
    if os.environ.get('FAKE_LLAMA_NCMOE_MIN') and experts(opt('-m')) and \
            int(opt('-ncmoe', '0')) < int(os.environ['FAKE_LLAMA_NCMOE_MIN']):
        print('main: error: failed to create context with model', file=sys.stderr)
        sys.exit(1)
    rows = [dict(n_prompt=int(x), n_gen=0, avg_ts=float(os.environ.get('FAKE_PP', '100000')))
            for x in opt('-p', '512').split(',') if int(x)]
    rows += [dict(n_prompt=0, n_gen=int(opt('-n', '128')), avg_ts=float(os.environ.get('FAKE_TG', '1000')))]
    print(json.dumps(rows))
    sys.exit(0)
if argv[:1] == ['gen']:
    m, pr, n = argv[1], argv[2], int(opt('-n', '16'))
    print(reply(pr, n))
    if experts(m):
        ge = opt('--gpu-experts', 'auto')
        k = 0 if ge == '0' else 3
        print(f'moe: attention + router on the GPU (0.43 GiB, ctx {opt("--ctx", "4096")}), {experts(m)} experts x '
              f'{3 - k} layers on the CPU (top-8); {k} of 3 expert layers resident on the GPU (1.00 GiB), kv f16',
              file=sys.stderr)
    print(f'prompt eval: {len(pr.split())} tokens in 0.010 s ({float(os.environ.get("FAKE_PP", "100000")):.2f} tok/s)',
          file=sys.stderr)
    print(f'decode: {n} tokens in 0.010 s ({float(os.environ.get("FAKE_TG", "1000")):.2f} tok/s)', file=sys.stderr)
    sys.exit(0)
if argv[:2] == ['-m', 'sglang.launch_server']:
    MODE = 'sglang'
elif argv and argv[0] == 'serve' and '--max-model-len' in argv:
    MODE = 'vllm'
elif argv and argv[0] == 'serve':
    MODE = 'axon'
else:
    MODE = 'llama'
for _f in ('--ctx', '--parallel', '--kv', '--port', '-c', '-np', '--max-model-len', '--context-length', '--cache-ram'):
    if _f in argv:   # a flag's value must be a value, never the next flag (a real engine would refuse or misparse)
        _v = opt(_f)
        if _v is None or _v.startswith('--'):
            sys.exit(f'fake {_f}: bad value {_v!r} in {argv}')
# FAKE_LLAMA_NCMOE_MIN=N (selftest): llama-server on a card where a MoE's experts don't all fit beside its KV. It
# dies at context creation the way b12387 did on the 4090 (P3 r0/r1, 12-01: 6 GiB of f16 KV after 48 layers' experts)
# unless --n-cpu-moe >= N.
# FAKE_LLAMA_CTX_MAX=N (selftest): llama-server whose KV of more than N tokens and its compute buffers don't fit beside
# the desktop (12-01's start check, B2: -c 163840 -np 5): it aborts on its first request, as b12387 did (SIGABRT, -6).
if MODE == 'llama' and os.environ.get('FAKE_LLAMA_CTX_MAX') and int(opt('-c', '0')) > int(os.environ['FAKE_LLAMA_CTX_MAX']):
    FAKE_ABORT = True
else:
    FAKE_ABORT = False
if MODE == 'llama' and os.environ.get('FAKE_LLAMA_NCMOE_MIN') and experts(opt('-m')):   # a dense model has no experts
    if int(opt('--n-cpu-moe', '0')) < int(os.environ['FAKE_LLAMA_NCMOE_MIN']):
        print('ggml_backend_cuda_buffer_type_alloc_buffer: allocating 6144.00 MiB on device 0: cudaMalloc failed: '
              'out of memory', flush=True)
        print('llama_init_from_model: failed to initialize the context: failed to allocate buffer for kv cache',
              flush=True)
        sys.exit(1)
if MODE == 'axon' and os.environ.get('AXON_KV_PAGES') and experts(argv[1]):
    print(f'moe:         attention + router on the GPU (0.43 GiB, ctx {opt("--ctx", "4096")}), 128 experts x 0 layers on '
          'the CPU (top-8); 3 of 3 expert layers resident on the GPU (1.00 GiB), kv f16', file=sys.stderr)
    print('axon: a paged KV pool (kv_pages); not even 2 fit. A smaller --ctx, --kv q8 or fewer --parallel, or leave '
          '--parallel out to size it automatically', file=sys.stderr)
    print("try 'axon --help'", file=sys.stderr)
    sys.exit(2)
if MODE == 'axon' and experts(argv[1]):   # Axon's placement line (ec49545's start log), what the start check records
    print(f'moe:         attention + router on the GPU (0.43 GiB, ctx {opt("--ctx", "4096")}), {experts(argv[1])} '
          f'experts x 1 layers on the CPU (top-8); 2 of 3 expert layers resident on the GPU (1.00 GiB), kv {opt("--kv")}',
          file=sys.stderr, flush=True)
PORT = int(opt('--port'))
POOL = int(os.environ.get('FAKE_POOL', '65536'))
PP, TG = float(os.environ.get('FAKE_PP', '100000')), float(os.environ.get('FAKE_TG', '1000'))
SERIAL = (MODE == 'axon' and '--parallel' not in argv) or (MODE == 'llama' and opt('-np', '1') == '1')
GATE = threading.Lock()
if MODE == 'axon' and os.environ.get('FAKE_PAGES'):
    POOL = int(os.environ['FAKE_PAGES']) * 64
if MODE == 'axon' and os.environ.get('AXON_KV_PAGES') and not SERIAL:   # Axon: fewer pages, never more than fit
    POOL = min(POOL, int(os.environ['AXON_KV_PAGES']) * 64)
if MODE == 'llama':
    POOL = int(opt('-c', POOL))


class Cache:
    """16-token blocks keyed by the chain hash of the prefix, LRU over POOL tokens."""
    B = 16

    def __init__(self, cap):
        self.cap, self.d, self.lock = cap // self.B, OrderedDict(), threading.Lock()

    def lookup_insert(self, toks):
        h, hit, miss = 0, 0, False
        with self.lock:
            for i in range(0, len(toks) - len(toks) % self.B, self.B):
                h = hash((h, tuple(toks[i:i + self.B])))
                if not miss and h in self.d:
                    hit = i + self.B
                    self.d.move_to_end(h)
                else:
                    miss = True
                    self.d[h] = 1
                    while len(self.d) > self.cap:
                        self.d.popitem(last=False)
        return hit


CACHE = Cache(POOL)


class H(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, *a):
        pass

    def send_json(self, obj, code=200):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path == '/health':
            return self.send_json({'status': 'ok'})
        if self.path == '/v1/models':
            return self.send_json({'data': [{'id': {'axon': 'fake-axon', 'llama': 'fake-llama'}.get(MODE, 'm')}]})
        if self.path == '/slots' and MODE == 'axon':
            if SERIAL:
                return self.send_json({'slots': 1, 'preempted': 0, 'prefills_unfed': 0})
            return self.send_json({'pages_total': POOL // 64, 'page_tokens': 64, 'preempted': 0, 'prefills_unfed': 0})
        if self.path == '/metrics':
            return self.send_json({})
        self.send_json({'error': 'no route'}, 404)

    def do_POST(self):
        if FAKE_ABORT:
            print('E CUDA error: out of memory', flush=True)
            os.abort()
        n = int(self.headers.get('Content-Length', 0))
        body = json.loads(self.rfile.read(n) or b'{}')
        if self.path == '/v1/chat/completions':
            text = ' '.join(m.get('content', '') for m in body.get('messages', []))
            toks = text.split() + ['<tmpl>'] * 20
        elif self.path == '/v1/completions':
            toks = body.get('prompt', '').split()
        else:
            return self.send_json({'error': 'no route'}, 404)
        if SERIAL:
            GATE.acquire()
        try:
            self.serve(body, toks)
        finally:
            if SERIAL:
                GATE.release()

    def serve(self, body, toks):
        hit = CACHE.lookup_insert(toks)
        time.sleep((len(toks) - hit) / PP)
        mt = int(body.get('max_tokens') or 16)
        seed = hashlib.md5(' '.join(toks).encode()).hexdigest()
        chat = 'messages' in body
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream')
        self.send_header('Connection', 'close')
        self.end_headers()
        for i in range(mt):
            time.sleep(1 / TG)
            w = ' w' + seed[(i * 2) % 32:(i * 2) % 32 + 2]
            ch = {'delta': {'content': w}, 'index': 0} if chat else {'text': w, 'index': 0, 'finish_reason': None}
            self.wfile.write(b'data: ' + json.dumps({'choices': [ch]}).encode() + b'\n\n')
            self.wfile.flush()
        usage = {'prompt_tokens': len(toks), 'completion_tokens': mt, 'total_tokens': len(toks) + mt}
        if MODE in ('axon', 'vllm', 'sglang'):
            usage['prompt_tokens_details'] = {'cached_tokens': hit}
        last = {'choices': [], 'usage': usage}
        if MODE == 'llama':
            last['timings'] = {'prompt_n': len(toks) - hit, 'cache_n': hit, 'predicted_n': mt}
        self.wfile.write(b'data: ' + json.dumps(last).encode() + b'\n\n')
        self.wfile.write(b'data: [DONE]\n\n')
        self.wfile.flush()
        self.close_connection = True


print(f'fake {MODE} on {PORT}: pool {POOL} tokens, serial {SERIAL}', flush=True)
if MODE == 'vllm':
    print(f'INFO GPU KV cache size: {POOL:,} tokens', flush=True)
if MODE == 'sglang':
    print(f'max_total_num_tokens={POOL}, chunked_prefill_size=8192', flush=True)
ThreadingHTTPServer(('127.0.0.1', PORT), H).serve_forever()
