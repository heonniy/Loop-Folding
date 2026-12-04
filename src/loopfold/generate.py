"""Greedy fixed-depth generation with continuous batching over the static-KV engine."""
from __future__ import annotations

import time
from collections import deque

import torch

from .engine import Engine

STOP_STRINGS = ["<|im_end|>", "<|endoftext|>", "<|end_turn|>", "<|end_text|>", "</s>", "<|eot_id|>", "<|return|>"]


def stop_ids(tok) -> list[int]:
    s = set()
    if tok.eos_token_id is not None:
        s.add(int(tok.eos_token_id))
    vocab = tok.get_vocab()
    for t in STOP_STRINGS:
        if t in vocab:
            s.add(int(vocab[t]))
    return sorted(s)


@torch.no_grad()
def generate_greedy(eng: Engine, jobs, depth: int, max_new: int, stops, seed_fn=None, on_done=None, log_every=0,
                    graphs: bool = False, skip_fn=None):
    """jobs: iterable of (key, prompt_ids:list[int]). Returns {key: dict(tokens, reason, n_prompt, sec)}.
    Rows that finish are refilled from the queue (no padding tokens ever enter the model)."""
    B, dev = eng.B, eng.dev
    stops_t = set(int(s) for s in stops)
    queue = deque(jobs)
    slot = [None] * B
    out: list[list[int]] = [[] for _ in range(B)]
    meta = [None] * B
    pending = torch.zeros(B, dtype=torch.long, device=dev)
    results = {}
    t_start = time.time()

    def finalize(b, reason):
        key, n_prompt, t0 = meta[b]
        r = {"tokens": out[b], "reason": reason, "n_prompt": n_prompt, "sec": time.time() - t0}
        results[key] = r
        if on_done:
            on_done(key, r)
        slot[b] = None

    def accept(b, tokid) -> bool:
        """append pending token; return True if row continues"""
        out[b].append(tokid)
        if tokid in stops_t:
            finalize(b, "stop"); return False
        if len(out[b]) >= max_new:
            finalize(b, "len"); return False
        if int(eng.pos[b]) + 1 >= eng.T:
            finalize(b, "ctx"); return False
        return True

    def refill(b):
        while queue:
            key, ids = queue.popleft()
            if skip_fn is not None and skip_fn(key):  # finished elsewhere (another shard / reverse worker)
                continue
            if len(ids) + 2 >= eng.T:
                results[key] = {"tokens": [], "reason": "prompt_too_long", "n_prompt": len(ids), "sec": 0.0}
                if on_done:
                    on_done(key, results[key])
                continue
            slot[b], out[b], meta[b] = key, [], (key, len(ids), time.time())
            if seed_fn is not None:
                eng.set_s0(b, seed_fn(key))
            r = eng.prefill(b, torch.tensor(ids, dtype=torch.long), depth)
            t = int(r["logits_last"].argmax())
            if accept(b, t):
                pending[b] = t
                return
        slot[b] = None

    for b in range(B):
        refill(b)
    steps = 0
    while any(s is not None for s in slot):
        for b in range(B):
            if slot[b] is None:
                eng.pos[b] = 0
                pending[b] = 0
        lg = eng.decode_graphed(pending, depth) if graphs else eng.decode(pending, depth)
        nxt = lg.argmax(-1).tolist()
        steps += 1
        for b in range(B):
            if slot[b] is None:
                continue
            if accept(b, int(nxt[b])):
                pending[b] = int(nxt[b])
            else:
                refill(b)
        if log_every and steps % log_every == 0:
            act = sum(s is not None for s in slot)
            print(f"  step {steps} active {act} queue {len(queue)} done {len(results)} "
                  f"{time.time() - t_start:.0f}s", flush=True)
    return results
