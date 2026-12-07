"""Adapter validation: static-KV engine vs UNMODIFIED native forward/generation (GPU).

T1 engine prefill logits  vs native full forward (no cache)           per depth in the sweep
T2 engine incremental decode vs engine prefill (teacher forcing)      cache correctness
T3 engine greedy generation vs native greedy generation (B=1)          token identity / first divergence
T4 batched continuous generation (B=4) vs B=1 engine                   batching invariance
T5 candidate mode, zero perturbation: F_i(h_i) == h_{i+1}, readout == prefill-at-depth logits
T6 deterministic replay (bitwise) of prefill
Usage: python tests/validate_engine.py MODEL_KEY OUT_JSON [fp32]   (default bf16; fp32 added for C1F F0)
"""
from __future__ import annotations

import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from loopfold.registry import MODELS  # noqa: E402
from loopfold.engine import Engine, load_native, set_native_depth  # noqa: E402
from loopfold.generate import generate_greedy, stop_ids  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False
key, out_path = sys.argv[1], sys.argv[2]
DTYPE = torch.float32 if len(sys.argv) > 3 and sys.argv[3] == "fp32" else torch.bfloat16
spec = MODELS[key]
model, tok = load_native(spec, dtype=DTYPE)
dev = "cuda"

QS = [
    "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?",
    "Find the remainder when $2^{100}$ is divided by 7.",
    "Which of the following is a noble gas? (A) Oxygen (B) Neon (C) Nitrogen (D) Sodium. Answer with the letter.",
]
LONG = " ".join(["The quick brown fox jumps over the lazy dog while the committee reviews section %d of the report." % i
                 for i in range(60)]) + " Summarize the report in one sentence."


def chat(q):
    msgs = [{"role": "user", "content": q}]
    try:
        s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    except Exception:
        s = q
    return tok(s, add_special_tokens=False).input_ids


prompts = [chat(q) for q in QS] + [chat(LONG)]
stops = stop_ids(tok)
res = {"model": key, "hf_id": spec.hf_id, "revision": spec.revision, "torch": torch.__version__,
       "device": torch.cuda.get_device_name(), "prompt_lens": [len(p) for p in prompts], "stops": stops, "tests": {}}
import transformers  # noqa: E402
res["transformers"] = transformers.__version__
res["dtype"] = str(DTYPE)
SEED = 1234


def s0_for(eng, b, seed):
    eng.set_s0(b, seed)
    return None if eng.s0 is None else eng.s0[b]


def native_logits(ids, d, s0=None):
    set_native_depth(spec, model, d)
    x = torch.tensor([ids], device=dev)
    with torch.no_grad():
        if spec.family == "huginn":
            o = model(input_ids=x, input_states=s0[: len(ids)][None], num_steps=(torch.tensor(d), torch.tensor(0)))
        else:
            o = model(input_ids=x, use_cache=False)
    return o.logits[0].float()


def native_generate(ids, d, n, s0=None):
    set_native_depth(spec, model, d)
    x = torch.tensor([ids], device=dev)
    with torch.no_grad():
        if spec.family == "huginn":
            # native HuginnDynamicCache is incompatible with the pinned transformers Cache base class
            # (AttributeError on key_cache); use the unmodified native forward without cache, with the
            # same pinned per-position initial states s0[0..L) (full recompute every step)
            toks = []
            for _ in range(n):
                L = x.shape[1]
                o = model(input_ids=x, input_states=s0[:L][None], num_steps=(torch.tensor(d), torch.tensor(0)))
                t = int(o.logits[0, -1].argmax())
                toks.append(t)
                if t in stops:
                    break
                x = torch.cat([x, torch.tensor([[t]], device=dev)], 1)
            return toks
        if spec.family == "ouro":
            # native UniversalTransformerCache is incompatible with the pinned transformers Cache base class
            # (AttributeError on key_cache); use the unmodified native forward without cache (full recompute)
            toks = []
            for _ in range(n):
                t = int(model(input_ids=x, use_cache=False).logits[0, -1].argmax())
                toks.append(t)
                if t in stops:
                    break
                x = torch.cat([x, torch.tensor([[t]], device=dev)], 1)
            return toks
        g = model.generate(x, max_new_tokens=n, do_sample=False, use_cache=True, eos_token_id=stops,
                           pad_token_id=stops[0], attention_mask=torch.ones_like(x))
        toks = g[0, len(ids):].tolist()
        out = []
        for t in toks:
            out.append(t)
            if t in stops:
                break
        return out


def cmp_logits(a, b):
    d = (a - b).abs()
    la, lb = torch.log_softmax(a, -1), torch.log_softmax(b, -1)
    kl = (lb.exp() * (lb - la)).sum(-1)
    return {"max_abs": float(d.max()), "mean_abs": float(d.mean()), "rel_l2": float((a - b).norm() / b.norm()),
            "top1_agree": float((a.argmax(-1) == b.argmax(-1)).float().mean()), "kl_max": float(kl.max()),
            "kl_mean": float(kl.mean())}


T = 4096
eng = Engine(spec, model, B=4, T=T, D=spec.d_ref)
t0 = time.time()
# ---- T1
t1 = {}
for d in spec.sweep:
    rows = []
    for pi, ids in enumerate(prompts):
        s0 = s0_for(eng, 0, SEED + pi)
        nl = native_logits(ids, d, s0)
        el = eng.prefill(0, torch.tensor(ids), depth=d, return_all_logits=True)["logits_all"]
        r = cmp_logits(el, nl)
        r["len"] = len(ids)
        rows.append(r)
    t1[d] = rows
res["tests"]["T1_prefill_vs_native_forward"] = t1
print("T1", json.dumps({d: [(round(r["max_abs"], 3), r["top1_agree"], round(r["kl_max"], 5)) for r in v]
                        for d, v in t1.items()}), flush=True)

# ---- T2 decode vs prefill (teacher forcing on prompt tokens)
t2 = {}
d = spec.d_ref
for pi, ids in enumerate(prompts[:3]):
    s0 = s0_for(eng, 1, SEED + pi)
    full = eng.prefill(1, torch.tensor(ids), depth=d, return_all_logits=True)["logits_all"]
    k = len(ids) // 2
    eng.prefill(1, torch.tensor(ids[:k]), depth=d)
    lgs = []
    for j in range(k, len(ids)):
        tokv = torch.zeros(eng.B, dtype=torch.long, device=dev)
        tokv[1] = ids[j]
        for bb in (0, 2, 3):
            eng.pos[bb] = 0
        lgs.append(eng.decode(tokv, depth=d)[1])
    t2[pi] = cmp_logits(torch.stack(lgs), full[k:])
res["tests"]["T2_decode_vs_prefill"] = t2
print("T2", {k: (round(v["max_abs"], 3), v["top1_agree"]) for k, v in t2.items()}, flush=True)

# ---- T3 native generation vs engine generation (B=1 semantics via row 0, others idle)
NG = 96 if spec.family != "huginn" else 64
t3 = {}
for d in spec.sweep:
    rows = []
    for pi, ids in enumerate(prompts[:3]):
        s0 = s0_for(eng, 0, SEED + pi)
        nat = native_generate(ids, d, NG, None if s0 is None else s0.clone())
        r = generate_greedy(eng, [(("p", pi), ids)], d, NG, stops, seed_fn=lambda k: SEED + k[1])
        et = r[("p", pi)]["tokens"]
        n = min(len(nat), len(et))
        fd = next((j for j in range(n) if nat[j] != et[j]), None)
        margin = None
        if fd is not None:  # native logit margin at the divergence point (near-tie check)
            nl = native_logits(ids + nat[:fd], d, s0)[-1]
            top = nl.topk(2).values
            margin = {"native_top1_minus_top2": float(top[0] - top[1]),
                      "engine_token_native_gap": float(nl.max() - nl[et[fd]])}
        rows.append({"n_native": len(nat), "n_engine": len(et), "identical": nat == et, "first_div": fd,
                     "div_margin": margin,
                     "prefix_agree": (fd if fd is not None else n) / max(n, 1)})
    t3[d] = rows
res["tests"]["T3_generation_vs_native"] = t3
print("T3", json.dumps({d: [(r["identical"], r["first_div"], r["div_margin"], r["n_native"], r["n_engine"]) for r in v]
                        for d, v in t3.items()}), flush=True)

# ---- T4 batched (B=4, continuous) vs single-row
d = spec.d_ref
jobs = [(("p", i % 3, i), prompts[i % 3]) for i in range(6)]
rb = generate_greedy(eng, jobs, d, NG, stops, seed_fn=lambda k: SEED + k[1])
single = {}
for k, ids in jobs[:3]:
    single[k] = generate_greedy(eng, [(k, ids)], d, NG, stops, seed_fn=lambda kk: SEED + kk[1])[k]["tokens"]
t4 = []
for k, ids in jobs:
    ref = single[("p", k[1], k[1])]
    got = rb[k]["tokens"]
    n = min(len(ref), len(got))
    fd = next((j for j in range(n) if ref[j] != got[j]), None)
    t4.append({"job": str(k), "identical": ref == got, "first_div": fd, "n": [len(ref), len(got)]})
res["tests"]["T4_batched_vs_single"] = t4
print("T4", [(r["identical"], r["first_div"]) for r in t4], flush=True)

# ---- T5 candidate zero perturbation
d = spec.d_ref
ids = prompts[0]
s0 = s0_for(eng, 2, SEED)
cap = [len(ids) // 3, len(ids) - 1]
pr = eng.prefill(2, torch.tensor(ids), depth=d, capture_pos=cap, return_all_logits=True)
S, E = pr["states"], pr["e"]
t5 = []
for ci, t in enumerate(cap):
    for i in range(d):
        reps = S[i, ci][None].expand(3, -1)
        o = eng.cand_core(2, t, i, reps, None if E is None else E[ci])
        ref = S[i + 1, ci].float()
        t5.append({"t": t, "i": i, "rel_err": float((o[0].float() - ref).norm() / ref.norm()),
                   "rows_bitwise_equal": bool((o[0] == o[1]).all() and (o[0] == o[2]).all())})
    ro = eng.head(eng.cand_readout(2, t, S[d, ci][None]))[0]
    t5.append({"t": t, "readout_vs_prefill": cmp_logits(ro[None], pr["logits_all"][t][None])})
res["tests"]["T5_candidate_zero"] = t5
print("T5", [round(r.get("rel_err", r.get("readout_vs_prefill", {}).get("max_abs", -1)), 5) for r in t5], flush=True)

# ---- T6 determinism
a = eng.prefill(3, torch.tensor(prompts[1]), depth=d, return_all_logits=True)["logits_all"]
b = eng.prefill(3, torch.tensor(prompts[1]), depth=d, return_all_logits=True)["logits_all"]
res["tests"]["T6_replay_bitwise"] = bool(torch.equal(a, b))
print("T6", res["tests"]["T6_replay_bitwise"], flush=True)
res["sec"] = time.time() - t0
res["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
json.dump(res, open(out_path, "w"), indent=1)
print("DONE", out_path, res["sec"])
