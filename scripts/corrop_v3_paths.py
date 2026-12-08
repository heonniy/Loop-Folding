"""corrop-v3 V3 sparse-execution control: selected-depth sequential paths.

With constant init, fixed exact prefix KV and pure Jacobi, every non-overlapping (S=W) schedule's final state equals a
sequential application of a depth SUBSET (pruned endpoint path; corrop_v3.pruned_path), and every subset is reachable
by some S=W Jacobi schedule. Rounds are identical (|subset|) and the parallel lanes are dead work for the endpoint.
This script searches subsets on development positions:
  D<=4: all 2^D subsets; D=32: greedy backward elimination from the full path (beam 1, mean KL objective over all
  positions jointly; depth-by-depth batched evaluation: one F_i call per depth with the rows whose subset contains i).
Also evaluates reference paths (pruned E1/R/E4/P24/five/four-round schedules, suffix/prefix sets) on the same rows.
Rows: per position and subset size, KL / agree vs native depth D. Native reduced depth (early exit at r, its own exact
KV semantics) comes from the window runner's pos rows.

python scripts/corrop_v3_paths.py --model huginn --data old --split cal --n_problems 40 --npos 4 --out results/corrop_v3/V3/paths_huginn_cal.json
"""
import argparse
import glob
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from loopfold.registry import MODELS  # noqa: E402
from loopfold.data import load, build_prompt, stable_int  # noqa: E402
from loopfold import corrop_v3 as V  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
C1F = json.load(open(f"{ROOT}/configs/c1f_plan.json"))
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--data", default="old", choices=["old", "fresh"])
ap.add_argument("--split", required=True)
ap.add_argument("--n_problems", type=int, required=True)
ap.add_argument("--npos", type=int, required=True)
ap.add_argument("--min_size", type=int, default=3)
ap.add_argument("--eval_paths", default="", help="name=@i,j,..;... evaluate fixed paths only (no search)")
ap.add_argument("--dtype", default="fp32", choices=["fp32", "bf16"])
ap.add_argument("--out", required=True)
args = ap.parse_args()
RAW = os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw"))
spec = MODELS[args.model]
D = spec.d_ref
SPLIT = json.load(open(f"{ROOT}/configs/c1f/split_{args.model}.json" if args.data == "old" else
                       f"{ROOT}/configs/corrop_v3_splits/split_{args.model}.json"))
torch.backends.cuda.matmul.allow_tf32 = False

uids = SPLIT["roles"][args.split]
by_ds = {}
for u in sorted(uids, key=lambda u: stable_int(f"{C1F['seeds']['selection']}|order|{u}")):
    by_ds.setdefault(SPLIT["meta"][u]["ds"], []).append(u)
order = []
while any(by_ds.values()):
    for d in sorted(by_ds):
        if by_ds.get(d):
            order.append(by_ds[d].pop(0))
order = order[:args.n_problems]


def pick_positions(u):
    p = SPLIT["positions"][u]
    pos, reg = p["pos"], p["region"]
    ans = [t for t, r in zip(pos, reg) if r == "answer"]
    rest = sorted([t for t, r in zip(pos, reg) if r != "answer"], key=lambda t: stable_int(f"{u}|{t}|posorder"))
    return sorted((ans[-1:] + rest)[:args.npos] if args.npos < len(pos) else pos)


from loopfold.engine import Engine, load_native  # noqa: E402

dt = {"fp32": torch.float32, "bf16": torch.bfloat16}[args.dtype]
model, tok = load_native(spec, depth=D, dtype=dt)
items = {}
for d in {SPLIT["meta"][u]["ds"] for u in order}:
    for it in load(d):
        items[it["uid"]] = it
prep, maxlen = [], 0
for u in order:
    pi = SPLIT["positions"][u]
    sp = pi.get("ref_split") or ("discovery" if args.split in ("fit", "cal") else "heldout")
    ds = SPLIT["meta"][u]["ds"]
    ref = None
    for f in sorted(glob.glob(f"{RAW}/e01/{pi['ref_tag']}/{args.model}/d{D}/{ds}_{sp}*.jsonl")):
        for l in open(f):
            if u in l:
                r = json.loads(l)
                if r["uid"] == u:
                    ref = r
    p_ids = build_prompt(tok, items[u], spec.family)
    g_ids = list(ref["gen_ids"]) if ref.get("gen_ids") is not None else tok(ref["text"], add_special_tokens=False)["input_ids"]
    prep.append((u, ref, p_ids + g_ids))
    maxlen = max(maxlen, len(p_ids) + len(g_ids))
T_eng = maxlen + 8
if getattr(model, "freqs_cis", None) is not None:
    T_eng = max(maxlen, min(T_eng, model.freqs_cis.shape[1]))
eng = Engine(spec, model, B=1, T=T_eng, D=D)


@torch.no_grad()
def eval_subsets(subsets):
    """mean over positions of KL/agree for each subset (list of sorted depth lists); returns per-position arrays"""
    KL = [[] for _ in subsets]
    AG = [[] for _ in subsets]
    for (u, ref, ids) in prep:
        pos = pick_positions(u)
        if spec.family == "huginn":
            eng.set_s0(0, ref["seed"])
        out = eng.prefill(0, torch.tensor(ids, dtype=torch.long), depth=D, capture_pos=pos)
        ST = out["states"].float()
        E = out.get("e")
        for jp, t in enumerate(pos):
            h0 = ST[0, jp]
            e_t = None if E is None else E[jp]
            X = h0[None].repeat(len(subsets), 1)
            for i in range(D):
                rows = [q for q, s in enumerate(subsets) if i in s]
                if rows:
                    X[rows] = eng.cand_core(0, t, i, X[rows].to(dt), e_t).float()
            ref_lg = eng.head(eng.cand_readout(0, t, ST[D, jp][None].to(dt))).float()
            lg = eng.head(eng.cand_readout(0, t, X.to(dt))).float()
            rl = torch.log_softmax(ref_lg, -1)
            lp = torch.log_softmax(lg, -1)
            kl = (rl.exp() * (rl - lp)).sum(-1)
            ag = lp.argmax(-1) == rl.argmax(-1)
            for q in range(len(subsets)):
                KL[q].append(float(kl[q]))
                AG[q].append(bool(ag[q]))
    return KL, AG


t0 = time.time()
res = {"model": args.model, "data": args.data, "split": args.split, "n_problems": len(prep), "npos": args.npos, "D": D}
refs = {}
if args.eval_paths:
    for part in args.eval_paths.split(";"):
        if part.strip():
            nm, body = part.split("=", 1)
            refs[nm] = V.parse_sched(body, D)["path"]
else:
    for nm, body in {"E1": "16:1/8:2/4:2/4:3", "R": "4:3/4:2/8:2/16:1", "E4": "16:1/8:2/4:2/4:2",
                     "P24": "24:1/4:2/1:1/1:1/1:1/1:1", "five": "16:1/8:1/4:1/4:2", "four": "16:1/12:1/4:2"}.items():
        if D == 32:
            try:
                refs[nm] = V.pruned_path(V.parse_sched(body, D), D)
            except (AssertionError, ValueError):
                pass
    for r_ in (1, 2, 3, 4, 6, 8, 12, 16, 24):
        if r_ < D:
            refs[f"suffix{r_}"] = list(range(D - r_, D))
    refs["full"] = list(range(D))
names = list(refs)
KL, AG = eval_subsets([refs[n] for n in names])
res["reference_paths"] = {n: {"path": refs[n], "size": len(refs[n]), "kl_mean": sum(KL[q]) / len(KL[q]),
                              "mismatch": 1 - sum(AG[q]) / len(AG[q]), "kl": KL[q], "agree": AG[q]}
                          for q, n in enumerate(names)}
if not args.eval_paths:
    if D <= 4:
        subs = [[i for i in range(D) if (b >> i) & 1] for b in range(1, 2 ** D)]
        KL, AG = eval_subsets(subs)
        res["all_subsets"] = [{"path": s, "size": len(s), "kl_mean": sum(KL[q]) / len(KL[q]),
                               "mismatch": 1 - sum(AG[q]) / len(AG[q]), "kl": KL[q], "agree": AG[q]}
                              for q, s in enumerate(subs)]
    else:
        cur = list(range(D))
        trace = []
        while len(cur) > args.min_size:
            cands = [[i for i in cur if i != drop] for drop in cur]
            KL, AG = eval_subsets(cands)
            means = [sum(k) / len(k) for k in KL]
            q = min(range(len(cands)), key=lambda z: means[z])
            dropped = [i for i in cur if i not in cands[q]]
            cur = cands[q]
            trace.append({"path": cur, "size": len(cur), "kl_mean": means[q], "mismatch": 1 - sum(AG[q]) / len(AG[q]),
                          "kl": KL[q], "agree": AG[q], "dropped": dropped,
                          "runner_up_kl": sorted(means)[1] if len(means) > 1 else None})
            print(f"  size {len(cur)} kl {means[q]:.4g} mm {trace[-1]['mismatch']:.3f} {time.time() - t0:.0f}s", flush=True)
        res["greedy"] = trace
res["sec"] = round(time.time() - t0, 1)
os.makedirs(os.path.dirname(args.out), exist_ok=True)
json.dump(res, open(args.out, "w"))
print("done", res["sec"])
