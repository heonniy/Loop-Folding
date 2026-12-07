"""C1F precision audit (Phase A): separate the ACCUMULATED bf16-fp32 drift from the LOCAL bf16 numerical error on the
same reference input, per model / depth / context position, and check the fp32 KL floor against fp64.

Per (uid, position t):
  accumulated  bf16 prefill (bf16 KV, bf16 recurrence) vs fp32 prefill: state rel error by depth, readout KL/top1 at
               every boundary (fp64 log-softmax/KL)
  local        the fp32 reference state h32_i cast to bf16 and run through ONE bf16 F_i with the fp32 reference prefix KV
               cast to bf16 (so context drift is excluded) vs the fp32 F_i output h32_{i+1}; cast-only error
               ||bf16(h32_i)-h32_i||; local readout: bf16 readout of bf16(h32_D) with the cast reference KV vs fp32
  context      bf16 F_i on bf16(h32_i) with the bf16 engine's OWN prefix KV (accumulated context drift, local input)
  zero control bf16 F_i(h16_i) vs h16_{i+1} for batch shapes R in --zero_rows (same dtype, same batch layout as F4)
  kl floor     fp32 log-softmax KL vs fp64 log-softmax KL of the same fp32 logits pairs (bf16 vs fp32 readouts)
TF32 disabled. Restartable per uid (UidStore).

python scripts/c1f_precision.py --model ouro14t --n_problems 40 --npos 4 --tag prec
"""
import argparse
import glob
import json
import os
import random
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from loopfold.registry import MODELS  # noqa: E402
from loopfold.data import load, build_prompt, stable_int  # noqa: E402
from loopfold.c1f import UidStore, config_hash, nrm, PROTOCOL  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
PLAN = json.load(open(f"{ROOT}/configs/c1f_plan.json"))
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--split", default="fit")
ap.add_argument("--n_problems", type=int, default=40)
ap.add_argument("--npos", type=int, default=4)
ap.add_argument("--zero_rows", default="1,64,256")
ap.add_argument("--shard", default="0/1")
ap.add_argument("--tag", default="prec")
ap.add_argument("--dry-run", action="store_true")
args = ap.parse_args()
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

RAW = os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw"))
spec = MODELS[args.model]
D = spec.d_ref
SPLIT = json.load(open(f"{ROOT}/configs/c1f/split_{args.model}.json"))
ZR = [int(x) for x in args.zero_rows.split(",")]

uids = SPLIT["roles"][args.split]
by_ds = {}
for u in sorted(uids, key=lambda u: stable_int(f"{PLAN['seeds']['selection']}|order|{u}")):
    by_ds.setdefault(SPLIT["meta"][u]["ds"], []).append(u)
order = []
while any(by_ds.values()):
    for d in PLAN["datasets"]:
        if by_ds.get(d):
            order.append(by_ds[d].pop(0))
order = order[:args.n_problems]
k_sh, n_sh = map(int, args.shard.split("/"))
mine = [u for u in order if stable_int(u) % n_sh == k_sh]


def pick_positions(u):  # identical rule to c1f_probe.py (subset of the probe positions)
    p = SPLIT["positions"][u]
    pos, reg = p["pos"], p["region"]
    ans = [t for t, r in zip(pos, reg) if r == "answer"]
    rest = sorted([t for t, r in zip(pos, reg) if r != "answer"], key=lambda t: stable_int(f"{u}|{t}|posorder"))
    return sorted((ans[-1:] + rest)[:args.npos] if args.npos < len(pos) else pos)


cfg = {"protocol": PROTOCOL, "kind": "precision_audit", "model": args.model, "revision": spec.revision,
       "split": args.split, "n_problems": args.n_problems, "npos": args.npos, "zero_rows": ZR,
       "tf32": {"matmul": torch.backends.cuda.matmul.allow_tf32, "cudnn": torch.backends.cudnn.allow_tf32}}
CH = config_hash(cfg)
store = UidStore(f"{RAW}/c1f/{PROTOCOL}/{args.split}/{args.model}/precision_{args.tag}", CH)
todo = [u for u in mine if not store.is_done(u)]
print(json.dumps({"model": args.model, "config_hash": CH, "store": store.root, "todo": len(todo),
                  "this_shard": len(mine)}), flush=True)
json.dump(cfg, open(f"{store.root}/config_{CH}.json", "w"), indent=1, sort_keys=True)
if args.dry_run or not todo:
    print("ALLDONE (nothing to do)" if not todo else "dry-run")
    sys.exit(0)

from loopfold.engine import Engine, load_native  # noqa: E402

m32, tok = load_native(spec, depth=D, dtype=torch.float32)
m16, _ = load_native(spec, depth=D, dtype=torch.bfloat16)
for m in (m32, m16):
    for p_ in m.parameters():
        p_.requires_grad_(False)
items = {}
for d in {SPLIT["meta"][u]["ds"] for u in todo}:
    for it in load(d):
        items[it["uid"]] = it
prepared, maxlen = [], 0
for u in todo:
    tag = SPLIT["positions"][u]["ref_tag"]
    sp = "discovery" if args.split in ("fit", "cal") else "heldout"
    ds = SPLIT["meta"][u]["ds"]
    ref = None
    for f in sorted(glob.glob(f"{RAW}/e01/{tag}/{args.model}/d{D}/{ds}_{sp}*.jsonl")):
        for l in open(f):
            if u in l:
                try:
                    r = json.loads(l)
                except json.JSONDecodeError:
                    continue
                if r["uid"] == u:
                    ref = r
    p_ids = build_prompt(tok, items[u], spec.family)
    g_ids = list(ref["gen_ids"]) if ref.get("gen_ids") is not None else tok(ref["text"], add_special_tokens=False)[
        "input_ids"]
    prepared.append((u, ref, p_ids, g_ids))
    maxlen = max(maxlen, len(p_ids) + len(g_ids))
e32 = Engine(spec, m32, B=1, T=maxlen + 8, D=D)
e16 = Engine(spec, m16, B=1, T=maxlen + 8, D=D)
BUFS = ("Kpre", "Vpre", "Kpost", "Vpost", "Kcore", "Vcore")


def c16(e):
    return None if e is None else e.to(torch.bfloat16)


def kl_pair(ref_logits, logits):
    """KL(p_ref||p) per row: fp32 log-softmax and fp64 log-softmax of the same logits"""
    r32, l32 = torch.log_softmax(ref_logits.float(), -1), torch.log_softmax(logits.float(), -1)
    r64, l64 = torch.log_softmax(ref_logits.double(), -1), torch.log_softmax(logits.double(), -1)
    k32 = (r32.exp() * (r32 - l32)).sum(-1)
    k64 = (r64.exp() * (r64 - l64)).sum(-1)
    return k32.tolist(), k64.tolist()


t_all = time.time()
for n_done, (u, ref, p_ids, g_ids) in enumerate(prepared):
    t0 = time.time()
    ids = torch.tensor(p_ids + g_ids, dtype=torch.long)
    pos = pick_positions(u)
    if spec.family == "huginn":
        e32.set_s0(0, ref["seed"])
        e16.set_s0(0, ref["seed"])
    rows = []
    with torch.no_grad():
        o32 = e32.prefill(0, ids, depth=D, capture_pos=pos)
        o16 = e16.prefill(0, ids, depth=D, capture_pos=pos)
        S32, S16 = o32["states"].float(), o16["states"].float()
        E32, E16 = o32.get("e"), o16.get("e")
        own16 = {b: getattr(e16, b).clone() for b in BUFS}
        for j, t in enumerate(pos):
            H32, H16 = S32[:, j], S16[:, j]
            et32 = None if E32 is None else E32[j]
            et16 = None if E16 is None else E16[j]
            L32 = e32.head(e32.cand_readout(0, t, H32))  # [D+1,V] fp32 readouts at every boundary
            L16 = e16.head(e16.cand_readout(0, t, H16))  # accumulated bf16 path
            acc_k32, acc_k64 = kl_pair(L32, L16)
            acc_agree = (L16.argmax(-1) == L32.argmax(-1)).tolist()
            # context-drift path: bf16 F_i(bf16(h32_i)) with the bf16 engine's own prefix KV
            ctx_err = [float(nrm(e16.cand_core(0, t, i, H32[i:i + 1], c16(et32)).float()[0] - H32[i + 1]) / nrm(H32[i + 1]))
                       for i in range(D)]
            # zero control in bf16 for several batch shapes (own bf16 states)
            zc = {}
            for R in ZR:
                zc[R] = [float(nrm(e16.cand_core(0, t, i, H16[i:i + 1].expand(R, -1), et16).float()[0] - H16[i + 1]) /
                               nrm(H16[i + 1])) for i in range(D)]
            rows.append({"uid": u, "pos": t, "ctx_len": t + 1, "j": j})
            rows[-1].update(acc_state_rel=(nrm(H16 - H32) / nrm(H32)).tolist(), acc_kl32=acc_k32, acc_kl64=acc_k64,
                            acc_agree=acc_agree, ctx_local_rel=ctx_err, zero_ctrl_bf16=zc,
                            cast_rel=(nrm(H32.to(torch.bfloat16).float() - H32) / nrm(H32)).tolist(),
                            h32_norm=nrm(H32).tolist(), upd32_rel=(nrm(H32[1:] - H32[:-1]) / nrm(H32[:-1])).tolist())
        # local path: reference fp32 prefix KV cast into the bf16 engine
        for b in BUFS:
            getattr(e16, b).copy_(getattr(e32, b).to(torch.bfloat16))
        for j, t in enumerate(pos):
            H32 = S32[:, j]
            et32 = None if E32 is None else E32[j]
            loc = [float(nrm(e16.cand_core(0, t, i, H32[i:i + 1], c16(et32)).float()[0] - H32[i + 1]) / nrm(H32[i + 1]))
                   for i in range(D)]
            L32 = e32.head(e32.cand_readout(0, t, H32[D:D + 1]))
            L16 = e16.head(e16.cand_readout(0, t, H32[D:D + 1]))
            k32, k64 = kl_pair(L32, L16)
            rows[j].update(local_rel=loc, local_readout_kl32=k32[0], local_readout_kl64=k64[0],
                           local_readout_agree=bool(L16.argmax(-1)[0] == L32.argmax(-1)[0]))
        for b in BUFS:  # restore the bf16 engine's own cache
            getattr(e16, b).copy_(own16[b])
    for r_ in rows:
        r_.update(model=args.model, ds=SPLIT["meta"][u]["ds"], group=SPLIT["group"][u], split=args.split)
    m = store.write(u, rows, expected_rows=len(rows), extra={"positions": pos, "sec": round(time.time() - t0, 2)})
    print(f"  {n_done + 1}/{len(prepared)} {u} pos={pos} {m['sec']}s total={time.time() - t_all:.0f}s", flush=True)
print("ALLDONE", round(time.time() - t_all, 1))
