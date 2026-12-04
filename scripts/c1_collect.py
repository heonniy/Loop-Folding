"""Category 1 native tier: teacher-force the model's own reference generation (greedy at d_ref, from E0-1) with
the exact full-depth prefix cache, and record for sampled decode positions all native recurrent boundary states
h_0..h_D plus native readout metrics at every boundary (exact full-vocabulary KL in fp32).

One safetensors file per problem (resumable) + one JSONL metadata row per problem.

python scripts/c1_collect.py --model ouro14t --source pilot --sets smallmath:discovery,gsmp:discovery \
    --shard 0/2 --tag native_disc
"""
import argparse
import glob
import hashlib
import json
import os
import re
import sys
import time

import torch
from safetensors.torch import save_file

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from loopfold.registry import MODELS  # noqa: E402
from loopfold.engine import Engine, load_native  # noqa: E402
from loopfold.data import load, build_prompt, stable_int  # noqa: E402
from loopfold.c1 import METRICS, answer_span, piece_offsets, readout_metrics, sample_positions, token_type  # noqa

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--source", default="pilot", help="E0-1 tag holding the d_ref reference generations")
ap.add_argument("--sets", required=True, help="ds:split[:limit],...")
ap.add_argument("--shard", default="0/1")
ap.add_argument("--tag", default="native")
ap.add_argument("--npos", type=int, default=128)
ap.add_argument("--T", type=int, default=0, help="engine context (0: max needed)")
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

RAW = os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw"))
spec = MODELS[args.model]
D = spec.d_ref
k_sh, n_sh = map(int, args.shard.split("/"))
model, tok = load_native(spec, depth=D)
out_dir = f"{RAW}/c1/{args.tag}/{args.model}"
os.makedirs(out_dir, exist_ok=True)
meta_path = f"{out_dir}/meta_shard{k_sh}of{n_sh}.jsonl"
done = set()
if os.path.exists(meta_path):
    done = {json.loads(l)["uid"] for l in open(meta_path)}
special_ids = set(tok.all_special_ids)

work = []
for part in args.sets.split(","):
    f = part.split(":")
    ds, split = f[0], f[1]
    lim = int(f[2]) if len(f) > 2 else None
    items = {x["uid"]: x for x in load(ds)}
    recs = list({r["uid"]: r for pth in sorted(glob.glob(f"{RAW}/e01/{args.source}/{args.model}/d{D}/{ds}_{split}*.jsonl"))
                 for r in map(json.loads, open(pth))}.values())  # unsharded + sharded/reverse outputs
    recs.sort(key=lambda r: r["uid"])
    if lim:
        recs = recs[:lim]
    for r in recs:
        if stable_int(r["uid"]) % n_sh == k_sh and r["uid"] not in done:
            work.append((items[r["uid"]], r))
print(f"[{args.model}] {len(work)} problems to collect (done {len(done)})", flush=True)

maxlen = 0
prepared = []
for item, r in work:
    p_ids = build_prompt(tok, item, spec.family)
    if r.get("gen_ids") is not None:
        g_ids, reenc_ok = list(r["gen_ids"]), True
    else:  # legacy record without ids: re-encode the decoded text and check the round trip
        g_ids = tok(r["text"], add_special_tokens=False)["input_ids"]
        reenc_ok = tok.decode(g_ids, skip_special_tokens=False) == r["text"]
    if len(g_ids) < 2:
        continue
    prepared.append((item, r, p_ids, g_ids, reenc_ok))
    maxlen = max(maxlen, len(p_ids) + len(g_ids))
T = args.T or maxlen + 8
eng = Engine(spec, model, B=1, T=T, D=D)
print(f"engine T={T}", flush=True)
gate = getattr(getattr(model, "model", None), "early_exit_gate", None) if spec.family == "ouro" else None

fh = open(meta_path, "a")
t_all = time.time()
for n_done, (item, r, p_ids, g_ids, reenc_ok) in enumerate(prepared):
    t0 = time.time()
    uid = r["uid"]
    ids = p_ids + g_ids
    P, G = len(p_ids), len(g_ids)
    pieces, offs = piece_offsets(tok, g_ids)
    span = answer_span("".join(pieces), "mcq" if item["ds"] == "mmlupro" else "math")
    ans_tok = []
    if span:  # generated-token index k -> decode position predicting it is P-1+k
        ans_tok = [P - 1 + k for k, o in enumerate(offs) if span[0] <= o < span[1]]
    seed = args.seed + stable_int(uid + "|" + args.model)
    pos, regions = sample_positions(P, G, ans_tok, seed, n=args.npos)
    if spec.family == "huginn":
        eng.set_s0(0, r["seed"])
    out = eng.prefill(0, torch.tensor(ids, dtype=torch.long), depth=D, capture_pos=pos)
    states = out["states"]  # [D+1, n, H] bf16 (exact boundary states of the teacher-forced reference)
    M, TI, TL = [], [], []
    for j, t in enumerate(pos):
        lg = eng.head(eng.cand_readout(0, t, states[:, j]))  # [D+1, V] fp32
        mt, ti, tl = readout_metrics(lg, target=ids[t + 1], ref_index=-1)
        M.append(mt); TI.append(ti); TL.append(tl)
    tens = {"states": states.contiguous().cpu(), "metrics": torch.stack(M).contiguous(),
            "topk_ids": torch.stack(TI).contiguous(), "topk_lp": torch.stack(TL).contiguous(),
            "pos": torch.tensor(pos, dtype=torch.int32), "ids": torch.tensor(ids, dtype=torch.int32)}
    if out.get("e") is not None:
        tens["e"] = out["e"].contiguous().cpu()
    if gate is not None:
        tens["gate_logit"] = gate(states[1:]).float().squeeze(-1).cpu().contiguous()  # [D, n]
    fn = re.sub(r"[^A-Za-z0-9_.-]", "_", uid) + ".safetensors"
    save_file(tens, f"{out_dir}/{fn}")
    digest = hashlib.sha256(open(f"{out_dir}/{fn}", "rb").read()).hexdigest()[:16]
    tgt = [ids[t + 1] for t in pos]
    cur = [ids[t] for t in pos]
    m_ref = torch.stack(M)[:, -1]
    rec = {"uid": uid, "ds": item["ds"], "split": r["split"], "stratum": item["stratum"], "group": item.get("group"),
           "model": args.model, "revision": spec.revision, "depth": D, "source": args.source,
           "correct": r["grade"]["correct"], "status": r["grade"]["status"], "finish": r["finish"],
           "P": P, "G": G, "n_pos": len(pos), "pos": pos, "region": regions,
           "target_type": ["answer" if rg == "answer" else token_type(tok.decode([x]), x in special_ids)
                           for x, rg in zip(tgt, regions)],
           "target_id": tgt, "cur_id": cur, "reencode_ok": reenc_ok, "had_gen_ids": r.get("gen_ids") is not None,
           "ref_top1_eq_target": float(m_ref[:, METRICS.index("top1_eq_target")].mean()),
           "seed_pos": seed, "seed_s0": r.get("seed"), "dtype": "bf16", "metrics_dtype": "fp32",
           "state_shape": list(states.shape), "bytes": os.path.getsize(f"{out_dir}/{fn}"), "file": fn,
           "sha256_16": digest, "sec": round(time.time() - t0, 2)}
    fh.write(json.dumps(rec) + "\n"); fh.flush()
    if n_done % 20 == 0:
        print(f"  {n_done}/{len(prepared)} {uid} P={P} G={G} n={len(pos)} ref_top1==tgt "
              f"{rec['ref_top1_eq_target']:.3f} {rec['sec']}s total {time.time() - t_all:.0f}s", flush=True)
fh.close()
print("ALLDONE", time.time() - t_all)
