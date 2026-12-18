"""lf_v4 Phase 3 (D4 models): on-policy traces of the two-round executor (Rig4.run_r2) for fitting cheap predictors and
terminal combiners. The rollout is the deployable arm (own approximate cache, --profile/--key; default all-zero = the
'1:1/3:1' path). On every --every-th scored token, under the SAME history, the script also evaluates (scratch slots that
are not retained banks only):
  probes  F_1(h0), F_2(h0)            (what round 1 could compute in parallel)
  oracle  h3 = F_2(h2), h4 = F_2(h3)  (exact continuation of the exact h2; F_2 and F_3 read the same bank under the
                                       V4 primary maps, so slot 2 is used and the committed K/V is untouched)
and stores (fp16): h0, h1, h2, h3, h4, the arm's p3 / y4 / final, the probe outputs, the previous token's committed states,
the native full-KV final state and native log-probs (for KL screening of candidate combiners; Ouro has no output
section, so a candidate final state is read out offline with the LM head).
python scripts/lf_v4_r2collect.py --model ouro14t --panel nat --role fit --n_docs 32 --tag c0
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from loopfold.registry import MODELS  # noqa: E402
from loopfold.data import stable_int  # noqa: E402
from loopfold.c1f import config_hash  # noqa: E402
from loopfold import policy_v1_docs as PD  # noqa: E402
from loopfold.lf_v3_engine import parse_map  # noqa: E402
from loopfold.lf_v4_engine import PhysEngine4 as PhysEngine  # noqa: E402
from loopfold.lf_v4_rig import Arm4, Rig4  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--panel", required=True, choices=["nat", "sol"])
ap.add_argument("--role", default="fit")
ap.add_argument("--n_docs", type=int, default=32)
ap.add_argument("--skip_docs", type=int, default=0)
ap.add_argument("--P", type=int, default=256)
ap.add_argument("--N", type=int, default=256)
ap.add_argument("--every", type=int, default=4)
ap.add_argument("--map", default="primary")
ap.add_argument("--profile", default="")
ap.add_argument("--key", default="")
ap.add_argument("--bd", type=int, default=8)
ap.add_argument("--exp", default="p3")
ap.add_argument("--tag", required=True)
args = ap.parse_args()

RAW = os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw"))
spec = MODELS[args.model]
D, FAM = spec.d_ref, spec.family
assert D == 4
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
SPLIT = json.load(open(f"{ROOT}/configs/lf_v4/splits/docs.json"))
docs = SPLIT["roles"]["nat" if args.panel == "nat" else "gsm"][args.role][args.skip_docs:args.skip_docs + args.n_docs]
PRIMARY = {"ouro": "0_1_3_3", "dory": "last"}
MAPL = parse_map(PRIMARY[FAM] if args.map == "primary" else args.map, D, FAM)
assert MAPL[2] == MAPL[3], "the oracle uses slot 2 for F_2/F_3: they must read the same bank"
PROF = {"r2": {}}
if args.profile:
    PROF["r2"] = torch.load(os.path.expandvars(args.profile), map_location="cpu", weights_only=False)["r2"]
cfg = dict(vars(args), protocol="lf-v4-r2collect", revision=spec.revision, split_sha=SPLIT["roles_sha256"][:16], map_list=MAPL, v=1)
CH = config_hash(cfg)
OUT = f"{RAW}/lf_v4/{args.exp}/{args.model}/{args.panel}_{args.role}/{args.tag}"
os.makedirs(OUT, exist_ok=True)
json.dump(cfg, open(f"{OUT}/config_{CH}.json", "w"), indent=1, sort_keys=True)
from loopfold.engine import Engine, load_native  # noqa: E402

model, tok = load_native(spec, depth=D, dtype=torch.bfloat16)
model.requires_grad_(False)
for k_, v_ in PROF["r2"].items():
    for grp in ("a3", "a2", "c"):
        PROF["r2"][k_][grp] = {f: (c if isinstance(c, float) else c.float().cuda()) for f, c in v_.get(grp, {}).items()}
prepared = []
for u in docs:
    p, t, _ = PD.doc_ids(tok, u, args.panel, FAM, P=args.P, N=args.N + 1)
    if len(t) >= 24:
        prepared.append((u, p, t))
prepared.sort(key=lambda r: len(r[2]))
batches = [prepared[i:i + args.bd] for i in range(0, len(prepared), args.bd)]
t_all = time.time()
for bi, batch in enumerate(batches):
    fn = f"{OUT}/b{bi:03d}_{CH}.pt"
    if os.path.exists(fn):
        continue
    t0 = time.time()
    b = len(batch)
    n_tok = max(len(t) for _, _, t in batch) - 1
    T = max(len(p) for _, p, _ in batch) + n_tok + 3
    torch.cuda.empty_cache()
    E = PhysEngine(spec, model, B=b, T=T, D=D, bank_map=MAPL)
    N = Engine(spec, model, B=b, T=T, D=D)
    for q_ in (N.Kpre, N.Vpre, N.Kcore, N.Vcore, N.Kpost, N.Vpost):
        q_.zero_()
    rig = Rig4(E, [(0, 1, 1, 1)], [Arm4("x=r2" + (":" + args.key if args.key else ""))], profile=PROF)
    plen = torch.tensor([len(p) for _, p, _ in batch], device="cuda")
    tgt = torch.zeros(b, n_tok + 1, dtype=torch.long)
    val = torch.zeros(b, n_tok, dtype=torch.bool)
    for d_, (_, p, t) in enumerate(batch):
        tgt[d_, :len(t)] = torch.tensor(t)
        val[d_, :len(t) - 1] = True
    tgt, val = tgt.cuda(), val.cuda()
    recs = []
    kl_arm = torch.zeros(b, n_tok, device="cuda")
    with torch.no_grad():
        for d_, (u, p, _) in enumerate(batch):
            N.prefill(d_, torch.tensor(p), depth=D)
        Lp = int(plen.max())
        ptok = torch.zeros(b, Lp, dtype=torch.long, device="cuda")
        for d_, (_, p, _) in enumerate(batch):
            ptok[d_, :len(p)] = torch.tensor(p)
        prevs = None
        for s in range(Lp):
            act = plen > s
            _, hsp = E.step(ptok[:, s], kmax=s + 1, active=act, capture=True)
            last = (plen - 1 == s)
            prevs = hsp.float() if prevs is None else torch.where(last[None, :, None], hsp.float(), prevs)
        assert torch.equal(E.pos, plen)
        rig.prev = prevs
        for k in range(n_tok):
            pos = plen + k
            kmax = int(pos.max()) + 1
            ids, nxt, w = tgt[:, k], tgt[:, k + 1], val[:, k]
            if not bool(w.any()):
                break
            lgn, hsn = N.decode(ids, capture=True)
            lpn = torch.log_softmax(lgn.float(), -1)
            h0, e, c = rig.begin(ids, pos, kmax)
            sample = k % args.every == 0
            if sample:
                pr = rig.group(1, h0[None].repeat(2, 1, 1), e, pos, kmax, oracle=True)  # F_1(h0), F_2(h0) (slots 1, 2)
                prevk = rig.prev.clone()
            res = rig.run_r2(h0, e, pos, kmax, collect=sample)
            lp = torch.log_softmax(rig.readout(res["final"], c).float(), -1)
            kl_arm[:, k] = (lpn.exp() * (lpn - lp)).sum(-1)
            if sample:
                v = res["vec"]
                h3 = rig.group(2, v["h2"][None], e, pos, kmax, oracle=True)[0]
                h4 = rig.group(2, h3[None], e, pos, kmax, oracle=True)[0]
                lp4 = torch.log_softmax(rig.readout(h4, c).float(), -1)
                rec = {"k": k, "w": w.cpu(), "H0": pr[0].half().cpu(), "G0": pr[1].half().cpu(), "h3": h3.half().cpu(), "h4": h4.half().cpu(),
                       "final": res["final"].half().cpu(), "hn4": hsn[-1].half().cpu(), "prev": prevk[1:].half().cpu(),
                       "lpn": lpn.half().cpu(), "nxt": nxt.cpu(),
                       "kl_arm": kl_arm[:, k].cpu(), "kl_seq": (lpn.exp() * (lpn - lp4)).sum(-1).cpu()}
                for q in ("h0", "h1", "h2", "y4", "p3", "y3", "p2"):
                    if q in v:
                        rec[q] = v[q].half().cpu()
                recs.append(rec)
            rig.commit(res, e, c[1])
            E.pos += 1
    torch.save({"recs": recs, "uids": [u for u, _, _ in batch], "kl_arm": kl_arm.cpu(), "valid": val.cpu()}, fn + ".tmp")
    os.replace(fn + ".tmp", fn)
    v_ = val
    ks = torch.cat([r["kl_seq"][r["w"]] for r in recs]).mean().item()  # valid rows only
    print(f"[{bi + 1}/{len(batches)}] b={b} n={n_tok} {time.time() - t0:.0f}s samples={len(recs)} KL arm={kl_arm[v_].mean().item():.3e} "
          f"KL exact-continuation(same hist)={ks:.3e}", flush=True)
    E.close()
    del E, N, rig
    torch.cuda.empty_cache()
json.dump({"sec": time.time() - t_all}, open(f"{OUT}/done_{CH}.json", "w"))
print("ALLDONE", round(time.time() - t_all, 1), flush=True)
