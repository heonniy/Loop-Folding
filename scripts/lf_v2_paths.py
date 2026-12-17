"""lf_v2 reduced-path baselines, closed loop on their own cache (teacher-forced reference text, BF16).
A path is a list of R depths that are applied one after another to the current token; every executed depth reads and writes only its
own bank, exactly (x_in of the step = input of its K/V). Prompt banks come from the native full-depth prefill. Paths of equal R are
batched. Special paths: first R depths (= native reduced depth), last R depths, and the endpoint dependency path of a cold Jacobi
schedule with S = W (corrop_v3.pruned_path). One sequential call per round, batch one: the cost of a path with R depths is never above
a folding schedule with R rounds.
python scripts/lf_v2_paths.py --model huginn --panel nat --role dev --n_docs 32 --N 192 --bd 8 --paths 'f8=f8;l8=l8;p82=8:2+;x=@0,4,8' --tag T
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, f"{ROOT}/src")
from loopfold import corrop_v3 as V  # noqa: E402
from loopfold import lf_v2_kv as LK  # noqa: E402
from loopfold import policy_v1_docs as PD  # noqa: E402
from loopfold.c1f import config_hash  # noqa: E402
from loopfold.data import stable_int  # noqa: E402
from loopfold.registry import MODELS  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--panel", default="nat")
ap.add_argument("--role", default="dev")
ap.add_argument("--split", default="lf_v2")
ap.add_argument("--n_docs", type=int, default=32)
ap.add_argument("--skip_docs", type=int, default=0)
ap.add_argument("--P", type=int, default=256)
ap.add_argument("--N", type=int, default=192)
ap.add_argument("--bd", type=int, default=8)
ap.add_argument("--paths", required=True)
ap.add_argument("--exp", default="paths")
ap.add_argument("--tag", required=True)
args = ap.parse_args()
RAW = os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw"))
spec = MODELS[args.model]
D, FAM = spec.d_ref, spec.family


def parse(s):
    if s[0] == "@":
        return [int(x) for x in s[1:].split(",")]
    if s[0] in "fl" and s[1:].isdigit():
        r = int(s[1:])
        return list(range(r)) if s[0] == "f" else list(range(D - r, D))
    p = V.pruned_path(V.parse_sched(s, D), D)
    assert p is not None, f"no endpoint path for {s}"
    return p


PATHS = {x.split("=")[0]: parse(x.split("=")[1]) for x in args.paths.split(";") if x}
NAMES = list(PATHS)
by_r = {}
for nm, p in PATHS.items():
    by_r.setdefault(len(p), []).append(nm)
SPLIT = json.load(open(f"{ROOT}/configs/{args.split}/splits/docs.json"))
docs = SPLIT["roles"]["nat" if args.panel == "nat" else "gsm"][args.role][args.skip_docs:args.skip_docs + args.n_docs]
cfg = dict(vars(args), protocol="lf-v2-paths", revision=spec.revision, split_sha=SPLIT["roles_sha256"][:16], path_list=PATHS, runner_version=1,
           code=hashlib.sha256(open(__file__, "rb").read()).hexdigest()[:16])
CH = config_hash(cfg)
OUT = f"{RAW}/lf_v2/{args.exp}/{args.model}/{args.panel}_{args.role}/{args.tag}"
os.makedirs(OUT, exist_ok=True)
json.dump(cfg, open(f"{OUT}/config_{CH}.json", "w"), indent=1, sort_keys=True)
from loopfold.engine import Engine, load_native  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False
model, tok = load_native(spec, depth=D, dtype=torch.bfloat16)
model.requires_grad_(False)
prepared = []
for u in docs:
    p, t, _ = PD.doc_ids(tok, u, args.panel, FAM, P=args.P, N=args.N + 1)
    if len(t) >= 24:
        prepared.append((u, p, t))
prepared.sort(key=lambda r: len(r[2]))
batches = [prepared[i:i + args.bd] for i in range(0, len(prepared), args.bd)]
t_all = time.time()


class Run:
    """rows = paths of equal length x documents"""

    def __init__(self, names, N, b, T, plen):
        self.names, self.R, self.b = names, len(PATHS[names[0]]), b
        self.E = E = Engine(spec, model, B=len(names) * b, T=T, D=self.R)
        for q in (E.Kpre, E.Vpre, E.Kcore, E.Vcore, E.Kpost, E.Vpost):
            q.zero_()
        L = max(plen)
        for n, nm in enumerate(names):
            r = slice(n * b, (n + 1) * b)
            if FAM == "huginn":
                E.s0[r] = N.s0
            for x, y in ((E.Kpre, N.Kpre), (E.Vpre, N.Vpre), (E.Kpost, N.Kpost), (E.Vpost, N.Vpost)):
                x[:, r, :, :L] = y[:, :, :, :L]
            for j, i in enumerate(PATHS[nm]):
                E.Kcore[:, j, r, :, :L] = N.Kcore[:, i, :, :, :L]
                E.Vcore[:, j, r, :, :L] = N.Vcore[:, i, :, :, :L]

    def step(self, ids, pos, kmax):
        E = self.E
        h, e, (ctx, posids, pe) = LK.Rig.begin(None, E, ids.repeat(len(self.names)), pos.repeat(len(self.names)), kmax)
        for j in range(self.R):
            h = E.core(j, h[:, None].to(E.dtype), e, posids, ctx, pe)[:, 0].float()
        return h, E.head(E.post_hidden(h[:, None].to(E.dtype), posids, ctx, pe)[:, 0])


for bi, batch in enumerate(batches):
    fn = f"{OUT}/b{bi:03d}_{CH}.npz"
    if os.path.exists(fn):
        continue
    t0, b = time.time(), len(batch)
    n_tok = max(len(t) for _, _, t in batch) - 1
    plen = [len(p) for _, p, _ in batch]
    T = max(plen) + n_tok + 2
    runs = N = None
    torch.cuda.empty_cache()
    N = Engine(spec, model, B=b, T=T, D=D)
    for q in (N.Kpre, N.Vpre, N.Kcore, N.Vcore, N.Kpost, N.Vpost):
        q.zero_()
    tgt, val = torch.zeros(b, n_tok + 1, dtype=torch.long), torch.zeros(b, n_tok, dtype=torch.bool)
    for d, (u, p, t) in enumerate(batch):
        tgt[d, :len(t)] = torch.tensor(t)
        val[d, :len(t) - 1] = True
        N.set_s0(d, stable_int(f"pv1seed|{u}") % (2 ** 31))  # same initial state table as lf_v2_kv.py
        N.prefill(d, torch.tensor(p), depth=D)
    tgt, val, pos0 = tgt.cuda(), val.cuda(), torch.tensor(plen, device="cuda")
    runs = [Run(v, N, b, T, plen) for _, v in sorted(by_r.items())]
    order = [NAMES.index(nm) for r in runs for nm in r.names]
    A = len(NAMES)
    R = {k: torch.zeros(A, b, n_tok, device="cuda") for k in ("kl", "nll", "agree")}
    R["hid"] = torch.zeros(A, b, n_tok, 1, device="cuda")
    R["nat_nll"] = torch.zeros(b, n_tok, device="cuda")
    with torch.no_grad():
        for k in range(n_tok):
            pos, ids, nxt = pos0 + k, tgt[:, k], tgt[:, k + 1]
            if not bool(val[:, k].any()):
                break
            kmax = int(pos.max()) + 1
            h, e, (ctx, posids, pe) = LK.Rig.begin(None, N, ids, pos, kmax)
            for i in range(D):
                h = N.core(i, h[:, None].to(N.dtype), e, posids, ctx, pe)[:, 0].float()
            lpn = torch.log_softmax(N.head(N.post_hidden(h[:, None].to(N.dtype), posids, ctx, pe)[:, 0]), -1)
            pn = lpn.exp()
            R["nat_nll"][:, k] = -lpn.gather(-1, nxt[:, None])[:, 0]
            z = [r.step(ids, pos, kmax) for r in runs]
            x = torch.cat([y[0].view(len(r.names), b, -1) for y, r in zip(z, runs)])
            lp = torch.log_softmax(torch.cat([y[1].view(len(r.names), b, -1) for y, r in zip(z, runs)]), -1)
            o = torch.tensor(order, device="cuda")
            R["kl"][o, :, k] = (pn * (lpn - lp)).sum(-1)
            R["nll"][o, :, k] = -lp.gather(-1, nxt.view(1, b, 1).expand(A, b, 1))[..., 0]
            R["agree"][o, :, k] = (lp.argmax(-1) == lpn.argmax(-1)).float()
            R["hid"][o, :, k, 0] = (x - h).norm(dim=-1) / h.norm(dim=-1)
    out = {q: v.float().cpu().numpy() for q, v in R.items()}
    out.update(valid=val.cpu().numpy(), uids=np.array([u for u, _, _ in batch]), arms=np.array(NAMES))
    np.savez_compressed(fn + ".tmp.npz", **out)
    os.replace(fn + ".tmp.npz", fn)
    v_ = out["valid"]
    assert np.isfinite(out["kl"][:, v_]).all()
    print(f"[{bi + 1}/{len(batches)}] b={b} n={n_tok} {time.time() - t0:.0f}s " + " ".join(f"{a}:{out['kl'][n][v_].mean():.2e}/{(out['nll'][n] - out['nat_nll'])[v_].mean():+.1e}" for n, a in enumerate(NAMES)), flush=True)
print("ALLDONE", round(time.time() - t_all, 1), flush=True)
