"""lf_v6 training gate: fit the standalone Ouro two-round predictor (src/loopfold/lf_v6_net.py) on teacher dumps.

Data: lf_v6_roll dumps of the probe-augmented executor ('d4:cd' or 'd4:nnd', fit role only), rows
  0 h0, 1 h1, 2 a10 = F1(h0), 3 a30 = F3(h0), 4 h2, 5 y3, 6 y4, 7 p2, 8 p3, 9..12 q1..q4 (previous committed), 13..17 ref x0..x4
The teacher x2, x3 is the same-map sequential trajectory of the SAME token under the SAME (own, approximate) history.
Loss (recovery-weighted, from the V6 displacement sweep): e_k = p_k - x_k split along the deployed direction
u_k = (h1 - x_k)/||h1 - x_k|| (cheap: moving along the trajectory toward an earlier state) and orthogonal to it (harmful):
  L = sum_k (|e.u|^2 + lam_perp |e_perp|^2) / ||h1 - x_k||^2     ('mse' loss: lam_perp = 1)
Documents are split into train / validation by uid (early stopping on validation). Backbone weights are never loaded for
gradient; only the output-norm weight g (retraction) is read.
python scripts/lf_v6_train_pred.py --model ouro14t --data '$LF_RAW/lf_v6/gate/ouro14t/*_fit/g_cd_*' --out $LF_RAW/lf_v6/gate/ckpt/ouro14t_a.pt
"""
import argparse
import glob
import hashlib
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from loopfold.lf_v6_net import Pred, FEATS  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--data", required=True, help="comma-separated globs of store directories")
ap.add_argument("--out", required=True)
ap.add_argument("--r", type=int, default=256)
ap.add_argument("--depth", type=int, default=2)
ap.add_argument("--lam_perp", type=float, default=4.0)
ap.add_argument("--loss", default="dir", choices=["dir", "mse"])
ap.add_argument("--feats", default=",".join(FEATS))
ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--wd", type=float, default=0.01)
ap.add_argument("--bs", type=int, default=1024)
ap.add_argument("--val", type=float, default=0.15)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()
torch.manual_seed(args.seed)
t0 = time.time()
rows, uids, files = [], [], []
for g_ in args.data.split(","):
    for d in sorted(glob.glob(os.path.expandvars(g_))):
        dn = sorted(glob.glob(f"{d}/done_*.json"), key=os.path.getmtime)
        if not dn:
            print("skip (no complete run):", d, flush=True)
            continue
        h = os.path.basename(dn[-1])[5:-5]  # newest COMPLETE run only (a code change re-hashes a store; never mix copies)
        for f in sorted(glob.glob(f"{d}/b*_{h}_dump.pt")):
            files.append(f)
            for r in torch.load(f, weights_only=False):
                rows.append(r["x"])  # [18,n,H] fp16
                uids += [f"{d}|{u}" for u in r["uid"]]
X = torch.cat(rows, 1).float()
n = X.shape[1]
U = sorted(set(uids))
g = torch.Generator().manual_seed(args.seed)
perm = torch.randperm(len(U), generator=g).tolist()
nv = max(1, int(len(U) * args.val))
vset = {U[i] for i in perm[:nv]}
isv = torch.tensor([u in vset for u in uids])
print(f"data: {len(files)} files, {n} tokens, {len(U)} docs ({nv} validation), {time.time() - t0:.0f}s", flush=True)
from loopfold.registry import MODELS  # noqa: E402
import safetensors.torch as st  # noqa: E402

spec = MODELS[args.model]
path = spec.path()
gw = None
for f in sorted(glob.glob(f"{path}/*.safetensors")):
    with st.safe_open(f, "pt") as sf:
        if "model.norm.weight" in sf.keys():
            gw = sf.get_tensor("model.norm.weight").float()
assert gw is not None
H = X.shape[-1]
feats = tuple(args.feats.split(","))
net = Pred(H, r=args.r, depth=args.depth, g=gw, feats=feats).cuda()
NB = {"ouro14t": 1.4e9, "ouro26t": 2.6e9}[args.model]
print("params", net.n_params(), "fraction of the frozen backbone", net.n_params() / NB, flush=True)
opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.wd)
Xtr, Xva = X[:, ~isv], X[:, isv]
lam = args.lam_perp if args.loss == "dir" else 1.0
steps = args.epochs * (Xtr.shape[1] // args.bs + 1)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.05)


def batch_loss(B, train=True):
    B = B.cuda()
    h0, h1, a10, a30 = B[0], B[1], B[2], B[3]
    q = B[9:13]
    x2, x3 = B[15], B[16]
    p2, p3 = net(h0, h1, a10, a30, q[0], q[1], q[2], q[3])
    L, st_ = 0.0, {}
    for k, p, x in ((2, p2, x2), (3, p3, x3)):
        dvec = h1 - x
        dn = dvec.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        u = dvec / dn
        e = p - x
        par = (e * u).sum(-1, keepdim=True)
        perp = e - par * u
        L = L + ((par.pow(2) + lam * perp.pow(2).sum(-1, keepdim=True)) / dn.pow(2)).mean()
        st_[f"rel{k}"] = (e.norm(dim=-1, keepdim=True) / dn).mean().item()
        st_[f"perp{k}"] = (perp.norm(dim=-1, keepdim=True) / dn).mean().item()
        st_[f"par{k}"] = (par / dn).mean().item()  # signed: > 0 = still behind x_k toward h1
    return L, st_


best, best_state, hist = 1e9, None, []
for ep in range(args.epochs):
    net.train()
    perm = torch.randperm(Xtr.shape[1])
    tl = 0.0
    for i in range(0, Xtr.shape[1], args.bs):
        L, _ = batch_loss(Xtr[:, perm[i:i + args.bs]])
        opt.zero_grad()
        L.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        tl += L.item()
    net.eval()
    with torch.no_grad():
        vs, vl = {}, 0.0
        nb = 0
        for i in range(0, Xva.shape[1], 4096):
            L, s_ = batch_loss(Xva[:, i:i + 4096], train=False)
            vl += L.item()
            nb += 1
            for k, v in s_.items():
                vs[k] = vs.get(k, 0.0) + v
        vs = {k: v / nb for k, v in vs.items()}
        vl /= nb
    hist.append({"ep": ep, "train": tl, "val": vl, **vs})
    if vl < best:
        best, best_state = vl, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    if ep % 5 == 0 or ep == args.epochs - 1:
        print(f"ep {ep} train {tl:.3f} val {vl:.4f} " + " ".join(f"{k}={v:.3f}" for k, v in vs.items()), flush=True)
os.makedirs(os.path.dirname(args.out), exist_ok=True)
ck = {"H": H, "r": args.r, "depth": args.depth, "feats": feats, "state": best_state, "args": vars(args), "hist": hist,
      "n_tokens": n, "n_docs": len(U), "files": files, "params": net.n_params(), "sec": time.time() - t0}
torch.save(ck, args.out)
sha = hashlib.sha256(open(args.out, "rb").read()).hexdigest()[:16]
json.dump({k: v for k, v in ck.items() if k not in ("state", "files")} | {"sha16": sha, "n_files": len(files)},
          open(args.out[:-3] + ".json", "w"), indent=1)
print("saved", args.out, sha, f"best val {best:.4f}", f"{time.time() - t0:.0f}s", flush=True)
