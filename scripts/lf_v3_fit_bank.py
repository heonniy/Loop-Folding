"""lf_v3 bank adapter fit (Ouro): for every depth i that reads another depth's bank under the KV map, fit on the FIT role
(native full-KV prefill of nat + sol fit documents, all positions)
  keys    k_i ~= c * k_src  per (core layer, kv head, RoPE frequency pair), c complex (commutes with RoPE, so it is folded
          into the query at read time: no extra KV memory, one elementwise op)
  values  v_i ~= A v_src + b per (core layer, kv head), ridge least squares
Reports the held-out (cal role) relative reconstruction error of the identity (plain sharing) vs the adapter.
python scripts/lf_v3_fit_bank.py --model ouro14t --map primary --out $LF_RAW/lf_v3/adapters/ouro14t_primary.pt
"""
import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from loopfold.registry import MODELS  # noqa: E402
from loopfold import policy_v1_docs as PD  # noqa: E402
from loopfold.lf_v3_engine import parse_map  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--map", default="primary")
ap.add_argument("--n_docs", type=int, default=48)
ap.add_argument("--n_cal", type=int, default=16)
ap.add_argument("--P", type=int, default=512)
ap.add_argument("--ridge", type=float, default=1e-3)
ap.add_argument("--out", required=True)
a = ap.parse_args()
spec = MODELS[a.model]
D, FAM = spec.d_ref, spec.family
assert FAM == "ouro", "bank adapters are defined for Ouro's rotate-half RoPE layout"
MAP = parse_map(a.map, D, FAM)
from loopfold.engine import Engine, load_native  # noqa: E402

model, tok = load_native(spec, depth=D, dtype=torch.bfloat16)
model.requires_grad_(False)
SPLIT = json.load(open(f"{ROOT}/configs/lf_v3/splits/docs.json"))
L = model.config.num_hidden_layers
nkv, hd = model.config.num_key_value_heads, model.config.head_dim
h2 = hd // 2
tgt = [i for i in range(D) if MAP[i] != i]
print("map", MAP, "adapted depths", tgt, flush=True)


def collect(role, n):
    """yield (K [L,D,nkv,N,hd], V) fp32 per document (prompt positions of a native full-KV prefill)"""
    for panel, key in (("nat", "nat"), ("sol", "gsm")):
        for u in SPLIT["roles"][key][role][:n]:
            p, _, _ = PD.doc_ids(tok, u, panel, FAM, P=a.P, N=1)
            E = Engine(spec, model, B=1, T=len(p) + 2, D=D)
            with torch.no_grad():
                E.prefill(0, torch.tensor(p), depth=D)
            n_ = len(p)
            yield E.Kcore[:, :, 0, :, :n_].float(), E.Vcore[:, :, 0, :, :n_].float()
            del E


def cplx(x):
    return torch.complex(x[..., :h2], x[..., h2:])


# accumulate sufficient statistics on the fit role
SK = {i: [torch.zeros(L, nkv, h2, dtype=torch.complex128, device="cuda"), torch.zeros(L, nkv, h2, dtype=torch.float64, device="cuda")] for i in tgt}
SV = {i: [torch.zeros(L, nkv, hd + 1, hd + 1, dtype=torch.float64, device="cuda"), torch.zeros(L, nkv, hd + 1, hd, dtype=torch.float64, device="cuda")] for i in tgt}
nt = 0
for K, V in collect("fit", a.n_docs):
    nt += K.shape[3]
    for i in tgt:
        s = MAP[i]
        zs, zi = cplx(K[:, s]).to(torch.complex128), cplx(K[:, i]).to(torch.complex128)  # [L,nkv,N,h2]
        SK[i][0] += (zs.conj() * zi).sum(2)
        SK[i][1] += (zs.abs() ** 2).sum(2)
        X = torch.cat([V[:, s], torch.ones_like(V[:, s, ..., :1])], -1).double()  # [L,nkv,N,hd+1]
        SV[i][0] += torch.einsum("lhnd,lhne->lhde", X, X)
        SV[i][1] += torch.einsum("lhnd,lhne->lhde", X, V[:, i].double())
print("fit tokens", nt, flush=True)
out = {"map": MAP, "model": a.model, "depths": {}, "fit_tokens": nt, "ridge": a.ridge}
for i in tgt:
    cK = (SK[i][0] / (SK[i][1] * (1 + a.ridge))).to(torch.complex64)
    G = SV[i][0]
    lam = a.ridge * torch.diagonal(G, dim1=-2, dim2=-1).mean(-1)[..., None, None]
    W = torch.linalg.solve(G + lam * torch.eye(hd + 1, device="cuda", dtype=torch.float64), SV[i][1])  # [L,nkv,hd+1,hd]
    out["depths"][i] = {"cK": cK.cpu(), "A": W[..., :hd, :].transpose(-1, -2).float().cpu(), "b": W[..., hd, :].float().cpu()}
# held-out check on the cal role
err = {i: {"k_id": 0.0, "k_ad": 0.0, "v_id": 0.0, "v_ad": 0.0, "k_n": 0.0, "v_n": 0.0} for i in tgt}
for K, V in collect("cal", a.n_cal):
    for i in tgt:
        s = MAP[i]
        t = out["depths"][i]
        c = t["cK"].cuda()[:, :, None]
        zs, zi = cplx(K[:, s]), cplx(K[:, i])
        err[i]["k_id"] += ((zi - zs).abs() ** 2).sum().item()
        err[i]["k_ad"] += ((zi - c * zs).abs() ** 2).sum().item()
        err[i]["k_n"] += (zi.abs() ** 2).sum().item()
        vh = torch.einsum("lhde,lhne->lhnd", t["A"].cuda(), V[:, s]) + t["b"].cuda()[:, :, None]
        err[i]["v_id"] += ((V[:, i] - V[:, s]) ** 2).sum().item()
        err[i]["v_ad"] += ((V[:, i] - vh) ** 2).sum().item()
        err[i]["v_n"] += (V[:, i] ** 2).sum().item()
rep = {i: {k: (e[k] / e["k_n"]) ** 0.5 if k.startswith("k") else (e[k] / e["v_n"]) ** 0.5 for k in ("k_id", "k_ad", "v_id", "v_ad")} for i, e in err.items()}
out["heldout_rel_err"] = rep
print(json.dumps(rep, indent=1), flush=True)
os.makedirs(os.path.dirname(a.out), exist_ok=True)
torch.save(out, a.out)
print("saved", a.out)
