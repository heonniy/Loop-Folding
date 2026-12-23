"""lf_v7: consecutive native update directions under full KV (FP32). v_i = h_i - h_{i-1}. Per token cos(v_i, v_{i+1}) and |v_{i+1}|/|v_i|."""
import argparse, os
import numpy as np, torch
from lf_v7_roll import setup, get_docs, Engine, stable_int, RAW
ap = argparse.ArgumentParser(); ap.add_argument("--model"); ap.add_argument("--panel"); ap.add_argument("--n_docs", type=int, default=16); a = ap.parse_args()
spec, model, tok = setup(a.model, "fp32"); D = spec.d_ref
docs, _ = get_docs(tok, a.panel, "dev", a.n_docs, 0, spec.family, 256, 128); C, R, U = [], [], []
with torch.no_grad():
    for u, p, t in docs:
        ids = torch.tensor(p + t[:-1]); N = Engine(spec, model, B=1, T=len(ids) + 2, D=D); N.set_s0(0, stable_int(f"pv1seed|{u}") % (2 ** 31))
        h = N.prefill(0, ids, capture_pos=list(range(len(p), len(ids))))["states"].float(); v = h[1:] - h[:-1]
        C.append(torch.cosine_similarity(v[:-1], v[1:], dim=-1).T.cpu().numpy()); R.append((v[1:].norm(dim=-1) / v[:-1].norm(dim=-1)).T.cpu().numpy()); U += [u] * h.shape[1]; del N
O = f"{RAW}/lf_v7/cos"; os.makedirs(O, exist_ok=True); c, r = np.concatenate(C), np.concatenate(R); np.savez_compressed(f"{O}/{a.model}_{a.panel}.npz", cos=c, ratio=r, uid=np.array(U))
for i in (range(c.shape[1]) if D == 4 else (0, 2, 6, 14, 22, 29)):
    q = np.percentile(c[:, i], [5, 25, 50, 75, 95]); print(f"{a.model} {a.panel} v{i+1}->v{i+2}: cos mean {c[:, i].mean():+.3f} q05/25/50/75/95 {np.round(q, 3).tolist()} neg {np.mean(c[:, i] < 0):.3f} | ratio median {np.median(r[:, i]):.3f} n={len(c)}")
print("ALLDONE")
