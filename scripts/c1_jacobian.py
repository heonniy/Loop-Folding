"""E1-13 local Jacobian tier (optional depth of analysis): directional gains of J_i = dF_i/dh at the exact native state.

For problem/position/anchor (exact prefix KV, exact h_i, fp32 model):
  * directional gains ||J v|| and ||(J - I) v|| for unit v in {random x3, actual constant-predictor error
    (h_{i-1}-h_i), linear-predictor error, true update Delta_i, Delta_i-orthogonal random} via central finite
    differences at two step sizes (eps = 1e-3, 1e-2 of ||h||) -> FD consistency is reported as approximation error;
  * leading singular value of J and of (J - I) by power iteration on J^T J (JVP by central FD, VJP by autograd),
    with the per-iteration estimate trace (convergence check). For massive-activation models the iteration is also
    run restricted to the non-massive coordinates (P J P), since massive coordinates dominate raw norms.
No dense Jacobian. Local estimates are not global bounds.

python scripts/c1_jacobian.py --model ouro14t --sets gsmp:discovery,math500:discovery,... --limit 6 --npos 4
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
from loopfold.engine import Engine, load_native  # noqa: E402
from loopfold.data import load, build_prompt, stable_int  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--source", default="pilot")
ap.add_argument("--native_tag", default="native_disc")
ap.add_argument("--sets", required=True)
ap.add_argument("--limit", type=int, default=6, help="problems per set")
ap.add_argument("--npos", type=int, default=4)
ap.add_argument("--anchors", default="")
ap.add_argument("--iters", type=int, default=20)
ap.add_argument("--tag", default="jac_disc")
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

RAW = os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw"))
spec = MODELS[args.model]
D = spec.d_ref
model, tok = load_native(spec, depth=D, dtype=torch.float32)
for p_ in model.parameters():
    p_.requires_grad_(False)
ANCH = [int(x) for x in args.anchors.split(",")] if args.anchors else \
    ({"huginn": [1, 4, 8, 16, 24]}.get(spec.family, list(range(1, D))))
out_dir = f"{RAW}/c1/{args.tag}/{args.model}"
os.makedirs(out_dir, exist_ok=True)
out_path = f"{out_dir}/rows.jsonl"
done = {json.loads(l)["uid"] for l in open(out_path)} if os.path.exists(out_path) else set()
gj = os.path.join(os.path.dirname(__file__), "..", "results", "category1", "geometry", f"{args.model}_nomassive.json")
MASS = json.load(open(gj)).get("massive_coords_zeroed", []) if os.path.exists(gj) else []

nat = {}
nd = f"{RAW}/c1/{args.native_tag}/{args.model}"
for f in glob.glob(f"{nd}/meta_*.jsonl"):
    for l in open(f):
        r = json.loads(l)
        nat[r["uid"]] = r
work = []
for part in args.sets.split(","):
    ds, split = part.split(":")[:2]
    items = {x["uid"]: x for x in load(ds)}
    recs = list({r["uid"]: r for pth in sorted(glob.glob(f"{RAW}/e01/{args.source}/{args.model}/d{D}/{ds}_{split}*.jsonl"))
                 for r in map(json.loads, open(pth))}.values())
    recs.sort(key=lambda r: stable_int("jac|" + r["uid"]))
    for r in recs[: args.limit]:
        if r["uid"] not in done and r["uid"] in nat:
            work.append((items[r["uid"]], r))
prepared, maxlen = [], 0
for item, r in work:
    p_ids = build_prompt(tok, item, spec.family)
    g_ids = list(r["gen_ids"]) if r.get("gen_ids") is not None else tok(r["text"], add_special_tokens=False)["input_ids"]
    prepared.append((item, r, p_ids, g_ids))
    maxlen = max(maxlen, len(p_ids) + len(g_ids))
eng = Engine(spec, model, B=1, T=maxlen + 8, D=D)
print(f"[{args.model}] {len(prepared)} problems anchors {ANCH} massive {MASS} T={eng.T}", flush=True)
H = model.config.hidden_size if hasattr(model.config, "hidden_size") else None


def unit(v):
    return v / v.norm(dim=-1, keepdim=True).clamp_min(1e-30)


fh = open(out_path, "a")
t_all = time.time()
for n_done, (item, r, p_ids, g_ids) in enumerate(prepared):
    t0 = time.time()
    uid = r["uid"]
    ids = p_ids + g_ids
    rng = random.Random(stable_int(uid + "|jac"))
    m = nat[uid]
    cand = [(t, rg) for t, rg in zip(m["pos"], m["region"]) if t >= len(p_ids)]
    sel = sorted(rng.sample(cand, min(args.npos, len(cand))))
    pos = [t for t, _ in sel]
    if spec.family == "huginn":
        eng.set_s0(0, r["seed"])
    with torch.no_grad():
        out = eng.prefill(0, torch.tensor(ids, dtype=torch.long), depth=D, capture_pos=pos)
    ST = out["states"].float()
    E = out.get("e")
    Hdim = ST.shape[-1]
    NM = torch.ones(Hdim, dtype=torch.bool, device=ST.device)
    NM[MASS] = False
    for j, (t, region) in enumerate(sel):
        Hs = ST[:, j]
        e_t = None if E is None else E[j]

        def Fb(X):  # batched F_i on rows X [R,H] (no grad)
            with torch.no_grad():
                return eng.cand_core(0, t, i, X, e_t).float()

        for i in ANCH:
            if i >= D:
                continue
            h = Hs[i]
            hn = float(h.norm())
            g = torch.Generator(device="cpu").manual_seed(args.seed + 7 * i + 131 * j)
            dirs = {f"rand{k}": torch.randn(Hdim, generator=g).to(h.device) for k in range(3)}
            upd = Hs[i + 1] - Hs[i]
            dirs["update"] = upd.clone()
            if i >= 1:
                dirs["pred_const_err"] = Hs[i - 1] - Hs[i]
            if i >= 2:
                dirs["pred_linear_err"] = (Hs[i - 1] + (Hs[i - 1] - Hs[i - 2])) - Hs[i]
            r0 = torch.randn(Hdim, generator=g).to(h.device)
            u = unit(upd)
            dirs["update_orth"] = r0 - (r0 @ u) * u
            names = list(dirs)
            V = unit(torch.stack([dirs[k] for k in names]))
            if MASS:
                Vnm = V.clone(); Vnm[:, ~NM] = 0; Vnm = unit(Vnm)
                V = torch.cat([V, Vnm]); names = names + [k + "_nm" for k in names]
            res = {}
            for eps_rel in (1e-3, 1e-2):
                eps = eps_rel * hn
                X = torch.cat([h[None] + eps * V, h[None] - eps * V])
                Y = Fb(X)
                JV = (Y[: len(V)] - Y[len(V):]) / (2 * eps)
                res[eps_rel] = JV
            JV, JV2 = res[1e-3], res[1e-2]
            gain = JV.norm(dim=-1)
            gain_d = (JV - V).norm(dim=-1)
            fd_err = (JV - JV2).norm(dim=-1) / JV.norm(dim=-1).clamp_min(1e-30)
            row = {"uid": uid, "ds": item["ds"], "stratum": item["stratum"], "pos": t, "region": region, "anchor": i,
                   "h_norm": hn, "massive": MASS,
                   "dir": names, "gain_J": gain.tolist(), "gain_JmI": gain_d.tolist(), "fd_rel_diff_1e-3_vs_1e-2": fd_err.tolist()}

            # power iteration: sigma_max(J) and sigma_max(J - I) (optionally restricted to non-massive coordinates)
            def vjp(v_out, h0=h):
                x = h0.detach().clone().requires_grad_(True)
                with torch.enable_grad():
                    y = eng.cand_core(0, t, i, x[None], e_t).float()[0]
                    (gx,) = torch.autograd.grad(y, x, grad_outputs=v_out)
                return gx

            def jvp(v, eps_rel=1e-3):
                eps = eps_rel * hn
                Y = Fb(torch.stack([h + eps * v, h - eps * v]))
                return (Y[0] - Y[1]) / (2 * eps)

            for mode in (["full", "nm"] if MASS else ["full"]):
                for which in ("J", "JmI"):
                    v = unit(torch.randn(Hdim, generator=g).to(h.device))
                    if mode == "nm":
                        v[~NM] = 0; v = unit(v)
                    trace = []
                    for it in range(args.iters):
                        w = jvp(v)
                        if which == "JmI":
                            w = w - v
                        if mode == "nm":
                            w[~NM] = 0
                        z = vjp(w)
                        if which == "JmI":
                            z = z - w
                        if mode == "nm":
                            z[~NM] = 0
                        s2 = float(v @ z)
                        trace.append(max(s2, 0.0) ** 0.5)
                        v = unit(z)
                    row[f"sigma_{which}_{mode}"] = trace[-1]
                    row[f"sigma_{which}_{mode}_trace"] = trace
                    row[f"sigma_{which}_{mode}_conv"] = abs(trace[-1] - trace[-2]) / max(trace[-1], 1e-30)
            fh.write(json.dumps(row) + "\n")
    fh.flush()
    print(f"  {n_done + 1}/{len(prepared)} {uid} {time.time() - t0:.1f}s total {time.time() - t_all:.0f}s", flush=True)
fh.close()
print("ALLDONE", time.time() - t_all)
