"""lf_v7 smoke invariants on the real models (FP32, 2 docs x 12 tokens, native history unless noted).
  seq        W=S=1 reproduces the native final state / logits / every committed bank
  oracle     exact response T, and exact predicted inputs ob, turn every sliding schedule into the sequential run
  rig4       cold single window == lf_v4 Rig4.run (jac and ret) on the same history
  leak       O13 with A_3 = 0: changing only A_2 must change z3 and leave y4 untouched
  carry      O33 / O122 round inputs come from the carried tail (trace) and differ from cold
  commit     exactly one position written per token, all D banks, committed K/V == last evaluation; perm: batch order invariance
usage: python tests/lf_v7_checks.py --model ouro14t
"""
import argparse, json, os, sys
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
from lf_v7_roll import setup, get_docs, load_prior, copy_prefix, Engine, PhysEngine4, Arm7, Rig7, stable_int  # noqa
from loopfold.lf_v4_rig import Rig4, Arm4, expand4  # noqa
ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--dtype", default="fp32"); ap.add_argument("--impl", default="fused")
a = ap.parse_args()
spec, model, tok = setup(a.model, a.dtype); D, fam = spec.d_ref, spec.family
ret, _ = load_prior(a.model, fam)
docs, _ = get_docs(tok, "sol", "dev", 2, 0, fam, 256, 12)
rep = {}
rel = lambda x, y: float(((x - y).norm(dim=-1) / y.norm(dim=-1)).max())  # noqa


@torch.no_grad()
def run(arm_s, order=(0, 1), rig4=None):
    ds = [docs[i] for i in order]; b = 2; T = max(len(p) for _, p, _ in ds) + 16
    N = Engine(spec, model, B=b, T=T, D=D); E = PhysEngine4(spec, model, B=b, T=T, D=D, bank_map=list(range(D)), impl=a.impl)
    pf = []
    for d, (u, p, t) in enumerate(ds):
        N.set_s0(d, stable_int(f"pv1seed|{u}") % (2 ** 31)); pf.append(N.prefill(d, torch.tensor(p), capture_pos=[len(p) - 1])["states"][-1, 0].float())
    pl = torch.tensor([len(p) for _, p, _ in ds], device="cuda"); copy_prefix(E, N, slice(0, b), int(pl.max()))
    if fam == "huginn": E.s0.copy_(N.s0)
    if rig4: rig = Rig4(E, expand4(rig4[0], D), [Arm4("x=" + rig4[1])], profile={}, ret=ret)
    else: arm = Arm7("x=" + arm_s, D); rig = Rig7(E, arm, ret); rig.prevf = torch.stack(pf); rig.trace = []
    out = {"xc": [], "nat": [], "lg": [], "lgn": [], "bank": 0.0}
    for k in range(8):
        ids = torch.tensor([t[k] for _, _, t in ds], device="cuda"); pos = pl + k; kmax = int(pos.max()) + 1
        lgn, hn = N.decode(ids, capture=True); h0, e, c = rig.begin(ids, pos, kmax)
        res = rig.run(h0, e, pos, kmax) if rig4 else rig.run7(h0, e, pos, kmax)
        out["lg"].append(rig.readout(res["final"], c)); out["lgn"].append(lgn); out["xc"].append(res["xc"]); out["nat"].append(hn.float())
        before = E.Kb.clone() if k == 0 else None
        E.commit(pos=pos)
        if k == 0:
            ch = (E.Kb != before).any(-1).any(3).any(0)  # [P,B,T]
            out["writes"] = ch.sum(-1).tolist(); out["at"] = all(bool(ch[p, d, pos[d]]) for p in range(D) for d in range(b))
        ar = torch.arange(b, device="cuda"); out["bank"] = max(out["bank"], rel(E.Kb[:, :, ar, :, pos].float(), N.Kcore[:, :, ar, :, pos].float()))
        E.Kb[:, :, ar, :, pos] = N.Kcore[:, :, ar, :, pos]; E.Vb[:, :, ar, :, pos] = N.Vcore[:, :, ar, :, pos]
        E.Kpost[:, ar, :, pos] = N.Kpost[:, ar, :, pos]; E.Vpost[:, ar, :, pos] = N.Vpost[:, ar, :, pos]
    out["trace"] = None if rig4 else rig.trace; E.close()
    for q in ("xc", "nat", "lg", "lgn"): out[q] = torch.stack(out[q])
    return out


sch = ["O13", "O23", "O33", "O122", "O121"] if D == 4 else ["w4s1", "w8s4"]
s = run("path:" + ",".join(map(str, range(D))))
rep["seq_hidden"], rep["seq_logit"], rep["seq_bank"] = rel(s["xc"], s["nat"]), rel(s["lg"], s["lgn"]), s["bank"]
rep["writes_per_bank"], rep["write_at_pos"] = s["writes"], s["at"]
for x in sch:
    r = run(f"{x}|T|c"); rep[f"T_{x}"] = rel(r["xc"], s["xc"])
if D == 4:
    rep["ob_O13"] = rel(run("O13|jac|lin|ob23")["xc"], s["xc"])
    for c in ("jac", "ret"):
        rep[f"rig4_O13_{c}"] = rel(run(f"O13|{c}|c")["xc"], run("", rig4=("1:1/3:1", c))["xc"])
    j, r2 = run("O13|ret.d2.g0.5|c"), run("O13|ret.d2|c")  # same code path, only A_2 differs (jac skips X+(Y-X): 1e-8 rounding)
    rep["leak_z3_change"], rep["leak_y4_change"] = rel(r2["xc"][:, 3], j["xc"][:, 3]), rel(r2["xc"][:, 4], j["xc"][:, 4])
    for x in ("O23", "O33", "O122"):
        w, cd = run(f"{x}|ret|c"), run(f"{x}|ret|c|cold"); rep[f"carry_vs_cold_{x}"] = rel(w["xc"][:, 4], cd["xc"][:, 4])
        rep[f"trace_{x}"] = [(t["depths"], [i[0] for i in t["inputs"]], t["re_eval"]) for t in w["trace"][:len(Arm7("x=" + x, 4).segs)]]
z = f"{sch[0]}|ret|geo"
rep["perm"] = rel(run(z, (1, 0))["xc"].flip(2), run(z)["xc"])
tol = 2e-3 if a.dtype == "fp32" else 0.2
bad = [k for k, v in rep.items() if k.startswith(("seq_", "T_", "ob_", "rig4", "perm")) and not v < tol]
bad += ["leak"] if D == 4 and (rep["leak_y4_change"] != 0 or rep["leak_z3_change"] == 0) else []
bad += ["writes"] if not rep["write_at_pos"] or any(v != 1 for r in rep["writes_per_bank"] for v in r) else []
for k, v in rep.items(): print(f"{k:22s}", v if not isinstance(v, float) else f"{v:.2e}")
print(a.model, a.dtype, "FAIL " + str(bad) if bad else "ALL OK")
os.makedirs("results/lf_v7/smoke", exist_ok=True); json.dump({"fail": bad, **rep}, open(f"results/lf_v7/smoke/checks_{a.model}_{a.dtype}.json", "w"), indent=1)
