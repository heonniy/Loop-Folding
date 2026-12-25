"""Tables of RESULTS_LF_V10 (CPU). python scripts/lf_v10_report.py <val|test> -> analysis/lf_v10/report_<wave>.txt   needs join_<wave>.json (same wave)
Absolute PPL = exp(total NLL / tokens). Token ranges are scored positions 1-8, 9-32, 33+. Every interval is a paired document bootstrap (5000)."""
import glob, json, os, sys
import numpy as np
from lf_v10_agg import RAW, boot
from lf_v10_jobs import M
w = sys.argv[1]; role = {"val": "validation", "test": "test"}[w]; J = json.load(open(f"analysis/lf_v10/join_{w}.json")); F = json.load(open("configs/lf_v10/freeze.json"))["models"]; T = []; P = ("nat", "sol")
s2 = lambda a, b: f"{a[0]:+.4f}{'*' if a[1] * a[2] > 0 else ''} / {b[0]:+.4f}{'*' if b[1] * b[2] > 0 else ''}"  # noqa
ci = lambda q: f"{q[0]:+.4f} [{q[1]:+.4f}, {q[2]:+.4f}]"  # noqa
BIN = ((0, 8), (8, 32), (32, 10 ** 6))


def raw(m, p):
    D = {}
    for f in sorted(glob.glob(f"{RAW}/{w}/{m}/{p}_{role}/*/b*.npz")):
        z = np.load(f); nll, nat, v, kl = z["nll"], z["nat_nll"], z["valid"], z["kl"]; q = [np.arange(v.shape[1])[None] < b for _, b in BIN]; q = [a & (np.arange(v.shape[1])[None] >= lo) for a, (lo, _) in zip(q, BIN)]
        for i, n in enumerate(map(str, z["arms"])):
            for d, u in enumerate(map(str, z["uids"])):
                g = [v[d] & a[0] for a in q]; D.setdefault(n[:-4], {}).setdefault(u, dict(nat=[float(nat[d][x].astype(float).sum()) for x in g], d=[float((nll[i, d] - nat[d])[x].astype(float).sum()) for x in g], n=[int(x.sum()) for x in g], kl=float(kl[i, d][v[d]].astype(float).sum()), bad=float(z["bad"][i, d][v[d]].sum()), use=float(np.nansum(z["use"][i, d][v[d]]))))
    us = sorted(set.intersection(*(set(o) for o in D.values()))); assert all(len(o) == len(us) for o in D.values()); return {n: {k: np.array([o[u][k] for u in us], float) for k in ("nat", "d", "n", "kl", "bad", "use")} for n, o in D.items()}


for m in M:
    R = {p: raw(m, p) for p in P}; Q, ms, C = J[m]["q"], J[m]["ms"], F[m]; pr = C["primary"] or C["exploratory"]; pd = C["paid"] or C["paid_exploratory"]
    T.append(f"\n# {m}  primary {C['primary']}  extra-lane {C['paid']}  (exploratory {C['exploratory']} {C['paid_exploratory']})  docs {len(R['nat']['base']['kl'])} / {len(R['sol']['base']['kl'])}  tokens {int(R['nat']['base']['n'].sum())} / {int(R['sol']['base']['n'].sum())}")
    T.append("A. full engine PPL " + " / ".join(f"{np.exp(R[p]['base']['nat'].sum() / R[p]['base']['n'].sum()):.3f}" for p in P) + "  ms " + " ".join(f"{k} {v['p50']:.2f}" for k, v in J[m]["nat"].items()))
    sq = [n for n in ("seq", "mix20", "mix13", "p013", "mix8", "p03") if n in Q["nat"]]
    for n in sq + [n for n in ("off", "v8", "v9ph", "base", pr, "w0", pd) if n in Q["nat"]]:
        x = " | ".join((lambda v: f"{k} {v['p50']:.2f} ({v['lo']:.2f}-{v['hi']:.2f}) p95 {v['p95']:.2f} x{ms['seq'][k]['p50'] / v['p50']:.2f} {v['tok_s']:.0f}t/s {v['peak'] / 2 ** 30:.2f}G st {v['state'] / 2 ** 20:.2f}M")(ms[n][k]) for k in ms.get(n, {}))
        T.append(f"{n:5s} PPL " + " / ".join(f"{np.exp((R[p][n]['nat'].sum() + R[p][n]['d'].sum()) / R[p][n]['n'].sum()):.3f}" for p in P) + "  x " + " / ".join(f"{Q[p][n]['ppl'][0]:.4f}" for p in P) + "  KL " + " / ".join(f"{R[p][n]['kl'].sum() / R[p][n]['n'].sum():.4f}" for p in P) + "  " + x)
    T.append("B. decision: " + "; ".join(f"{n} vs {c} " + " / ".join(ci(Q[p][n]["vsB"] if c == "B" else Q[p][n]["vs"]) for p in P) for n, c in ((pr, "B"), (pd, "B"), (pd, "w0"))))
    T.append("   improved on both panels: " + str({n: all(Q[p][n]["vsB"][2] < 0 for p in P) for n in (pr, pd)}))
    for n in (pr, pd, "base"): T.append(f"   {n} vs sequential: " + "; ".join(f"{s} " + " / ".join(ci(Q[p][n]["seq"][s]) for p in P) for s in sq)); T.append(f"      time neighbours {J[m]['near'].get(n)}")
    T.append("C. one axis replaced in B: " + "; ".join(f"{n} {s2(*(Q[p][n]['vsB'] for p in P))}" for n in ("x100", "x010", "x001", "x110", "x101", "x011", "x111")))
    T.append("   axis removed from primary: " + "; ".join(f"{pr}-{r} {s2(*(boot((R[p][pr]['d'] - R[p][r]['d']).sum(1), R[p]['base']['n'].sum(1)) for p in P))}" for r in C["ablations"]))
    T.append("   effects " + "; ".join(f"{k} {s2(*(J[m]['effects'][k][p] for p in P))}" for k in J[m]["effects"])); T.append(f"   Holm {({k: (round(v['p'], 4), v['rejected']) for k, v in J[m]['holm'].items()})} claims {J[m]['axis_claim']}")
    T.append("D. shared / coefficients / transplants vs B: " + "; ".join(f"{n} {s2(*(Q[p][n]['vsB'] for p in P))}" for n in ("cP", "cH", "cK", "cPHK", "kP", "kH", "kK", "kPHK", "tP", "tH", "tK") if n in Q["nat"]))
    T.append("   shared on OFF vs off: " + "; ".join(f"{n} {s2(*(Q[p][n]['off'] for p in P))}" for n in ("oP", "oH", "oK", "oPHK", "base")))
    for k in ("C1-C0", "C2-C1"): T.append(f"   {k}: " + "; ".join(f"{a} {s2(*(v[p] for p in P))}" for a, v in J[m][k].items()))
    T.append("E. by scored token 1-8 / 9-32 / 33+, vs B (B vs off): " + "; ".join(f"{n}: " + " | ".join(p + " " + " ".join(f"{q[0]:+.4f}{'*' if q[1] * q[2] > 0 else ''}" for q in (boot(R[p][n]['d'][:, b] - R[p]['off' if n == 'base' else 'base']['d'][:, b], R[p][n]['n'][:, b]) for b in range(3))) for p in P) for n in dict.fromkeys(("base", pr, "x010", "x001", pd))))
    T.append("F. fallback / use: " + "; ".join(f"{n} " + " / ".join(f"{R[p][n]['bad'].sum() / R[p][n]['n'].sum():.3f}" for p in P) + " use " + " / ".join(f"{R[p][n]['use'].sum() / R[p][n]['n'].sum():.3f}" for p in P) for n in ("base", "x100", "x010", "x001", pd, "cP")))
open(f"analysis/lf_v10/report_{w}.txt", "w").write("\n".join(T) + "\n"); print("\n".join(T))
