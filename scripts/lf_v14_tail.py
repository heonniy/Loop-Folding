"""lf_v14: where the frozen pick helps and hurts on the test split, per token. python scripts/lf_v14_tail.py      (written after the test was opened: descriptive, no selection, no claim)
top1 = share of tokens whose argmax equals Full's; d = NLL(arm) - NLL(B13) per token; worst32 = mean over documents of the largest 32-token mean of NLL - NLL(Full) inside a document;
doc_worse = share of documents whose mean NLL is higher than under B13; pairs = document bootstrap of the pick against the sequential alternatives and the uncorrected reference."""
import json, sys
import numpy as np, glob, os
sys.argv = sys.argv[:1] + ["test"]
from lf_v14_agg import RAW, boot, star  # noqa: E402
Z = json.load(open("configs/lf_v14/freeze.json"))["models"]; out = {}
for m, C in Z.items():
    S = C["pick"]
    for p in ("nat", "sol"):
        D = {}
        for f in sorted(glob.glob(f"{RAW}/test/{m}/{p}_*/*/b*.npz")):
            z = np.load(f); q = {k: z[k] for k in ("nll", "nat_nll", "valid", "uids", "arms", "kl", "agree")}
            for i, n in enumerate(map(str, q["arms"])):
                for d, u in enumerate(map(str, q["uids"])):
                    v = q["valid"][d]; D.setdefault(n[:-4], {}).setdefault(u, tuple(x.astype(float) for x in (q["nll"][i, d][v], q["nat_nll"][d][v], q["kl"][i, d][v], q["agree"][i, d][v])))
        us = sorted(D["B13"]); R = {}; den = np.array([len(D["B13"][u][0]) for u in us], float); tot = {n: np.array([o[u][0].sum() for u in us]) for n, o in D.items() if set(o) == set(us)}
        for n in tot:
            o = D[n]; x = np.concatenate([o[u][0] - D["B13"][u][0] for u in us]); k = np.concatenate([o[u][2] for u in us]); s = np.sort(x); h = max(1, len(x) // 100)
            w = [max((o[u][0] - o[u][1])[a:a + 32].mean() for a in range(0, max(1, len(o[u][0]) - 31), 8)) for u in us]
            R[n] = dict(top1=float(np.concatenate([o[u][3] for u in us]).mean()), kl=float(k.mean()), kl_p99=float(np.percentile(k, 99)), better=float((x < -.01).mean()), worse=float((x > .01).mean()), worse_half_nat=float((x > .5).mean()), better_half_nat=float((x < -.5).mean()), worst1pct=float(s[-h:].mean()), best1pct=float(s[:h].mean()), worst32=float(np.mean(w)), doc_worse=float((tot[n] > tot["B13"]).mean()))
        pr = {f"{S}-{n}": boot(tot[S] - tot[n], den) for n in tot if n not in (S, "B13")}; out[f"{m}/{p}"] = dict(pick=S, docs=len(us), arms=R, pairs=pr)
        print(f"\n## {m} {p} pick {S}")
        for n, r in R.items(): print(f"  {n:9s} top1 {r['top1']:.4f} kl {r['kl']:.4f} p99 {r['kl_p99']:.3f} | better {r['better']:.3f} worse {r['worse']:.3f} | >.5 nat better {r['better_half_nat']:.4f} worse {r['worse_half_nat']:.4f} | best/worst 1% {r['best1pct']:+.3f} {r['worst1pct']:+.3f} | worst32 {r['worst32']:+.4f} | docs worse {r['doc_worse']:.3f}")
        print("  " + "  ".join(f"{k} {star(v)}" for k, v in pr.items()))
json.dump(out, open("analysis/lf_v14/tail.json", "w"), indent=1)
