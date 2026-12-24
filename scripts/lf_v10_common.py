"""C0: identical string on all three models. For every shared candidate of S2 (class c, online, not a control) the six values dNLL vs lf_v9 (model x panel);
rule fixed in the plan: smallest worst value, ties (.0005) by the mean, then time. -> analysis/lf_v10/common.{json,txt}; row = principle of the registry"""
import json
from loopfold.lf_v10_rig import Arm10
from lf_v10_jobs import AX, M, one
out, T = {}, []
D = {"ouro14t": 4, "ouro26t": 4, "huginn": 32}
for ax in "PHK":
    A = json.load(open(f"analysis/lf_v10/{ax}.json")); reg = {m: AX[ax](m) for m in M}; L = []
    for n, (v, row, c) in reg["ouro14t"].items():
        if any(n not in reg[m] or reg[m][n][0] != v or reg[m][n][2] == "s" for m in M): continue
        x = [A.get(m, {}).get(n if reg[m][n][2] != "=" else {"rx8": "t8g25", "rx32": "t32ge"}[n], {}).get(p) for m in M for p in ("nat", "sol")]
        if not all(x): T.append(f"missing {ax} {n}"); continue
        on = all(Arm10("x=" + one(m, ax, v), D[m]).online for m in M); d = [q["vs"][0] if "vs" in q else 0. for q in x]; L.append(dict(id=n, op=v, row=row, cls=c, online=on, control=row == "R", d=d, worst=max(d), mean=sum(d) / 6))
    L.sort(key=lambda r: r["worst"]); ok = [r for r in L if r["online"] and not r["control"]]; lo = ok[0]["worst"]; best = min((r for r in ok if r["worst"] < lo + 5e-4), key=lambda r: r["mean"]); out[ax] = dict(best=best["id"], op=best["op"], rows=L)
    T.append(f"\n## {ax}: common representative {best['id']} = {best['op'] or '(off)'}   columns 1.4B nat sol | 2.6B nat sol | Huginn nat sol")
    for r in L[:40]: T.append(f"{r['id']:8s} {r['row']} {'online' if r['online'] else 'ORACLE'} worst {r['worst']:+.4f} mean {r['mean']:+.4f}  " + " ".join(f"{q:+.4f}" for q in r["d"]) + f"   {r['op']}")
json.dump(out, open("analysis/lf_v10/common.json", "w"), indent=1); open("analysis/lf_v10/common.txt", "w").write("\n".join(T) + "\n")
