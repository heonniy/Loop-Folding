"""S2 -> S3. One operator per axis and model: the lowest mean over the two panels of paired dNLL vs the off state (16 dev documents), among ONLINE
operators that need no extra lane and no partial re-execution (those are 'paid' and listed separately). Excluded: oracles, declared controls
(mean/last/shuf/constE/base), the b-only negative control. The eight combinations are x<P><H><K>. Writes configs/lf_v9/select.json."""
import json
from lf_v9_jobs import (K_H, K_H2, K_O, H_H, H_H2, H_O, M, OFF, P_H, P_H2, P_HL, P_O, P_O2, V8, W_O, body, f_, refs)
S2 = {w: json.load(open(f"analysis/lf_v9/{w}.json")) for w in "PHKW"}; out = {}
ORA = lambda s: s.startswith(("or:", "T", "cond", "ex:.25&or", "~"))  # noqa
CTL = ("mean", "last", "shuf", "constE", "Lmean", "Llast", "Lshuf", "b150", "b250", "f50d2", "none", "va", "at", "pt")
for m in M:
    o = m[0] == "o"; L = {"ouro14t": 24, "ouro26t": 48}.get(m, 4); C = {"P": {**P_O, **P_O2} if o else {**P_H, **P_H2, **P_HL}, "H": H_O(L) if o else {**H_H, **H_H2}, "K": K_O(L) if o else {**K_H, **K_H2}}
    pick, rank = {}, {}
    def score(w, n):  # noqa
        v = [S2[w][f"{m}/{p}"].get(n + "_own") for p in ("nat", "sol")]
        assert all(v), (m, w, n); assert all(x["docs"] == 16 for x in v), (m, w, n, [x["docs"] for x in v]); return sum(x["vs"][0] for x in v) / 2, [x["vs"] for x in v]
    for ax, D in C.items():
        R = sorted((score(ax, n)[0], n) for n, s in D.items() if not ORA(s) and "&or" not in s and not n.startswith(CTL))
        free = [(v, n) for v, n in R if not n.startswith("r") or n.startswith(("r1", "r2")) and ax == "P"]; paid = [(v, n) for v, n in R if (v, n) not in free]
        pick[ax] = free[0][1]; rank[ax] = dict(free=free[:5], paid=paid[:3])
    op = {ax: C[ax][n] for ax, n in pick.items()}; off = dict(zip("PHK", OFF[f_(m)])); A = {x.partition("=")[0]: x.partition("=")[2] for x in refs(m)}
    A["base_own"] = body(m)
    for b in range(1, 8):
        k = f"{b:03b}"; A[f"x{k}_own"] = body(m, **{ax: op[ax] if c == "1" else off[ax] for ax, c in zip("PHK", k)})
    if not o: A["mix12_own"] = "path:" + ",".join(map(str, range(20, 32))) + "||||mix.5"; A["mix16_own"] = "path:" + ",".join(map(str, range(16, 32))) + "||||mix.5"
    extra = {}
    if rank["P"]["free"][1:]: extra["p2nd"] = body(m, P=C["P"][rank["P"]["free"][1][1]])
    if o: # paid: the best probe arm on its own and on top of the selected P is not possible (one aux lane) -> alone; w5 gives its call control
        D = W_O(); w = min((score("W", n)[0], n) for n, d in D.items() if not d["X"].startswith("pb=~"))[1]; extra["w5"] = body(m, X="pb=va:.5"); extra["wprobe"] = body(m, **D[w]); rank["probe"] = w
    else:
        for ax in "K":   # partial re-execution for H is at least +0.17 dNLL on Huginn: no arm
            if rank[ax]["paid"]: n = rank[ax]["paid"][0][1]; extra["q" + ax] = body(m, **{ax: C[ax][n]})
    A.update({k + "_own": v for k, v in extra.items()}); out[m] = dict(pick=pick, ops=op, off=off, rank=rank, v8=body(m, *V8[m]) if o else body(m), paid=[k + "_own" for k in extra if k[0] in "qw"], arms=A)
json.dump(dict(stage="S3: 48 dev documents per panel, 128 tokens", bits="P,H,K", rule=__doc__, models=out), open("configs/lf_v9/select.json", "w"), indent=1)
for m, v in out.items():
    print(m, v["pick"], json.dumps(v["rank"])); print("\n".join(f"  {a} = {b[:110]}" for a, b in v["arms"].items()))
