"""configs/lf_v12/freeze.json -> the two frozen test waves (written once, before the test split is opened).   python scripts/lf_v12_testset.py
test  (512 documents per panel): the three references, the picks of S / I / C / F, the new P with V11's H (N) and with H off (N_P), Full on the same engine (seq), and the pair that changes one prediction only.
test2 (the first 256 of them): 2^3 cells (P1 = p2 on Ouro, first window on Huginn; P2 = p3 / later windows; H off, V11's H, the S pick; coefficients of the S pick kept fixed), V11 P + shared update (H12),
request-only P without and with the online dictionary update, sequential alternatives, no prediction at all, and Ouro's delayed bank 3 with its two controls."""
import json, os
Z = json.load(open("configs/lf_v12/freeze.json"))["models"]; W1, W2, MAP = {}, {}, {}
V11 = json.load(open("configs/lf_v11/waves/test.json"))["models"]
for m, C in Z.items():
    A, O = C["arms"], m != "huginn"; pick = {k: C["selected"][k]["pick"] for k in "SICF"}; S, N, R = A[pick["S"]], A["N"], A["R11"]; f = lambda s: s.split("|"); j = "|".join  # noqa
    def cell(s, p1, p2):  # noqa
        q = f(s)
        if O: q[2] = "" if not (p1 or p2) else q[2] + ("" if p1 and p2 else "/d2" if p1 else "/d3")
        else: a, b = q[2].split("&"); q[2] = f"{a if p1 else 'cl'}&{b if p2 else 'cl'}"
        return j(q)
    T = {"R11": R, "E11": A["E11"], **{pick[k]: A[pick[k]] for k in "SIC"}, "N": N, "N_P": A["N_P"], "seq": V11[m].get("arms", V11[m])["seq"]}; T[pick["F"]] = A[pick["F"]]
    lone = (0, 1) if O else (1, 0); nm = lambda c, h: f"c{c[0]}{c[1]}{h}"  # noqa   the pair: p2 added to p3 (Ouro), later windows added to the first (Huginn)
    T[nm(lone, "S")], T[nm(lone, "V")] = cell(S, *lone), cell(N, *lone); X = {}
    for c in ((0, 0), (0, 1), (1, 0)):
        for h, s in (("0", A["N_P"]), ("V", N), ("S", S)):
            if nm(c, h) not in T: X[nm(c, h)] = cell(s, *c)
    q = f(S); q[2] = f(R)[2]; X["H12"] = j(q)
    if O:
        b = ".25" if m == "ouro14t" else ".5"; P0 = {"ouro14t": "m:M=32:n=8:g=e:t=tr:f=kv:b=.5:nr=1", "ouro26t": "m:M=32:g=e:t=tr:f=kv:b=.5:nr=1"}[m]; k = f(N)[3]
        X["onP"], X["onU"] = f"O13|hx:A=ab:a=0:b={b}/d3|{P0}|{k}|", f"O13|hx:A=ab:a=0:b={b}:on=.25/d3|{P0}|{k}|"; X["p03"], X["p013"] = "path:0,3||||", "path:0,1,3||||"
        for n, s in (("R11", R), ("E11", A["E11"]), ("S", S)): assert s.endswith("|"); X[n + "_dx0"], X[n + "_dxk"] = s + "dx=0", s + "dx=k"
    else:
        P0 = "m:M=32:n=8:g=e:t=tr:f=kv:b=.25:nr=1&m:M=8"; X["onP"], X["onU"] = f"w8s4||{P0}|dl:.5|mix0.5", f"w8s4|hx:on=.25|{P0}|dl:.5|mix0.5"; v = V11[m].get("arms", V11[m]); X.update({n: v[n] for n in ("mix8", "mix13", "mix20")}); X["mix32"] = v["seq"] + "mix.5"
    X["off"] = "O13||||" if O else "w8s4||||mix0.5"; W1[m], W2[m] = T, X; MAP[m] = dict(pick, lone_S=nm(lone, "S"), lone_V=nm(lone, "V")); print(m, len(T), len(X), pick)
for w, n, X in (("test", 512, W1), ("test2", 256, W2)):
    fn = f"configs/lf_v12/waves/{w}.json"; assert not os.path.exists(fn), "frozen already"; json.dump(dict(role="test", n_docs=n, question=__doc__, falsify="see lf_v12_verdict.py", map=MAP, models=X), open(fn, "w"), indent=1)
