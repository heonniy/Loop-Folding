"""configs/lf_v14/controls.json from configs/lf_v14/freeze.json, by fixed string rules (written before validation was read).   python scripts/lf_v14_controls.py
full (all test documents)   no_P no_H no_K no_R = the primary arm with ONE element put back to B13's (no_R: the same maps at every layer / lane; absent when the pick has no selection); one_* = the best single new element on
validation (grid cells x1000 x0100 x0010); L_* = the map fitted on the correct token, own track.      first (first 256 test documents, descriptive)   neg wrong sign of H, tok H of another request's token, fz H fed by the raw state,
Pold same P formula refitted on the lf_v12 documents only (separates the documents from the rule), Kneg K/V map with the opposite sign, Kr K/V map cut to rank 256, H_last / H_first (Huginn) masks of the same size."""
import json, re
Z = json.load(open("configs/lf_v14/freeze.json"))["models"]; W13 = json.load(open("configs/lf_v13/waves/test.json"))["models"]; out = {}


def field(s, i): return s.split("|")[i]  # noqa
def put(s, i, v): p = s.split("|"); p[i] = v; return "|".join(p)  # noqa
def drop(s, *ks):  # noqa   remove '~' keys
    a, _, b = field(s, 1).partition("~"); b = ":".join(t for t in b.split(":") if t.split("=")[0] not in ks); return put(s, 1, a + ("~" + b if b else ""))
def add(s, t): h = field(s, 1); return put(s, 1, h + (":" if "~" in h else "~") + t)  # noqa


for m, z in Z.items():
    b, s = W13[m]["arms"][W13[m]["pick"]], z["arms"][z["pick"]]; O = m[0] == "o"; F, X, role = {}, {}, {}; kb, ks = field(b, 1).partition("~")[2].split(":"), field(s, 1).partition("~")[2].split(":"); gt = lambda L, k: [t for t in L if t.split("=")[0] == k]  # noqa
    HK_, KK, RK = (("md", "fl") if O else ("nx", "ru")), ("kq", "kd", "k0"), ("kl", "rt", "hm", "bm")
    F["no_P"] = put(s, 2, field(b, 2)); tl = [t for t in ks if t.split("=")[0] not in HK_]; F["no_H"] = put(s, 1, field(s, 1).partition("~")[0] + "~" + ":".join([t for t in kb if t.split("=")[0] in HK_] + tl))
    F["no_K"] = put(drop(s, *KK, "kl"), 3, field(b, 3)); F["no_R"] = drop(s, *RK)
    F = {k: v for k, v in F.items() if v != s}; one = min(("x1000", "x0100", "x0010"), key=lambda k: z["validation"][k]["worst"]); F[one] = z["arms"][one]; role["best_single"] = one
    F.update({k: v for k, v in z["arms"].items() if k.startswith("L_")}); known = {v: k for k, v in z["arms"].items()}
    F = {known.get(v, k): v for k, v in F.items()}; role.update({k: known.get(v, k) for k, v in dict(no_P=put(s, 2, field(b, 2))).items()})      # a reversion that is already a validation arm keeps that arm's id
    P_ = re.sub(r"cal=W(L?)mix", r"cal=W\1old", s); X["c_Pold"] = P_
    if O: X.update(c_neg=add(s, "ct=neg"), c_tok=add(s, "ct=tok"), c_fz=add(s, "fz=1"))
    else: X.update(c_neg=re.sub(r"(nx=[^:|+]*)\+", r"\1+-", s), c_last2=add(drop(s, "hm", "bm"), "hm=last2"), c_first=add(drop(s, "hm", "bm"), "hm=" + "+".join(f"{i}.{j}" for i in range(1, 8) for j in (1, 2))), c_noK=put(drop(s, *KK, "kl"), 3, ""))
    if gt(ks, "kq"): X["c_Kneg"] = re.sub(r"(kq=[^:|+]*)\+([^:|+]*)\+([^:|]*)", r"\1+-\2+-\3", s); X["c_Kr"] = re.sub(r"kq=kvl2(1024|2048)", "kq=kvl2256", s)
    allv = {**z["arms"], **F}; X = {k: v for k, v in X.items() if v != s and v not in allv.values()}; assert s not in F.values() and len(set(F.values())) == len(F) and len(set(X.values())) == len(X), m
    rev = {}      # which id is which reversion
    for n, v in dict(no_P=put(s, 2, field(b, 2)), no_H=put(s, 1, field(s, 1).partition("~")[0] + "~" + ":".join([t for t in kb if t.split("=")[0] in HK_] + tl)), no_K=put(drop(s, *KK, "kl"), 3, field(b, 3)), no_R=drop(s, *RK)).items(): rev[n] = "same as the pick" if v == s else {**known, **{x: k for k, x in F.items()}}[v]
    out[m] = dict(full=F, first=X, roles=dict(reversion=rev, best_single=one)); print("\n##", m, z["pick"], s); [print("  full ", k, v) for k, v in F.items()]; [print("  first", k, v) for k, v in X.items()]; print("  ", out[m]["roles"])
json.dump(out, open("configs/lf_v14/controls.json", "w"), indent=1)
