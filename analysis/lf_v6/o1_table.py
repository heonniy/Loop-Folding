"""print the O1 recovery gains with labelled directions (final-depth gain, eps 0.2) for every store"""
import json
import sys

d = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "analysis/lf_v6/o1_recovery.json"))
for k, r in d.items():
    G = r["G"]
    vs = sorted({kk.split("|")[1] for kk in G if kk.endswith("0.2")})
    print(k.replace("o1_", ""), "armKL %.2e" % r["arm_kl"])
    for dd in r["depths"]:
        print("   d%s " % dd + " ".join("%s=%.2f" % (v[:-3], G["%s|%s" % (dd, v)]["G"][-1]) for v in vs if "%s|%s" % (dd, v) in G))
