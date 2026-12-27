"""lf_v14 S4: one place, one token, the real remaining schedule. python scripts/lf_v14_s4.py s4o|s4h
in  |delta| / |z| at the place, out |change of the last state| / |last state|, ratio out / in, KL(no change || change), dNLL and dKL(Full || .) with paired document bootstrap. E = full error of that depth, T = response to the
input change, Q / R = random directions of the same size, amplitude after the letter. A direction 'recovers' when out / in is small, it 'helps' when dNLL < 0: two different observations."""
import collections, glob, json, os, sys
import numpy as np
w = sys.argv[1]; RAW = os.environ["LF_RAW"] + "/lf_v14"; D, rng, J = collections.defaultdict(dict), np.random.default_rng(0), {}
for f in sorted(glob.glob(f"{RAW}/{w}/*/*/*/b*.npz")):
    m, p = f.split("/")[-4], f.split("/")[-3].split("_")[0]; z = np.load(f)
    if "i_in" not in z: continue
    N = [str(x) for x in z["arms"]]; V = z["valid"]; b = N.index("N_own")
    for i, n in enumerate(N):
        if not n.startswith("f_"): continue
        for d, u in enumerate(map(str, z["uids"])):
            v = V[d]; D[m, p, n[2:-4] if n.endswith("_own") else n[2:]][u] = np.array([v.sum(), z["i_in"][i, d][v].sum(), z["i_out"][i, d][v].sum(), z["i_kl"][i, d][v].sum(), (z["nll"][i, d] - z["nll"][b, d])[v].sum(), (z["kl"][i, d] - z["kl"][b, d])[v].sum()], float)
for (m, p, n), o in sorted(D.items()):
    q = np.stack(list(o.values())); s = q.sum(0); ix = rng.integers(0, len(q), (4000, len(q))); ci = lambda k: [float(x) for x in np.percentile(q[ix][:, :, k].sum(1) / q[ix][:, :, 0].sum(1), [2.5, 97.5])]  # noqa
    J.setdefault(m, {}).setdefault(n, {})[p] = dict(docs=len(q), inj=s[1] / s[0], out=s[2] / s[0], ratio=s[2] / max(s[1], 1e-12), kl0=s[3] / s[0], dnll=[s[4] / s[0], *ci(4)], dkl=[s[5] / s[0], *ci(5)])
os.makedirs("analysis/lf_v14", exist_ok=True); json.dump(J, open(f"analysis/lf_v14/{w}.json", "w"), indent=1)
for m, A in J.items():
    print("\n##", m, {p: x["docs"] for p, x in next(iter(A.values())).items()}, "place_kind amplitude | in, out/in, KL0, dNLL, dKL per panel")
    for n, r in A.items(): print(f"{n:12s} " + " | ".join(f"in {x['inj']:.3f} out/in {x['ratio']:.3f} KL0 {x['kl0']:.5f} dNLL {x['dnll'][0]:+.4f}{'*' if x['dnll'][1] * x['dnll'][2] > 0 else ' '} dKL {x['dkl'][0]:+.4f}{'*' if x['dkl'][1] * x['dkl'][2] > 0 else ' '}" for x in r.values()))
