"""S0: rp wave (lf_v14 executor) against the stored lf_v13 test / test2 rows, token by token. python scripts/lf_v14_replay.py -> analysis/lf_v14/replay.json"""
import glob, json, os
import numpy as np
RAW = os.environ["LF_RAW"]; out = {}


def rows(base, m, p, ref=False):
    o = {}
    for f in sorted(glob.glob(f"{base}/{m}/{p}_test/*/b*.npz")):
        z = np.load(f); us = tuple(map(str, z["uids"]))
        for i, n in enumerate(map(str, z["arms"])):
            for d, u in enumerate(us): o[(n, u)] = (us, z["nll"][i, d][z["valid"][d]], z["nat_nll"][d][z["valid"][d]])
    return o


for m in ("ouro14t", "ouro26t", "huginn"):
    for p in ("nat", "sol"):
        A = {**rows(f"{RAW}/lf_v14/rp", m, p), **rows(f"{RAW}/lf_v14/rp2", m, p)}; B = {**rows(f"{RAW}/lf_v13/test2", m, p), **rows(f"{RAW}/lf_v13/test", m, p)}
        for n in sorted({k[0] for k in A} - {"base"}):
            K = [k for k in A if k[0] == n and k in B]; same = [k for k in K if A[k][0] == B[k][0]]; df = [float(np.abs(A[k][1] - B[k][1]).max()) if len(A[k][1]) == len(B[k][1]) else 9e9 for k in same]
            out[f"{m}|{p}|{n}"] = dict(docs=sum(k[0] == n for k in A), compared=len(same), other_batch=len(K) - len(same), bit_equal=int(sum(d == 0 for d in df)), max_abs=max(df, default=None))
os.makedirs("analysis/lf_v14", exist_ok=True); json.dump(out, open("analysis/lf_v14/replay.json", "w"), indent=1); [print(k, v) for k, v in out.items()]
