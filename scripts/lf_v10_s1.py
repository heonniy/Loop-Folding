"""S1 job lines. python scripts/lf_v10_s1.py v9 | new   (v9: the frozen lf_v9 operators; new: representatives named in configs/lf_v10/s2b.json 'forks')"""
import json, os, sys
from lf_v10_jobs import B, V8, body, f_
w = sys.argv[1]; J = []


def fork(m, t, b, c):
    for p in ("nat", "sol"):
        for n in (1, 32):
            for k in range(0, 16, 8 if m[0] == "o" else 4): J.append((f"fork_{t}_{m}_{p}_{n}_{k}", f"scripts/lf_v10_fork.py --model {m} --panel {p} --m {n} --tag {t} --base '{b}' --cand '{c}' --skip_docs {k} --n_docs {8 if m[0] == 'o' else 4}"))


def diag(m, t, arm):
    for p in ("nat", "sol"):
        for k in range(0, 16, 16 if m[0] == "o" else 8): J.append((f"diag_{t}_{m}_{p}_{k}", f"scripts/lf_v10_diag.py --model {m} --panel {p} --tag {t} --arm '{arm}' --skip_docs {k} --n_docs {16 if m[0] == 'o' else 8}"))


if w == "v9":
    for m in B:
        fork(m, "v9P", body(m, P=V8[m][0]), body(m)); diag(m, "v9P", body(m))
        if m == "ouro26t": fork(m, "v9Poff", body(m, "", "", ""), body(m, None, "", ""))
else:
    for m, q in json.load(open("configs/lf_v10/s2b.json"))["forks"].items():
        for t, (b, c) in q.items(): fork(m, t, b, c)
        for t, x in json.load(open("configs/lf_v10/s2b.json"))["diag"].get(m, {}).items(): diag(m, t, x)
for n, c in J: print(json.dumps({"name": n, "cmd": "PYTHONPATH=src:scripts $LF_PY_KVP " + c}))
