"""python scripts/lf_v11_fitjobs.py <queue> <model> <trace tag> <key prefix> [n] : the Ouro H family on one trace: step 1 lane-1 / two-lane fits, step 2 last-lane objectives (run after step 1: one job runs both in order)"""
import json, sys
q, m, tag, pre = sys.argv[1:5]; n = sys.argv[5] if len(sys.argv) > 5 else "256"; PY = "$LF_PY_KVP"; J = []
H = lambda k, spec: f"{PY} scripts/lf_v11_fitH.py --model {m} --tag {tag} --n {n} --out _{pre}{k} --specs '{spec}' --save {pre}{k}"  # noqa
G = lambda k, f, l1="-": f"{PY} scripts/lf_v11_gn.py --model {m} --tag {tag} --n {n} --it 30 --feats {f} --lane1 {l1} --out _{pre}{k} --save {pre}{k}"  # noqa
D = {"chain": [H("c", "e1>d"), G("gc", "d", pre + "c")], "chainx": [H("cu", "e1>d,dr,u"), G("gcu", "d,dr,u", pre + "c0")], "inter": [H("i", "p:e1,dr,u>d,u")], "direct": [G("gd", "e1,dr,u")], "final": [G("gf", "dr,u")], "e1only": [G("ge", "e1")], "state": [H("s", "e1,u,v,b>d,dr,e1,u,v,b")]}
D["chainx"].insert(1, H("c0", "e1>d"))
for k, v in D.items(): J.append(dict(name=f"{pre}{k}_{m}", mem=60 if m == "ouro26t" else 45, cmd="export CUDA_VISIBLE_DEVICES={GPU}; " + " && ".join(v)))
open(f"configs/lf_v11/{q}.jobs", "a").write("\n".join(map(json.dumps, J)) + "\n"); print(len(J))
