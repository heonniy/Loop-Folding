"""small job lists written by hand-made generators. python scripts/lf_v13_mkjobs.py chk | trace"""
import json, os, sys
PY = os.environ.get("LF_PY_KVP", "python"); T = json.load(open("configs/lf_v12/waves/test.json"))["models"]; out = []; w = sys.argv[1]
if w == "chk":
    for m, g in (("ouro14t", 12), ("ouro26t", 20), ("huginn", 48)): out.append(dict(name=f"grad_{m}", mem=g, cmd=f"CUDA_VISIBLE_DEVICES={{GPU}} OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True {PY} tests/lf_v13_grad_check.py --model {m} --arm '{T[m]['N']}'"))
if w in ("trace", "tr0"):
    S = dict(trace=dict(ouro14t=(64, 32, 1, 50), ouro26t=(64, 24, 1, 68), huginn=(64, 8, 8, 62)), tr0=dict(ouro14t=(8, 8, 1, 20), ouro26t=(8, 8, 1, 30), huginn=(8, 8, 32, 50)))[w]
    for m, (sh, bd, ev, g) in S.items():
        for role, n in (dict(fit=512, cal=128) if w == "trace" else dict(dev=8)).items():
            for p in ("nat", "sol"):
                for s in range(0, n, sh): out.append(dict(name=f"{w}_{m}_{p}_{role}_{s}", mem=g, cmd=f"CUDA_VISIBLE_DEVICES={{GPU}} OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True {PY} scripts/lf_v13_collect.py --model {m} --panel {p} --role {role} --tag {'N' if w == 'trace' else 'smoke'} --n_docs {sh} --skip_docs {s} --bd {bd} --every {ev} --arm '{T[m]['N']}'"))
if w.startswith("own"):      # own<k> <model> <tag> <fit docs> '<body>' : states of a new policy under its own history (no gradients)
    m, tag, nf, body = sys.argv[2:6]; bd, g = dict(ouro14t=(32, 30), ouro26t=(24, 42))[m]
    for role, n in dict(fit=int(nf), cal=128).items():
        for p in ("nat", "sol"):
            for s in range(0, n, 64): out.append(dict(name=f"{w}_{m}_{p}_{role}_{s}", mem=g, cmd=f"CUDA_VISIBLE_DEVICES={{GPU}} OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True {PY} scripts/lf_v13_collect.py --model {m} --panel {p} --role {role} --tag {tag} --grad 0 --n_docs 64 --skip_docs {s} --bd {bd} --every 1 --arm '{body}'"))
if w.startswith("one"):      # one<k> '<name>|<GB>|<command after python>' ..
    for x in sys.argv[2:]: n_, g_, c_ = x.split("|", 2); out.append(dict(name=n_, mem=int(g_), cmd=f"CUDA_VISIBLE_DEVICES={{GPU}} OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True {PY} {c_}"))
if w.startswith("hfit"):      # hfit<k> '<spec>' [tag] [extra] : one job per window, merge afterwards with --merge
    tag = sys.argv[3] if len(sys.argv) > 3 else "N"; ex = sys.argv[4] if len(sys.argv) > 4 else ""
    for si in range(1, 8): out.append(dict(name=f"{w}_{si}", mem=58, cmd=f"CUDA_VISIBLE_DEVICES={{GPU}} OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True {PY} scripts/lf_v13_fit.py --tag {tag} --wins {si} --spec '{sys.argv[2]}' {ex}"))
if w == "early":
    for m, (bd, g) in dict(ouro14t=(32, 34), ouro26t=(24, 48)).items():
        for role, n in dict(fit=256, cal=64).items():
            for p in ("nat", "sol"):
                for s in range(0, n, 64): out.append(dict(name=f"early_{m}_{p}_{role}_{s}", mem=g, cmd=f"CUDA_VISIBLE_DEVICES={{GPU}} OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True {PY} scripts/lf_v13_collect.py --model {m} --panel {p} --role {role} --tag Nearly --early 1 --grad 0 --n_docs 64 --skip_docs {s} --bd {bd} --every 1 --arm '{T[m]['N']}'"))
if w == "resp":
    for m, (bd, g, ev) in dict(ouro14t=(16, 24, 32), ouro26t=(16, 40, 32), huginn=(8, 45, 64)).items():
        for p in ("nat", "sol"):
            for s in (0, 16): out.append(dict(name=f"resp_{m}_{p}_{s}", mem=g, cmd=f"CUDA_VISIBLE_DEVICES={{GPU}} OMP_NUM_THREADS=4 {PY} scripts/lf_v13_resp.py --model {m} --panel {p} --n_docs 16 --skip_docs {s} --bd {bd} --every {ev} --arm '{T[m]['N']}'"))
if w.startswith("off"):      # off:<model>:<part>[:<extra args>]
    for x in sys.argv[2:]: m, p, *e = x.split(":"); out.append(dict(name=f"off_{m}_{p}{'_' + str(abs(hash(e[0])) % 9999) if e else ''}", mem=dict(ouro14t=34, ouro26t=45)[m], cmd=f"CUDA_VISIBLE_DEVICES={{GPU}} OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True {PY} scripts/lf_v13_ouro.py --model {m} --parts {p} --out _{p} {e[0] if e else ''}"))
open(f"configs/lf_v13/{w}.jobs", "w").write("\n".join(map(json.dumps, out)) + "\n"); print(w, len(out))
