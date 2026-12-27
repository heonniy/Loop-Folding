"""small job lists written by hand-made generators. python scripts/lf_v14_mkjobs.py chk | trace"""
import json, os, sys
PY = os.environ.get("LF_PY_KVP", "python"); T = json.load(open("configs/lf_v12/waves/test.json"))["models"]; out = []; w = sys.argv[1]
if w == "chk":
    for m, g in (("ouro14t", 12), ("ouro26t", 20), ("huginn", 48)): out.append(dict(name=f"grad_{m}", mem=g, cmd=f"CUDA_VISIBLE_DEVICES={{GPU}} OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True {PY} tests/lf_v14_grad_check.py --model {m} --arm '{T[m]['N']}'"))
if w in ("trace", "tr0"):
    S = dict(trace=dict(ouro14t=(64, 32, 1, 50), ouro26t=(64, 24, 1, 68), huginn=(64, 8, 8, 62)), tr0=dict(ouro14t=(8, 8, 1, 20), ouro26t=(8, 8, 1, 30), huginn=(8, 8, 32, 50)))[w]
    for m, (sh, bd, ev, g) in S.items():
        for role, n in (dict(fit=512, cal=128) if w == "trace" else dict(dev=8)).items():
            for p in ("nat", "sol"):
                for s in range(0, n, sh): out.append(dict(name=f"{w}_{m}_{p}_{role}_{s}", mem=g, cmd=f"CUDA_VISIBLE_DEVICES={{GPU}} OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True {PY} scripts/lf_v14_collect.py --model {m} --panel {p} --role {role} --tag {'N' if w == 'trace' else 'smoke'} --n_docs {sh} --skip_docs {s} --bd {bd} --every {ev} --arm '{T[m]['N']}'"))
if w.startswith("own"):      # own<k> <model> <tag> <fit docs> '<body>' : states of a new policy under its own history (no gradients)
    m, tag, nf, body = sys.argv[2:6]; bd, g = dict(ouro14t=(32, 30), ouro26t=(24, 42))[m]
    for role, n in dict(fit=int(nf), cal=128).items():
        for p in ("nat", "sol"):
            for s in range(0, n, 64): out.append(dict(name=f"{w}_{m}_{p}_{role}_{s}", mem=g, cmd=f"CUDA_VISIBLE_DEVICES={{GPU}} OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True {PY} scripts/lf_v14_collect.py --model {m} --panel {p} --role {role} --tag {tag} --grad 0 --n_docs 64 --skip_docs {s} --bd {bd} --every 1 --arm '{body}'"))
if w.startswith("one"):      # one<k> '<name>|<GB>|<command after python>' ..
    for x in sys.argv[2:]: n_, g_, c_ = x.split("|", 2); out.append(dict(name=n_, mem=int(g_), cmd=f"CUDA_VISIBLE_DEVICES={{GPU}} OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True {PY} {c_}"))
if w.startswith("hfit"):      # hfit<k> '<spec>' [tag] [extra] : one job per window, merge afterwards with --merge
    tag = sys.argv[3] if len(sys.argv) > 3 else "N"; ex = sys.argv[4] if len(sys.argv) > 4 else ""
    for si in range(1, 8): out.append(dict(name=f"{w}_{si}", mem=58, cmd=f"CUDA_VISIBLE_DEVICES={{GPU}} OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True {PY} scripts/lf_v14_fit.py --tag {tag} --wins {si} --spec '{sys.argv[2]}' {ex}"))
if w == "early":
    for m, (bd, g) in dict(ouro14t=(32, 34), ouro26t=(24, 48)).items():
        for role, n in dict(fit=256, cal=64).items():
            for p in ("nat", "sol"):
                for s in range(0, n, 64): out.append(dict(name=f"early_{m}_{p}_{role}_{s}", mem=g, cmd=f"CUDA_VISIBLE_DEVICES={{GPU}} OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True {PY} scripts/lf_v14_collect.py --model {m} --panel {p} --role {role} --tag Nearly --early 1 --grad 0 --n_docs 64 --skip_docs {s} --bd {bd} --every 1 --arm '{T[m]['N']}'"))
if w == "resp":
    for m, (bd, g, ev) in dict(ouro14t=(16, 24, 32), ouro26t=(16, 40, 32), huginn=(8, 45, 64)).items():
        for p in ("nat", "sol"):
            for s in (0, 16): out.append(dict(name=f"resp_{m}_{p}_{s}", mem=g, cmd=f"CUDA_VISIBLE_DEVICES={{GPU}} OMP_NUM_THREADS=4 {PY} scripts/lf_v14_resp.py --model {m} --panel {p} --n_docs 16 --skip_docs {s} --bd {bd} --every {ev} --arm '{T[m]['N']}'"))
if w.startswith("off"):      # off:<model>:<part>[:<extra args>]
    for x in sys.argv[2:]: m, p, *e = x.split(":"); out.append(dict(name=f"off_{m}_{p}{'_' + str(abs(hash(e[0])) % 9999) if e else ''}", mem=dict(ouro14t=34, ouro26t=45)[m], cmd=f"CUDA_VISIBLE_DEVICES={{GPU}} OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True {PY} scripts/lf_v14_ouro.py --model {m} --parts {p} --out _{p} {e[0] if e else ''}"))
if w == "gate":      # real-model checks of lf_v14 (tests/lf_v14_checks.py); graph and causal take the lf_v14 strings
    sys.path.insert(0, "scripts"); S1 = json.load(open("configs/lf_v14/waves/s1.json"))["models"]
    for m, g in (("ouro14t", 22), ("ouro26t", 34), ("huginn", 60)):
        A = S1[m]["arms"]; gr = ";".join(A[k] for k in (("K1", "K2", "K4") if m[0] == "o" else ("K0",)))
        for n_, x in [("route", "--part route")] + [(f"parity{i}", f"--part parity --sub {i}/3") for i in range(3)] + [("causal", f"--part causal --arms '{A['K2' if m[0] == 'o' else 'K0']}'")] + [(f"graph{i}", f"--part graph --sub {i}/{gr.count(';') + 1} --arms '{gr}'") for i in range(gr.count(";") + 1)]:
            out.append(dict(name=f"gate_{m}_{n_}", mem=g, cmd=f"CUDA_VISIBLE_DEVICES={{GPU}} OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True {PY} tests/lf_v14_checks.py --model {m} {x}"))
nk = lambda s: "|".join(s.split("|")[:3] + [""] + s.split("|")[4:])  # noqa   (K operator off: the raw stored values are what the corrector starts from)
E_ = "CUDA_VISIBLE_DEVICES={GPU} OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
if w in ("g14", "smk"):      # grad check + small runs of the moment collector | full moments on the lf_v13 fit documents
    A = {m: x["arms"] for m, x in json.load(open("configs/lf_v14/waves/s1.json"))["models"].items()}
    for m, (bd, g, ev, gk, gg) in dict(ouro14t=(32, 62, 1, 2, 60), ouro26t=(24, 95, 1, 2, 110), huginn=(8, 110, 4, 8, 120)).items():
        a0 = A[m]["K0"]; run = lambda tag, p, role, s, n, mem, x: out.append(dict(name=f"{w}_{m}_{tag}_{p}_{role}_{s}", mem=mem, cmd=E_ + f"{PY} scripts/lf_v14_gram.py --model {m} --panel {p} --role {role} --tag {tag} --n_docs {n} --skip_docs {s} --arm '{nk(a0) if tag != 'P' else a0}' {x}"))  # noqa
        if w == "smk":
            out.append(dict(name=f"grad_{m}", mem=dict(ouro14t=12, ouro26t=20, huginn=48)[m], cmd=E_ + f"{PY} tests/lf_v14_grad_check.py --model {m} --arm '{a0}'"))
            run("smK", "sol", "cal", 0, 4, g, f"--bd 4 --kv 1 --every {ev}"); run("smG", "sol", "cal", 0, 4, gg, f"--bd 4 --kg {gk}"); run("smP", "sol", "cal", 0, 4, 60, f"--bd 4 --p 1 --every {ev}")
        else:
            for p in ("nat", "sol"):
                for role, n, sh in (("fit", 1024, 256), ("act", 512, 256), ("cal", 128, 128)):
                    for s in range(0, n, sh): run("P", p, role, s, sh, dict(ouro14t=40, ouro26t=55, huginn=122)[m], f"--bd {bd} --p 1 --every {dict(huginn=2).get(m, 1)}" + (" --tr 1" if role == "cal" and m[0] == "o" else ""))
if w == "obj":      # S2: one structure, features, rank, documents and search budget (lf_v13's final corrector fit); only the loss changes
    for m, x, g in (("ouro14t", "--feats d --lam 3 --iters 60", 60), ("ouro26t", "--repl 1 --feats d+e1+u --lam 10 --iters 60 --direct 1", 75)):
        for l in ("l2", "kl", "nll", "ex", "ex0.01", "ex0.1", "ex1"): out.append(dict(name=f"obj_{m}_{l}", mem=g, cmd=E_ + f"{PY} scripts/lf_v14_ouro.py --model {m} --parts klf --tag R1 --n 1024 --mom .5 --eta .25 {x} --loss {l} --out _obj_{l} --save O_{l}"))
if w in ("kv14", "kg14", "kz14"):      # S3 moments under the history of the arm the corrector is for (K operator off)
    A = {m: x["arms"] for m, x in json.load(open("configs/lf_v14/waves/s1.json"))["models"].items()}
    for m, (bd, g, ev, gg, gk) in dict(ouro14t=(32, 42, 1, 70, 2), ouro26t=(24, 80, 1, 75, 2), huginn=(8, 122, 4, 122, 8)).items():
        if w == "kz14" and m == "huginn": continue
        for p in ("nat", "sol"):
            for role, n, sh in ((("fit", 512, 256), ("cal", 128, 128)) if w != "kg14" else (("fit", 256, 128), ("cal", 64, 64))):
                for s in range(0, n, sh): out.append(dict(name=f"{w}_{m}_{p}_{role}_{s}", mem=g if w != "kg14" else gg, cmd=E_ + f"{PY} scripts/lf_v14_gram.py --model {m} --panel {p} --role {role} --tag {dict(kv14='K', kg14='G', kz14='Kz')[w]} --n_docs {sh} --skip_docs {s} --bd {bd if w != 'kg14' else max(2, bd // 4) if m == 'huginn' else bd // 2} --{f'kv 1 --every {ev}' if w != 'kg14' else f'kg {gk}'} --arm '{nk(A[m]['K0']) if w != 'kz14' else nk(A[m]['K2'].rsplit('|', 1)[0] + '|')}'"))
if w == "hnb":      # S2: the response read from the neighbouring lanes as an extra observable of C2 (nb2), of the last map (nb) or both; same loss, rank and documents as B13's fit
    for n, m, x, g in (("G2n", "ouro14t", "--feats d+nb --lam 3", 70), ("G2m", "ouro14t", "--feats d --lam 3 --fe2 nb2", 90), ("G2mn", "ouro14t", "--feats d+nb --lam 3 --fe2 nb2", 90), ("G2x", "ouro14t", "--repl 1 --feats d+e1+u+nb+nb2 --lam 10 --direct 1", 90),
                       ("G2xn", "ouro26t", "--repl 1 --feats d+e1+u+nb+nb2 --lam 10 --direct 1", 90), ("G2pn", "ouro26t", "--repl 1 --feats d+e1+u+nb --lam 10 --fe2 nb2", 90), ("G2pm", "ouro26t", "--repl 1 --feats d+e1+u --lam 10 --fe2 nb2", 90)):
        out.append(dict(name=f"hnb_{m}_{n}", mem=g, cmd=E_ + f"{PY} scripts/lf_v14_ouro.py --model {m} --parts klf --tag R1 --n 1024 --mom .5 --eta .25 --iters 60 {x} --out _{n} --save {n}"))
if w == "fork":      # S1: one position / 32 consecutive positions replaced, then the baseline continues (losses now and over the next 1 / 8 / 32 tokens)
    for m, g in (("ouro14t", 50), ("ouro26t", 85)):
        A = {k: v for k, v in json.load(open("configs/lf_v14/waves/s1.json"))["models"][m]["arms"].items()}
        for tag, b, c in (("W0_K1", "W0", "K1"), ("W0_K2", "W0", "K2"), ("K1_K2", "K1", "K2")):
            for p in ("nat", "sol"):
                for m_ in (1, 32):
                    for s in (0, 16): out.append(dict(name=f"fork_{m}_{tag}_{p}_{m_}_{s}", mem=g, cmd=E_ + f"{PY} scripts/lf_v14_fork.py --model {m} --panel {p} --role ext --tag {tag}_s{s} --base '{A[b]}' --cand '{A[c]}' --m {m_} --fut 32 --n_docs 16 --skip_docs {s} --bd 4"))
open(f"configs/lf_v14/{w}.jobs", "w").write("\n".join(map(json.dumps, out)) + "\n"); print(w, len(out))
