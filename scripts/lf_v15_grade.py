"""lf_v15 grading. math / mcq: boxed answer + math_verify / last stated letter. code: MBPP dev tests or the HumanEval+ test program (base + extra inputs); every program runs in its own process inside a new network namespace (unshare -rn), empty temp directory, CPU / memory / time limits.
Truncated answers count as wrong (the extracted answer is reported separately as 'loose'). python scripts/lf_v15_grade.py --tag dev  ->  $LF_RAW/lf_v15/grade/<tag>/*.json + table"""
import argparse, glob, json, os, resource, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path.insert(0, ROOT + "/src")
from loopfold import lf_v15_tasks as T
from loopfold.registry import MODELS
RAW = T.RAW


def limits():
    resource.setrlimit(resource.RLIMIT_AS, (4 << 30,) * 2); resource.setrlimit(resource.RLIMIT_CPU, (60, 60)); resource.setrlimit(resource.RLIMIT_FSIZE, (16 << 20,) * 2)


def sandbox(code, sec=20, py=sys.executable):
    with tempfile.TemporaryDirectory() as d:
        open(f"{d}/x.py", "w").write(code)
        try: r = subprocess.run(["unshare", "-rn", py, "-I", "x.py"], cwd=d, env={"PATH": "/usr/bin:/bin", "HOME": d}, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=sec, preexec_fn=limits)
        except subprocess.TimeoutExpired: return "timeout"
    return "pass" if r.returncode == 0 else r.stderr.decode(errors="ignore").strip().split("\n")[-1][:80] or f"rc{r.returncode}"


PY = os.environ.get("LF_PY_EP", os.path.join(os.path.dirname(os.path.realpath(__file__)), "../../lf_evalplus/bin/python"))   # has numpy; same version as the evalplus package


def he_tests():
    # HumanEval/32: the exported assertion swaps polynomial and root and rejects its own reference solution; the package's rule is |p(root)| <= 1e-4
    fix = lambda t: t.replace("assert _poly(*candidate(*inp), inp) <= 0.0001", "assert abs(_poly(*inp, candidate(*inp))) <= 0.0001")  # noqa: E731
    return {r.task_id: (r.prompt, r.canonical_solution, r.entry_point, fix(r.test)) for r in T._pq("humanevalplus.parquet").itertuples()}


def he(code, t):
    """official HumanEval+ test program (base + extra inputs with reference outputs, evalplus/humanevalplus) on one solution"""
    return sandbox(t[0] + "\n    pass\n\n" + code + "\n\n" + t[3] + f"\n\ncheck({t[2]})\n", 60, PY) if code.strip() else "no code"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="dev"); ap.add_argument("--match", default=""); ap.add_argument("--selftest", action="store_true"); a = ap.parse_args()
    if a.selftest:
        H = he_tests()
        with ThreadPoolExecutor(24) as X:
            r = list(X.map(lambda t: he(t[0] + t[1], t), H.values())); w = list(X.map(lambda t: he(t[0] + "\n    return None\n", t), H.values()))
        net = sandbox("import socket\nsocket.create_connection(('1.1.1.1', 53), 3)", 10); print("reference solutions pass", r.count("pass"), "of", len(r), [(k, q) for k, q in zip(H, r) if q != "pass"][:5], "| empty solutions pass", w.count("pass"), "| network inside:", net); return
    from transformers import AutoTokenizer; from loopfold.generate import stop_ids; toks = {}
    for f in sorted(glob.glob(f"{RAW}/lf_v15/gen/{a.tag}/*/*/*/*.json")):
        if a.match not in f: continue
        o = f.replace("/gen/", "/grade/"); 
        if os.path.exists(o): continue
        d = json.load(open(f)); m, task = d["model"], f.split("/")[-3].rsplit("_", 1)[0] if not f.split("/")[-3].endswith(("dev_a", "dev_b")) else f.split("/")[-3][:-6]
        if m not in toks: toks[m] = AutoTokenizer.from_pretrained(MODELS[m].path(), trust_remote_code=True)
        I, tk, st = T.load(task), toks[m], set(d.get("stops") or stop_ids(toks[m])); out = []; codes = []
        for r in d["rec"]:
            it = I[r["uid"]]; tx = tk.decode([t for t in r["tokens"] if t not in st], skip_special_tokens=False); trunc = r["reason"] != "stop"; g = dict(uid=r["uid"], n=len(r["tokens"]), trunc=trunc, sec=r["sec"], ttft=r["ttft"], at=r.get("at"), steps=r.get("steps"), miss=r.get("miss"))
            if it["kind"] == "code": g["code"] = T.pick_code(tx, it.get("entry")); codes.append(g)
            else: z = T.grade_text(it, tx); g.update(loose=z["status"] == "correct", pred=z["pred"], how=z["how"])
            out.append(g)
        if codes and task == "codedev":
            with ThreadPoolExecutor(16) as X:
                for g, r in zip(codes, X.map(lambda g: sandbox((I[g["uid"]].get("setup") or "") + "\n" + g["code"] + "\n" + "\n".join(I[g["uid"]]["tests"])) if g["code"].strip() else "no code", codes)): g.update(loose=r == "pass", how=r)
        elif codes:
            H = he_tests()
            with ThreadPoolExecutor(16) as X:
                for g, r in zip(codes, X.map(lambda g: he(g["code"], H[g["uid"]]), codes)): g.update(loose=r == "pass", how=r)
        for g in out: g.pop("code", None); g["ok"] = bool(g["loose"] and not g["trunc"])
        os.makedirs(os.path.dirname(o), exist_ok=True); json.dump(dict({k: d.get(k) for k in ("model", "arm", "arm_id", "B", "n", "wall", "graph_steps", "peak", "cap", "rep")}, task=task, rec=out), open(o, "w")); n = len(out); k = sum(g["n"] for g in out)
        print(f"{m:8s} {task:9s} {d['arm']:8s} B{d['B']:<2d} n={n} acc {100 * sum(g['ok'] for g in out) / n:5.1f} loose {100 * sum(g['loose'] for g in out) / n:5.1f} trunc {100 * sum(g['trunc'] for g in out) / n:5.1f} len {k / n:6.0f} wall {d['wall']:7.1f} ms/tok {d['wall'] / k * 1e3:.3f}", flush=True)


if __name__ == "__main__": main()
