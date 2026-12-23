"""lf_v8: recompute single batches of a finished wave in a fresh process and compare every stored array bit by bit.
python scripts/lf_v8_replay.py <wave> <job name> <batch index> -> results/lf_v8/replay/<job>_b<index>.json (output goes to exp '<wave>_replay', never read by agg/join)"""
import glob, json, os, runpy, shlex, sys
import numpy as np
wave, job, bi = sys.argv[1], sys.argv[2], int(sys.argv[3]); H = os.path.dirname(os.path.abspath(__file__)); RAW = os.environ["LF_RAW"] + "/lf_v8"
cmd = next(json.loads(s)["cmd"] for s in open(f"{H}/../configs/lf_v8/{wave}.jobs") if json.loads(s)["name"] == job); av = shlex.split(cmd)[2:]
g = lambda k: av[av.index(k) + 1]  # noqa
av[av.index("--exp") + 1] = f"{wave}_replay"; sys.argv = [f"{H}/lf_v8_roll.py"] + av; sys.path.insert(0, H); real = os.path.exists; pre = f"b{int(g('--skip_docs')):03d}_"
os.path.exists = lambda p: (os.path.basename(str(p))[5:8] != f"{bi:03d}") if os.path.basename(str(p)).startswith(pre) and str(p).endswith(".npz") else real(p)   # every other batch counts as present
runpy.run_path(sys.argv[0], run_name="__main__")
f = lambda e: glob.glob(f"{RAW}/{e}/{g('--model')}/{g('--panel')}_{g('--role')}/{g('--tag')}/{pre}{bi:03d}_*.npz")  # noqa
A, B = f(wave), f(f"{wave}_replay"); assert len(A) == 1 and len(B) == 1, (A, B)
a, b = np.load(A[0]), np.load(B[0]); keys = [k for k in a.files if k != "sec"]; assert set(a.files) == set(b.files)
out = {k: bool(np.array_equal(a[k], b[k], equal_nan=a[k].dtype.kind == "f")) for k in keys}; dm = {k: float(np.nanmax(np.abs(a[k].astype(float) - b[k].astype(float)))) for k in ("kl", "nll", "nat_nll")}
os.makedirs(f"{H}/../results/lf_v8/replay", exist_ok=True); json.dump(dict(job=job, batch=bi, uids=[str(u) for u in a["uids"]], arms=len(a["arms"]), equal=out, max_abs=dm), open(f"{H}/../results/lf_v8/replay/{job}_b{bi}.json", "w"), indent=1)
print("REPLAY", job, bi, "ALL EQUAL" if all(out.values()) else f"DIFF {[k for k, v in out.items() if not v]}", dm)
