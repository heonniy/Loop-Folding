"""corrop-v5: actual-run manifest (configs/corrop_v5_actual_manifest.json; copy of corrop_v5_manifest.py) — every executed job with its exact command
template (from configs/corrop_v5_jobs/*.jobs; environment variables $LF_PY_KVP / $LF_PY_LF / $LF_RAW are left
unexpanded), queue, GPU, start/end, status, plus code revision, split / fresh-selection hashes, SHA-256 of every
profile file used (profiles themselves stay in the raw store) and package versions.

python analysis/corrop_v5_manifest.py --out configs/corrop_v5_actual_manifest.json
"""
import argparse
import glob
import hashlib
import json
import os
import subprocess
import time

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
args = ap.parse_args()
RAW = os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw"))
ROOT = os.path.join(os.path.dirname(__file__), "..")
tmpl = {}
for jf in sorted(glob.glob(f"{ROOT}/configs/corrop_v5_jobs/*.jobs")):
    for l in open(jf):
        if l.strip():
            j = json.loads(l)
            tmpl[j["name"]] = {"jobs_file": os.path.relpath(jf, ROOT), "cmd": j["cmd"]}
ts = lambda t: time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(t)) if t else None  # noqa: E731
jobs = []
for f in sorted(glob.glob(f"{RAW}/corrop/v5queue/*/*.json")):
    q = os.path.basename(os.path.dirname(f))
    j = json.load(open(f))
    n = os.path.basename(f)[:-5]
    t = tmpl.get(n, {})
    jobs.append({"queue": q, "name": n, "jobs_file": t.get("jobs_file"), "cmd": t.get("cmd"), "gpu": j.get("gpu"),
                 "status": j.get("status"), "rc": j.get("rc"), "started": ts(j.get("started")), "ended": ts(j.get("ended"))})


def sha(p):
    return hashlib.sha256(open(os.path.join(ROOT, p), "rb").read()).hexdigest() if os.path.exists(os.path.join(ROOT, p)) else None


def ver(mod):
    try:
        return __import__(mod).__version__
    except Exception:  # noqa: BLE001
        return None


rev = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
profiles = {}
for j in jobs:
    for tok in (j["cmd"] or "").split():
        if tok.endswith(".pt") or ".pt," in tok:
            for p in tok.split(","):
                rp = p.replace("$LF_RAW", RAW)
                if p not in profiles and os.path.exists(rp):
                    profiles[p] = hashlib.sha256(open(rp, "rb").read()).hexdigest()
man = {"protocol": "corrop-v5", "generated": ts(time.time()), "code_revision_at_generation": rev,
       "plan": "docs/CORROP_V5_FINAL_CORRECTOR_H200.md", "search_config": "configs/corrop_v5_search.json",
       "search_config_sha256": sha("configs/corrop_v5_search.json"),
       "split_files_sha256": {os.path.relpath(p, ROOT): sha(os.path.relpath(p, ROOT))
                              for p in sorted(glob.glob(f"{ROOT}/configs/corrop_v5_splits/*.json"))},
       "profile_files_sha256": profiles,
       "packages": {m: ver(m) for m in ("torch", "transformers", "numpy")},
       "raw_store": "$LF_RAW/corrop/v5/<splitdir>_<split>/<model>/<exp>_<tag>/ (outside Git)",
       "n_jobs": len(jobs), "jobs": jobs}
json.dump(man, open(args.out, "w"), indent=1)
print("jobs", len(jobs), "unmatched templates", sum(1 for j in jobs if j["cmd"] is None))
