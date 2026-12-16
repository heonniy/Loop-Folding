"""collect $LF_RAW/lf_v2/<benchdir>/*.json into one table. python analysis/lf_v2_bench_agg.py bench1 results/lf_v2/phase1/bench.json"""
import glob
import json
import os
import sys

RAW = os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw")) + "/lf_v2"
out = []
for f in sorted(glob.glob(f"{RAW}/{sys.argv[1]}/*.json")):
    m, sn = os.path.basename(f)[:-5].split("_", 1)
    d = json.load(open(f))
    rows = d["rows"] if isinstance(d, dict) and "rows" in d else d
    for r in rows:
        out.append(dict(r, model=m, sched_name=sn))
json.dump(out, open(sys.argv[2], "w"), indent=1)
K = {}
for r in out:
    K.setdefault((r["model"], r["sched_name"], r.get("B"), r.get("ctx")), []).append(r)
for k, v in K.items():
    b = next((x for x in v if x["item"] == "native"), None)
    s = next((x for x in v if x["item"] == "stale"), None)
    print(k, " ".join(f"{x['item']}:{x['ms_med']:.2f}" + (f"(x{b['ms_med'] / x['ms_med']:.2f},{x['ms_med'] - s['ms_med']:+.2f})" if b and s and x is not b else "") for x in v))
