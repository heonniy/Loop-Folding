"""Gate C0: freeze the held-out E0-1 confirmation plan and the cap-sensitivity subset from the *discovery* pilot only.

Eligibility (README E0-1): full-depth accuracy >= 15% (MCQ: above 10% chance), not floor/ceiling-saturated stratum,
half-depth loss ~>= 5 pp as a screening heuristic; plus depth-insensitive controls. Held-out data is not read here.

python scripts/make_heldout_plan.py   -> configs/heldout_plan.json, configs/uids/*.txt
"""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from loopfold.data import load  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
RAW = os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw"))
os.makedirs(f"{ROOT}/configs/uids", exist_ok=True)

# (model, depths, [(ds, strata or None)], role) -- predeclared from the discovery pilot (results/category0/e01_pilot.json)
PLAN = [
    ("ouro14t", [2, 4], [("math500", None), ("mmlupro", None), ("gsmp", None), ("gsmsym", None),
                         ("smallmath", ["L2", "L3"])],
     "target: D vs D/2 loss on MATH500 (+17.8pp), MMLU-Pro (+16.7pp), GSM-P (+6.0pp), SmallMath L2-L3; GSM-Sym = "
     "depth-insensitive control (+2.1pp, CI spans 0)"),
    ("huginn", [8, 16, 32], [("gsmp", None), ("gsmsym", None), ("math500", ["L1", "L2", "L3"]), ("smallmath", ["L1"])],
     "half depth (16) shows no loss; depth cliff is between 8 and 16. Confirm (i) d8 << d32 (ii) d16 ~= d32 and the "
     "discovery counterexample d16 > d32 on MATH500 (-5.9pp). d4 = 0% on every benchmark at discovery -> not rerun. "
     "MMLU-Pro and SmallMath L2+ are floor -> excluded"),
    ("dory", [1, 2, 4], [("gsmp", None), ("gsmsym", None)],
     "depth-insensitive control: no D/2 loss on any benchmark at discovery; only d1 showed ~4-5pp loss on GSM. "
     "MATH500/MMLU-Pro/SmallMath: no depth effect and heavy cap truncation -> descriptive only, not rerun"),
    # added after the Ouro-2.6B discovery pilot completed (same rule; held-out still unseen)
    ("ouro26t", [2, 4], [("math500", None), ("smallmath", ["L2", "L3", "L4"]), ("mmlupro", None), ("gsmsym", None)],
     "target: D vs D/2 loss on MATH500 (+20.8pp), SmallMath L2-L4 (+8.0pp overall; L2 +16, L4 +20); MMLU-Pro borderline "
     "(+6.2pp, CI spans 0); GSM-Sym = control (+3.1pp, CI spans 0). GSM-P at ceiling (97/97) -> excluded"),
]

SEL = json.load(open(f"{ROOT}/configs/selection.json"))["selection"]
items_by_ds = {}
plan = {"rule": __doc__.strip().splitlines()[2:4], "caps": {"ouro14t": 8192, "ouro26t": 8192, "dory": 8192,
                                                           "huginn": 3584}, "runs": []}
for model, depths, sets, role in PLAN:
    uids = []
    for ds, strata in sets:
        if ds not in items_by_ds:
            items_by_ds[ds] = {x["uid"]: x for x in load(ds)}
        uids += [u for u in SEL[ds]["heldout"] if strata is None or items_by_ds[ds][u]["stratum"] in strata]
    fn = f"configs/uids/heldout_{model}.txt"
    open(f"{ROOT}/{fn}", "w").write("\n".join(uids) + "\n")
    plan["runs"].append({"model": model, "depths": depths, "sets": [{"ds": d, "strata": s} for d, s in sets],
                         "n_problems": len(uids), "uids_file": fn, "role": role})
    print(model, depths, len(uids))

# cap-sensitivity subset: discovery items truncated at D or D/2 for Ouro-1.4B on MATH500 / MMLU-Pro, rerun at 16384
cap = set()
for d in (2, 4):
    for f in glob.glob(f"{RAW}/e01/pilot/ouro14t/d{d}/*_discovery*.jsonl"):
        for r in map(json.loads, open(f)):
            if r["ds"] in ("math500", "mmlupro") and r["finish"] != "stop":
                cap.add(r["uid"])
cap = sorted(cap)
open(f"{ROOT}/configs/uids/capsens_ouro14t.txt", "w").write("\n".join(cap) + "\n")
plan["capsens"] = {"model": "ouro14t", "depths": [2, 4], "cap": 16384, "n_problems": len(cap),
                   "uids_file": "configs/uids/capsens_ouro14t.txt",
                   "selection": "discovery MATH500+MMLU-Pro items truncated at 8192 at d2 or d4"}
print("capsens", len(cap))
json.dump(plan, open(f"{ROOT}/configs/heldout_plan.json", "w"), indent=1)
