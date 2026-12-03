"""Freeze sample IDs + discovery/held-out split before any pilot. Writes configs/selection.json (IDs only)."""
import hashlib, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from loopfold.data import freeze_selection, REVS, load
sel = freeze_selection()
summary = {}
for ds, v in sel.items():
    items = {x["uid"]: x for x in load(ds)}
    for part in ("discovery", "heldout"):
        from collections import Counter
        summary[f"{ds}/{part}"] = {"n": len(v[part]), "strata": dict(Counter(items[u]["stratum"] for u in v[part]))}
out = {"seed_note": "frozen 2026-12-03 before any pilot run", "revisions": REVS, "selection": sel, "summary": summary}
s = json.dumps(out, indent=1, sort_keys=True)
out["sha256"] = hashlib.sha256(s.encode()).hexdigest()
os.makedirs("configs", exist_ok=True)
json.dump(out, open("configs/selection.json", "w"), indent=1, sort_keys=True)
print(json.dumps(summary, indent=1)); print("sha", out["sha256"])
