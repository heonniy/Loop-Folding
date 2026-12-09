"""corrop-v5 V0: fresh, family-disjoint dev/fit/cal/test/ar data, frozen BEFORE any v5 fitting (adapted from
corrop_v4_fresh.py). Every v2/v3/v4 role (incl. v4 fresh test) is exposed and excluded.

v5 fresh sources (both never selected before):
  * gsm8ktr  = GSM8K TRAIN split (GSM-Platinum / GSM-P / GSM-Symbolic derive from GSM8K TEST; train/test near-duplicates
               are removed by the char-5gram Jaccard rule against every used row, gsmsym via its original question);
  * mmluprox = MMLU-Pro categories biology/business/computer science/economics/health/philosophy/other.
No fresh MATH-style source is available offline (MATH-500 fully used): reported as shortfall.
The original v4 docstring follows.

corrop-v4 V0: fresh, family-disjoint fit/cal/test/ar data, frozen BEFORE any v4 tuning (adapted from corrop_v3_fresh.py).

Used = everything excluded by corrop-v3 PLUS every corrop-v3 fresh uid (test/policy roles; exposed).

Old Cat0/C1F/corrop-v2 data (configs/selection.json discovery+heldout of all 5 datasets, incl. every split role) are
exposed. Fresh pool = rows never selected, minus every group that touches a used row:
  * mmlupro (6 predeclared subjects) unused question_ids, and mmluprom (MMLU-Pro math category; new family);
  * gsmsym template families (GSM8K original_id) never selected AND whose original GSM8K question is not a near-duplicate
    of any used item (GSM-Platinum is GSM8K test; GSM-P/Sym original families are grouped jointly);
  * smallmath / math500 / gsmp: no unused rows (reported as shortage).
Groups = dataset group (question / original family) U char-5gram Jaccard >= 0.6 near-duplicates (vs used and within
fresh). Whole groups go to one role. One instance per group (gsmsym: one variant per family, round-robin main/p1/p2).

  python scripts/corrop_v4_fresh.py --freeze                  # configs/corrop_v3_splits/fresh_selection.json
  python scripts/run_gen.py --selection configs/corrop_v4_splits/fresh_selection.json --sets mmlupro:v4fresh,... \
      --tag v4ref ...                                          # native full-depth greedy references (raw, outside Git)
  python scripts/corrop_v4_fresh.py --positions --model huginn # configs/corrop_v4_splits/split_huginn.json
"""
import argparse
import glob
import hashlib
import json
import os
import random
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from loopfold.data import load, build_prompt, stable_int  # noqa: E402
from loopfold.c1f import UnionFind, near_duplicate_pairs  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = f"{ROOT}/configs/corrop_v5_splits"
RAW = os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw"))
DATA = os.environ.get("LF_DATA", os.path.expanduser("~/lf_data"))
SEED = 202612095
OLD_DS = ["smallmath", "gsmp", "math500", "mmlupro", "gsmsym"]
# targets (problems) per role and fresh source; one shared fresh set for all models
TARGETS = {"test": {"gsm8ktr": 120, "mmluprox": 80}, "ar": {"gsm8ktr": 70, "mmluprox": 30},
           "fit": {"gsm8ktr": 64, "mmluprox": 36}, "cal": {"gsm8ktr": 40, "mmluprox": 24},
           "dev": {"gsm8ktr": 16, "mmluprox": 8}}
NPOS = 8

ap = argparse.ArgumentParser()
ap.add_argument("--freeze", action="store_true")
ap.add_argument("--positions", action="store_true")
ap.add_argument("--model")
ap.add_argument("--jaccard", type=float, default=0.6)
args = ap.parse_args()
os.makedirs(OUT, exist_ok=True)


def h(s):
    return stable_int(f"{SEED}|{s}")


def digest(o):
    return hashlib.sha256(json.dumps(o, sort_keys=True).encode()).hexdigest()


if args.freeze:
    SEL = json.load(open(f"{ROOT}/configs/selection.json"))["selection"]
    used = {u for ds in OLD_DS for sp in ("discovery", "heldout") for u in SEL[ds].get(sp, [])}
    # every uid referenced by any old split file (C1F / corrop-v2 roles) is also used (should be a subset)
    for f in glob.glob(f"{ROOT}/configs/c1f/split_*.json"):
        s = json.load(open(f))
        if "roles" in s:
            for us in s["roles"].values():
                used |= set(us)
    for fz in ("corrop_v3_splits", "corrop_v4_splits"):
        for us in json.load(open(f"{ROOT}/configs/{fz}/fresh_selection.json"))["roles"].values():
            used |= set(us)
    items = {}
    for ds in OLD_DS + ["mmluprom", "gsm8ktr", "mmluprox"]:
        for it in load(ds):
            items[it["uid"]] = it
    orig = {}
    for var in ("main", "p1", "p2"):
        for l in open(f"{DATA}/apple/GSM-Symbolic/{var}/test.jsonl"):
            r = json.loads(l)
            orig[f"gsmsym/{var}/{r['id']}/{r['instance']}"] = r["original_question"]
    uf = UnionFind()
    for u, it in items.items():
        fam = it["group"] if it["ds"] != "mmluprom" else it["group"]  # mmluprom shares the mmlupro question-id space
        uf.union(u, f"{'mmlupro' if it['ds'] in ('mmlupro', 'mmluprom', 'mmluprox') else it['ds']}::{fam}")
    # near-duplicates over used + candidate fresh texts (gsmsym by original question: one text per family suffices)
    cand_ds = {"gsm8ktr", "mmluprox"}
    fresh0 = [u for u, it in items.items() if u not in used and it["ds"] in cand_ds]
    fam_rep = {}
    for u in sorted(fresh0, key=h):
        if items[u]["ds"] == "gsmsym":
            fam_rep.setdefault(items[u]["group"], u)
    texts = {}
    for u in used:
        if u in items:
            texts[u] = orig.get(u, items[u]["question"])
    for u in fresh0:
        if items[u]["ds"] != "gsmsym" or fam_rep[items[u]["group"]] == u:
            texts[u] = orig.get(u, items[u]["question"])
    pairs = near_duplicate_pairs(texts, thr=args.jaccard)
    for a, b, _ in pairs:
        uf.union(a, b)
    root_used = {uf.find(u) for u in used if u in items}
    fresh = [u for u in fresh0 if uf.find(u) not in root_used]
    gid = {u: "g" + hashlib.sha256(uf.find(u).encode()).hexdigest()[:12] for u in fresh}
    members = defaultdict(list)
    for u in fresh:
        members[gid[u]].append(u)
    roles, taken, short = {r: [] for r in TARGETS}, set(), {}
    for role in ("test", "ar", "fit", "cal", "dev"):
        for ds, n in TARGETS[role].items():
            groups = sorted({gid[u] for u in fresh if items[u]["ds"] == ds} - taken, key=h)
            got = []
            for g in groups:
                if len(got) >= n:
                    break
                ms = [u for u in members[g] if items[u]["ds"] == ds]
                if ds == "gsmsym":  # one instance per family, variant round-robin by family hash
                    var = ("main", "p1", "p2")[len(got) % 3]
                    ms = sorted([u for u in ms if items[u]["stratum"] == var] or ms, key=h)
                else:
                    ms = sorted(ms, key=h)
                got.append(ms[0])
                taken.add(g)
            roles[role] += got
            short[f"{role}/{ds}"] = max(0, n - len(got))
    for r in roles:
        roles[r] = sorted(roles[r])
    # reference generation set (native greedy refs for teacher-forced replay) excludes the AR role: AR runs its own
    # native arm in the same engine; v5ar is listed separately
    sel = {ds: {"v5fresh": sorted(u for r, us in roles.items() if r != "ar" for u in us if items[u]["ds"] == ds),
                "v5ar": sorted(u for u in roles["ar"] if items[u]["ds"] == ds)} for ds in cand_ds}
    out = {"protocol": "corrop-v5", "sources": {d: list(__import__("loopfold.data", fromlist=["REVS"]).REVS[d]) for d in cand_ds},
           "licenses": {"gsm8ktr": "MIT (openai/gsm8k)", "mmluprox": "MIT (TIGER-Lab/MMLU-Pro)"},
           "shortfall_note": "no fresh MATH-style source offline (MATH-500 fully used); GSM8K train + fresh MMLU-Pro categories", "frozen_at": __import__("datetime").datetime.now().isoformat(timespec="seconds"),
           "seed": SEED, "selection": sel, "roles": roles,
           "group": {u: gid[u] for r in roles.values() for u in r},
           "meta": {u: {"ds": items[u]["ds"], "stratum": items[u]["stratum"]} for r in roles.values() for u in r},
           "counts": {r: dict(Counter(items[u]["ds"] for u in us)) for r, us in roles.items()},
           "shortfall": short,
           "pool": {"used_uids": len(used), "fresh_candidates": len(fresh0), "fresh_after_group_exclusion": len(fresh),
                    "fresh_groups": len(members), "near_dup_pairs": len(pairs),
                    "no_unused_rows": [d for d in OLD_DS if not any(items[u]["ds"] == d and u not in used for u in items)]},
           "rule": "fresh = never in configs/selection.json, any old split role or corrop-v3/v4 fresh roles; groups touching a used row removed; "
                   "Jaccard>=%.2f char-5gram near-dups (gsmsym by original GSM8K question); 1 instance per group" % args.jaccard}
    out["roles_sha256"] = digest(roles)
    json.dump(out, open(f"{OUT}/fresh_selection.json", "w"), indent=1, sort_keys=True)
    print(json.dumps({k: out[k] for k in ("counts", "shortfall", "pool", "roles_sha256", "frozen_at")}, indent=1))
    sys.exit()

# ---------------------------------------------------------------------------------------------- positions per model
if args.positions:
    from loopfold.registry import MODELS
    from loopfold.c1 import answer_span, piece_offsets
    from transformers import AutoTokenizer
    FS = json.load(open(f"{OUT}/fresh_selection.json"))
    model = args.model
    spec = MODELS[model]
    D = spec.d_ref
    refs = {}
    for f in sorted(glob.glob(f"{RAW}/e01/v5ref/{model}/d{D}/*_v5fresh*.jsonl")):
        for l in open(f):
            try:
                r = json.loads(l)
            except json.JSONDecodeError:
                continue
            refs.setdefault(r["uid"], r)
    items = {}
    for ds in {m["ds"] for m in FS["meta"].values()}:
        for it in load(ds):
            items[it["uid"]] = it
    tok = AutoTokenizer.from_pretrained(spec.path(), trust_remote_code=True)
    positions, missing, notes = {}, [], []
    for role, us in FS["roles"].items():
        for u in us:
            if u not in refs:
                missing.append(u)
                continue
            r = refs[u]
            p_ids = build_prompt(tok, items[u], spec.family)
            g_ids = list(r["gen_ids"])
            P, G = len(p_ids), len(g_ids)
            pieces, offs = piece_offsets(tok, g_ids)
            span = answer_span("".join(pieces), "math" if items[u]["kind"] in ("math", "num", "int") else "mcq")
            lo, hi = P - 1, P + G - 2
            ans = [P - 1 + k for k, o in enumerate(offs) if span and span[0] <= o < span[1] and lo + 1 <= P - 1 + k <= hi]
            rng = random.Random(h(f"pos|{model}|{u}"))
            pool = [t for t in range(lo + 1, hi + 1) if t not in set(ans)]
            sel = [(t, None) for t in rng.sample(pool, min(NPOS - (1 if ans else 0), len(pool)))]
            if ans:
                sel.append((ans[-1], "answer"))
            sel.sort()
            L = max(1, hi - lo + 1)
            reg = [rg or ("early" if (t - lo) / L < 1 / 3 else "middle" if (t - lo) / L < 2 / 3 else "late") for t, rg in sel]
            positions[u] = {"pos": [t for t, _ in sel], "region": reg, "w_uniform": [None if g == "answer" else 1.0 for g in reg],
                            "P": P, "G": G, "native_states": False, "ref_tag": "v5ref", "ref_split": "v5fresh",
                            "finish": r["finish"], "correct": bool(r["grade"]["correct"])}
    roles = {r: [u for u in us if u in positions] for r, us in FS["roles"].items()}
    if missing:
        notes.append(f"{len(missing)} fresh uids lack a v5ref reference (excluded; AR role has none by design): "
                     f"{[m for m in missing if m not in set(FS['roles']['ar'])][:10]}")
    roles["ar"] = list(FS["roles"]["ar"])  # AR: no reference needed (free-running native arm in the AR runner)
    out = {"protocol": "corrop-v5", "model": model, "revision": spec.revision, "D": D, "roles": roles,
           "group": {u: FS["group"][u] for r in roles.values() for u in r},
           "meta": {u: FS["meta"][u] for r in roles.values() for u in r}, "positions": positions,
           "fresh_selection_sha256": FS["roles_sha256"], "notes": notes, "frozen_before_test": True,
           "per_dataset_counts": {r: dict(Counter(FS["meta"][u]["ds"] for u in us)) for r, us in roles.items()}}
    json.dump(out, open(f"{OUT}/split_{model}.json", "w"), indent=1, sort_keys=True)
    print(model, {r: len(v) for r, v in roles.items()}, out["per_dataset_counts"], notes)
