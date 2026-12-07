"""C1F split / position freeze (F0). Runs on the experiment host (reads benchmark text for near-duplicate grouping
and the tokenizer for position sampling; writes only uids, group ids, positions and hashes).

Groups: union of (a) the frozen selection group (problem / GSM-Symbolic template family), (b) GSM-Symbolic original
GSM8K question <-> GSM-Platinum question, (c) cross-dataset near-duplicates (char 5-gram Jaccard >= 0.6, digits
normalized). Whole groups go to exactly one role.

Roles per model (targets per dataset from configs/c1f_plan.json):
  fit  (40/ds)  discovery   profile fitting            -- full-depth reference: E0-1 pilot
  cal  (20/ds)  discovery   calibration / tuning       -- disjoint groups from fit
  test (40/ds)  heldout     C1F profile test           -- E0-1 heldout refs, or generated (tag c1fref) if absent
  policy (20/ds) heldout    reserved for Phase C policy test; disjoint from test and from all fitting
Nested profile-size subsets (fit prefixes, 3 seeds) and leave-one-dataset-out folds are derived here, before any
fitting. Massive coordinates (Dory) are chosen from fit native states only.

Usage (on host, kvp env):
  python scripts/c1f_freeze.py --model ouro14t --plan_refs   # lists heldout uids lacking a full-depth reference
  python scripts/c1f_freeze.py --model ouro14t               # writes configs/c1f/split_ouro14t.json
  python scripts/c1f_freeze.py --combine                     # writes configs/c1f/split_manifest.json (hashes)
"""
import argparse
import glob
import hashlib
import json
import math
import os
import random
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from loopfold.registry import MODELS  # noqa: E402
from loopfold.data import load, build_prompt, stable_int  # noqa: E402
from loopfold.c1 import answer_span, piece_offsets  # noqa: E402
from loopfold.c1f import UnionFind, near_duplicate_pairs  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
PLAN = json.load(open(f"{ROOT}/configs/c1f_plan.json"))
SEL = json.load(open(f"{ROOT}/configs/selection.json"))["selection"]
RAW = os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw"))
DATA = os.environ.get("LF_DATA", os.path.expanduser("~/lf_data"))
DS = PLAN["datasets"]
SEED = PLAN["seeds"]["selection"]
N_FIT, N_CAL, N_TEST = PLAN["splits"]["per_dataset_targets"]
N_POLICY = 20
NPOS = 8
CAPS = (1, 2, 3, 4, 6, 8, 12, 1000)
OUT = f"{ROOT}/configs/c1f"

ap = argparse.ArgumentParser()
ap.add_argument("--model")
ap.add_argument("--plan_refs", action="store_true")
ap.add_argument("--combine", action="store_true")
ap.add_argument("--jaccard", type=float, default=0.6)
ap.add_argument("--outdir", default=None, help="write split files here instead of configs/c1f (determinism test)")
args = ap.parse_args()
OUT = args.outdir or OUT
os.makedirs(OUT, exist_ok=True)


def h(s):
    return stable_int(f"{SEED}|{s}")


# ------------------------------------------------------------------------------------------------ groups
def build_groups():
    items, texts = {}, {}
    sel_uids = {u for ds in DS for sp in ("discovery", "heldout") for u in SEL[ds][sp]}
    for ds in DS:
        for it in load(ds):
            if it["uid"] in sel_uids:
                items[it["uid"]] = it
                texts[it["uid"]] = it["question"]
    uf = UnionFind()
    for u, it in items.items():
        uf.union(u, f"{it['ds']}::{it['group']}")
    # GSM-Symbolic original question text -> link to GSM-Platinum items with the same original problem
    orig = {}
    for var in ("main", "p1", "p2"):
        for l in open(f"{DATA}/apple/GSM-Symbolic/{var}/test.jsonl"):
            r = json.loads(l)
            orig[f"gsmsym/{var}/{r['id']}/{r['instance']}"] = r["original_question"]
    ndp_texts = {u: (orig[u] if u in orig else t) for u, t in texts.items()}
    pairs = near_duplicate_pairs(ndp_texts, thr=args.jaccard)
    for a, b, _ in pairs:
        uf.union(a, b)
    gid = {u: "g" + hashlib.sha256(uf.find(u).encode()).hexdigest()[:12] for u in items}
    cross = [(a, b, round(j, 3)) for a, b, j in pairs if items[a]["ds"] != items[b]["ds"]]
    within = [(a, b, round(j, 3)) for a, b, j in pairs if items[a]["ds"] == items[b]["ds"]
              and f"{items[a]['ds']}::{items[a]['group']}" != f"{items[b]['ds']}::{items[b]['group']}"]
    return items, gid, {"n_pairs": len(pairs), "cross_dataset_pairs": cross, "within_dataset_extra_pairs": len(within)}


# ------------------------------------------------------------------------------------------------ refs
def load_refs(model, tags, split):
    D = MODELS[model].d_ref
    out = {}
    for tag in tags:
        for f in sorted(glob.glob(f"{RAW}/e01/{tag}/{model}/d{D}/*_{split}*.jsonl")):
            for l in open(f):
                try:
                    r = json.loads(l)
                except json.JSONDecodeError:
                    continue
                if r.get("split") == split:
                    out.setdefault(r["uid"], (tag, r))
    return out


def take(groups_ordered, members, target, cap):
    """take whole groups in order; within a group at most `cap` members (variant/stratum round-robin)"""
    chosen, used = [], []
    for g in groups_ordered:
        if len(chosen) >= target:
            break
        ms = members[g]
        by = defaultdict(list)
        for u in ms:
            by[u.split("/")[1] if u.startswith("gsmsym/") else "x"].append(u)
        rr = []
        for k in sorted(by):
            by[k].sort(key=h)
        while any(by.values()):
            for k in sorted(by):
                if by[k]:
                    rr.append(by[k].pop(0))
        pick = rr[:min(cap, target - len(chosen))]
        chosen += pick
        used.append(g)
    return chosen, used


def assign(uids, gid, targets, prefer=None, taken=None):
    """uids of ONE dataset -> {role: [uid]} for roles in targets (ordered), group-disjoint; smallest cap that meets all
    targets (else best effort + shortfall). taken {group: role} from other datasets (cross-dataset groups): such a group
    may only receive the same role; it is updated in place."""
    taken = {} if taken is None else taken
    members = defaultdict(list)
    for u in uids:
        members[gid[u]].append(u)
    order = sorted(members, key=lambda g: (0 if prefer and any(u in prefer for u in members[g]) else 1, h(g)))
    best = None
    for cap in CAPS:
        rest, res = list(order), {}
        for role, n in targets:
            ch, used = take([g for g in rest if taken.get(g, role) == role], members, n, cap)
            res[role] = ch
            rest = [g for g in rest if g not in used]
        short = sum(max(0, n - len(res[r])) for r, n in targets)
        if best is None or short < best[1]:
            best = (res, short, cap)
        if short == 0:
            break
    res, short, cap = best
    for role, us in res.items():
        for u in us:
            taken[gid[u]] = role
    return res, {"cap_per_group": cap, "shortfall": short, "groups_available": len(members)}


# ------------------------------------------------------------------------------------------------ positions
def positions_from_native(meta, seed):
    """fit/cal: choose from the C1 native-tier sample (states exist): 1 answer position (last answer token whose
    readout predicts an answer token) + 7 random non-answer, non-prompt-end native positions."""
    rng = random.Random(seed)
    pos, reg = meta["pos"], meta["region"]
    P, G = meta["P"], meta["G"]
    ans = [t for t, r in zip(pos, reg) if r == "answer"]
    rest = [(t, r) for t, r in zip(pos, reg) if r not in ("answer", "prompt_end")]
    sel = rng.sample(rest, min(NPOS - (1 if ans else 0), len(rest)))
    if ans:
        sel.append((ans[-1], "answer"))
    sel.sort()
    # uniform-over-generation weights for the random part: native sample is thirds-stratified
    lo, hi = P - 1, P + G - 2
    L = max(1, hi - lo + 1)
    n_third = Counter(r for r in reg if r in ("early", "middle", "late"))
    w = []
    for t, r in sel:
        w.append(None if r == "answer" else round((L / 3) / max(1, n_third[r]), 4))
    return [t for t, _ in sel], [r for _, r in sel], w


def positions_from_ref(tok, item, r, family, seed):
    p_ids = build_prompt(tok, item, family)
    g_ids = list(r["gen_ids"]) if r.get("gen_ids") is not None else tok(r["text"], add_special_tokens=False)["input_ids"]
    P, G = len(p_ids), len(g_ids)
    pieces, offs = piece_offsets(tok, g_ids)
    span = answer_span("".join(pieces), "mcq" if item["ds"] == "mmlupro" else "math")
    lo, hi = P - 1, P + G - 2
    ans = [P - 1 + k for k, o in enumerate(offs) if span and span[0] <= o < span[1] and lo + 1 <= P - 1 + k <= hi]
    rng = random.Random(seed)
    pool = [t for t in range(lo + 1, hi + 1) if t not in set(ans)]
    sel = [(t, None) for t in rng.sample(pool, min(NPOS - (1 if ans else 0), len(pool)))]
    if ans:
        sel.append((ans[-1], "answer"))
    sel.sort()
    L = max(1, hi - lo + 1)
    reg = [rg or ("early" if (t - lo) / L < 1 / 3 else "middle" if (t - lo) / L < 2 / 3 else "late") for t, rg in sel]
    return [t for t, _ in sel], reg, [None if rg == "answer" else 1.0 for rg in reg], P, G


def massive_coords(model, fit_uids, nmax=40):
    import torch
    from safetensors import safe_open
    from loopfold.c1f import ukey  # noqa
    d = f"{RAW}/c1/native_disc/{model}"
    acc, n = None, 0
    for u in sorted(fit_uids, key=h)[:nmax]:
        fn = f"{d}/" + __import__("re").sub(r"[^A-Za-z0-9_.-]", "_", u) + ".safetensors"
        if not os.path.exists(fn):
            continue
        S = safe_open(fn, "pt").get_tensor("states").float()  # [D+1, n, H]
        sh = (S ** 2 / (S ** 2).sum(-1, keepdim=True)).mean((0, 1))
        acc = sh if acc is None else acc + sh
        n += 1
    sh = acc / n
    idx = torch.nonzero(sh > 0.01).flatten().tolist()
    return idx, [round(float(sh[i]), 4) for i in idx], n


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


# ------------------------------------------------------------------------------------------------ main
if args.combine:
    man = {"protocol": PLAN["protocol"], "models": {}}
    for f in sorted(glob.glob(f"{OUT}/split_*.json")):
        s = json.load(open(f))
        man["models"][s["model"]] = {"file": os.path.basename(f), "sha256": digest(s["roles"]),
                                     "positions_sha256": digest(s["positions"]),
                                     "counts": {r: len(v) for r, v in s["roles"].items()},
                                     "per_dataset": s["per_dataset_counts"], "notes": s["notes"]}
    json.dump(man, open(f"{OUT}/split_manifest.json", "w"), indent=1, sort_keys=True)
    print(json.dumps(man, indent=1)[:3000])
    sys.exit()

model = args.model
spec = MODELS[model]
items, gid, gstats = build_groups()
disc_refs = load_refs(model, ["pilot"], "discovery")
ho_refs = load_refs(model, ["heldout", "c1fref"], "heldout")
nat = {}
for f in glob.glob(f"{RAW}/c1/native_disc/{model}/meta_*.jsonl"):
    for l in open(f):
        r = json.loads(l)
        nat[r["uid"]] = r
probe_uids = set()
for f in glob.glob(f"{RAW}/c1/probe_disc/{model}/rows_*.jsonl"):
    for l in open(f):
        probe_uids.add(l[9:l.index('"', 9)] if l.startswith('{"uid": "') else json.loads(l)["uid"])
roles, ds_counts, notes, need_ref = defaultdict(list), {}, [], []
taken = {}
for ds in DS:
    disc = [u for u in SEL[ds]["discovery"] if u in disc_refs and u in nat]
    if len(disc) < len(SEL[ds]["discovery"]):
        notes.append(f"{ds}: {len(SEL[ds]['discovery']) - len(disc)} discovery uids lack ref/native data")
    r1, st1 = assign(disc, gid, [("fit", N_FIT), ("cal", N_CAL)], prefer=probe_uids, taken=taken)
    hold_all = list(SEL[ds]["heldout"])
    # heldout groups that also contain a discovery uid of ANY dataset are excluded (near-duplicate leakage)
    disc_groups = {gid[u] for d in DS for u in SEL[d]["discovery"]}
    hold_all = [u for u in hold_all if gid[u] not in disc_groups]
    have = [u for u in hold_all if u in ho_refs]
    if len(have) >= N_TEST + N_POLICY:
        r2, st2 = assign(have, gid, [("test", N_TEST), ("policy", N_POLICY)], taken=taken)
        src = "existing_heldout_refs"
    else:
        r2, st2 = assign(hold_all, gid, [("test", N_TEST), ("policy", N_POLICY)], prefer=set(have),
                         taken=taken)
        need = [u for u in r2["test"] + r2["policy"] if u not in ho_refs]
        need_ref += need
        src = f"existing {len(have)} + generate {len(need)} (tag c1fref)"
    for role, us in {**r1, **r2}.items():
        roles[role] += us
    ds_counts[ds] = {"fit": len(r1["fit"]), "cal": len(r1["cal"]), "test": len(r2["test"]), "policy": len(r2["policy"]),
                     "fit_cal_assign": st1, "test_policy_assign": st2, "test_source": src}
if args.plan_refs:
    os.makedirs(f"{ROOT}/configs/uids", exist_ok=True)
    fn = f"{ROOT}/configs/uids/c1fref_{model}.txt"
    open(fn, "w").write("".join(u + "\n" for u in sorted(need_ref)))
    print(model, "needs refs for", len(need_ref), Counter(u.split("/")[0] for u in need_ref), "->", fn)
    sys.exit()
assert not [u for u in roles["test"] + roles["policy"] if u not in ho_refs], "missing heldout refs; run --plan_refs"

# group-disjointness check across roles
role_of_group = {}
for role, us in roles.items():
    for u in us:
        g = gid[u]
        assert role_of_group.get(g, role) == role, f"group {g} in {role_of_group[g]} and {role}"
        role_of_group[g] = role

# positions
from transformers import AutoTokenizer  # noqa: E402
tok = AutoTokenizer.from_pretrained(spec.path(), trust_remote_code=True)
positions = {}
for role, us in roles.items():
    for u in us:
        seed = h(f"pos|{model}|{u}")
        if role in ("fit", "cal"):
            pos, reg, w = positions_from_native(nat[u], seed)
            positions[u] = {"pos": pos, "region": reg, "w_uniform": w, "P": nat[u]["P"], "G": nat[u]["G"],
                            "native_states": True, "ref_tag": "pilot", "finish": nat[u]["finish"],
                            "correct": nat[u]["correct"]}
        else:
            tag, r = ho_refs[u]
            pos, reg, w, P, G = positions_from_ref(tok, items[u], r, spec.family, seed)
            positions[u] = {"pos": pos, "region": reg, "w_uniform": w, "P": P, "G": G, "native_states": False,
                            "ref_tag": tag, "finish": r["finish"], "correct": bool(r["grade"]["correct"])}

# nested profile-size subsets (prefixes of a seeded, dataset-round-robin order of fit groups) and LODO folds
nested = {}
for s in PLAN["seeds"]["fit"]:
    by_ds = defaultdict(list)
    for u in roles["fit"]:
        by_ds[items[u]["ds"]].append(u)
    for d in by_ds:
        by_ds[d].sort(key=lambda u: (stable_int(f"{s}|{gid[u]}"), u))
    order = []
    while any(by_ds.values()):
        for d in DS:
            if by_ds[d]:
                order.append(by_ds[d].pop(0))
    nested[str(s)] = {str(n): order[:n] for n in PLAN["profile_sizes"] if n <= len(order)}
lodo = {}
for tgt in PLAN["ood_tasks"]:
    tgroups = {gid[u] for u in items if items[u]["ds"] == tgt}
    lodo[tgt] = {"fit": [u for u in roles["fit"] if gid[u] not in tgroups],
                 "cal": [u for u in roles["cal"] if gid[u] not in tgroups],
                 "test_target": [u for u in roles["test"] if items[u]["ds"] == tgt],
                 "removed_cross_dataset": sum(1 for u in roles["fit"] + roles["cal"]
                                              if gid[u] in tgroups and items[u]["ds"] != tgt)}
mass, mass_share, n_mass = massive_coords(model, roles["fit"]) if spec.family == "dory" else ([], [], 0)
out = {"protocol": PLAN["protocol"], "model": model, "revision": spec.revision, "D": spec.d_ref,
       "roles": {k: sorted(v) for k, v in roles.items()},
       "group": {u: gid[u] for v in roles.values() for u in v},
       "meta": {u: {"ds": items[u]["ds"], "stratum": items[u]["stratum"]} for v in roles.values() for u in v},
       "positions": positions, "nested_fit": nested, "lodo": lodo,
       "massive_coords": {"coords": mass, "energy_share": mass_share, "n_fit_problems": n_mass,
                          "rule": "mean state-energy share > 1% over fit native states"},
       "per_dataset_counts": ds_counts, "grouping": {"n_near_dup_pairs": gstats["n_pairs"],
                                                     "cross_dataset_pairs": gstats["cross_dataset_pairs"],
                                                     "within_dataset_extra_pairs": gstats["within_dataset_extra_pairs"],
                                                     "jaccard": args.jaccard},
       "direction_seeds": PLAN["seeds"]["random_directions"], "notes": notes,
       "frozen_before_fitting": True}
json.dump(out, open(f"{OUT}/split_{model}.json", "w"), indent=1, sort_keys=True)
print(model, {r: len(v) for r, v in roles.items()}, "near-dup pairs", gstats["n_pairs"], "cross",
      len(gstats["cross_dataset_pairs"]), "massive", mass)
for ds, c in ds_counts.items():
    print(" ", ds, c)
