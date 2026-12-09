"""Benchmarks, frozen sample selection (discovery / held-out split by problem or template family) and
prompt construction. Raw benchmark text is read from LF_DATA on the experiment host and never committed."""
from __future__ import annotations

import hashlib
import json
import os
import random
from collections import defaultdict

DATA = os.environ.get("LF_DATA", os.path.expanduser("~/lf_data"))
REVS = {"smallmath": ("MathArena/smallmath", "13ef9727659718de8bcba221cfe8f8a65bf88a99"),
        "gsmp": ("madrylab/platinum-bench:gsm8k", "51920a33bfb4620c789729ace14141e87a14969b"),
        "math500": ("HuggingFaceH4/MATH-500", "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be"),
        "mmlupro": ("TIGER-Lab/MMLU-Pro", "b189ec765aa7ed75c8acfea42df31fdae71f97be"),
        "gsmsym": ("apple/GSM-Symbolic", "93b5b3758d9d9841ffe81d6cd2ae2b030685b078"),
        # corrop-v5 fresh families (never selected by Cat0/C1F/corrop-v2/v3/v4)
        "gsm8ktr": ("openai/gsm8k:main/train", "740312add88f781978c0658806c59bc2815b9866"),
        "mmluprox": ("TIGER-Lab/MMLU-Pro", "b189ec765aa7ed75c8acfea42df31fdae71f97be")}
HF_HUB = os.environ.get("LF_HF_HUB", os.path.expanduser("~/.cache/huggingface/hub"))
MMLU_X_SUBJECTS = ["biology", "business", "computer science", "economics", "health", "philosophy", "other"]
MMLU_SUBJECTS = ["physics", "chemistry", "engineering", "law", "history", "psychology"]  # predeclared non-math
SEED = 20261203

MATH_INSTR = "Please reason step by step, and put your final answer within \\boxed{}."
MCQ_INSTR = ("Answer the following multiple choice question. Think step by step, then finish your answer "
             "with \"The answer is (X)\" where X is the correct letter.")


def stable_int(s: str) -> int:
    return int(hashlib.sha256(s.encode()).hexdigest()[:15], 16)


def load(ds: str) -> list[dict]:
    import pandas as pd
    out = []
    if ds == "smallmath":
        d = pd.read_parquet(f"{DATA}/MathArena/smallmath/data/train-00000-of-00001.parquet")
        for r in d.itertuples():
            out.append({"uid": f"smallmath/{r.stable_id}", "ds": ds, "question": r.problem, "answer": str(r.answer),
                        "kind": "int", "stratum": f"L{int(r.level)}", "level": int(r.level),
                        "group": r.stable_id, "meta": {"source": r.source_competition, "type": r.problem_type}})
    elif ds == "gsmp":
        d = pd.read_parquet(f"{DATA}/madrylab/platinum-bench/gsm8k/test-00000-of-00001.parquet")
        for i, r in enumerate(d.itertuples()):
            if r.cleaning_status == "rejected":
                continue
            out.append({"uid": f"gsmp/{i}", "ds": ds, "question": r.question, "answer": str(r.platinum_target[0]),
                        "kind": "num", "stratum": "all", "level": None, "group": f"gsmp/{i}",
                        "meta": {"cleaning_status": r.cleaning_status}})
    elif ds == "math500":
        for l in open(f"{DATA}/HuggingFaceH4/MATH-500/test.jsonl"):
            r = json.loads(l)
            out.append({"uid": f"math500/{r['unique_id']}", "ds": ds, "question": r["problem"], "answer": r["answer"],
                        "kind": "math", "stratum": f"L{r['level']}", "level": int(r["level"]),
                        "group": r["unique_id"], "meta": {"subject": r["subject"]}})
    elif ds == "mmlupro":
        d = pd.read_parquet(f"{DATA}/TIGER-Lab/MMLU-Pro/data/test-00000-of-00001.parquet")
        d = d[d.category.isin(MMLU_SUBJECTS)]
        for r in d.itertuples():
            out.append({"uid": f"mmlupro/{r.question_id}", "ds": ds, "question": r.question, "options": list(r.options),
                        "answer": r.answer, "kind": "mcq", "stratum": r.category, "level": None,
                        "group": f"mmlupro/{r.question_id}", "meta": {"src": r.src}})
    elif ds == "mmluprom":  # corrop-v3 fresh family: MMLU-Pro math category (never in Cat0/C1F/corrop-v2 selections)
        d = pd.read_parquet(f"{DATA}/TIGER-Lab/MMLU-Pro/data/test-00000-of-00001.parquet")
        d = d[d.category == "math"]
        for r in d.itertuples():
            out.append({"uid": f"mmluprom/{r.question_id}", "ds": ds, "question": r.question, "options": list(r.options),
                        "answer": r.answer, "kind": "mcq", "stratum": r.category, "level": None,
                        "group": f"mmlupro/{r.question_id}", "meta": {"src": r.src}})
    elif ds == "gsm8ktr":  # corrop-v5: GSM8K TRAIN split (GSM-Platinum / GSM-P / GSM-Symbolic derive from GSM8K test)
        d = pd.read_parquet(f"{HF_HUB}/datasets--openai--gsm8k/snapshots/{REVS[ds][1]}/main/train-00000-of-00001.parquet")
        for i, r in enumerate(d.itertuples()):
            ans = r.answer.split("####")[-1].strip().replace(",", "")
            out.append({"uid": f"gsm8ktr/{i}", "ds": ds, "question": r.question, "answer": ans, "kind": "num",
                        "stratum": "train", "level": None, "group": f"gsm8ktr/{i}", "meta": {}})
    elif ds == "mmluprox":  # corrop-v5: MMLU-Pro categories never used before (not the 6 predeclared, not math)
        d = pd.read_parquet(f"{DATA}/TIGER-Lab/MMLU-Pro/data/test-00000-of-00001.parquet")
        d = d[d.category.isin(MMLU_X_SUBJECTS)]
        for r in d.itertuples():
            out.append({"uid": f"mmluprox/{r.question_id}", "ds": ds, "question": r.question, "options": list(r.options),
                        "answer": r.answer, "kind": "mcq", "stratum": r.category, "level": None,
                        "group": f"mmlupro/{r.question_id}", "meta": {"src": r.src}})
    elif ds == "gsmsym":
        for var in ["main", "p1", "p2"]:
            for l in open(f"{DATA}/apple/GSM-Symbolic/{var}/test.jsonl"):
                r = json.loads(l)
                ans = r["answer"].split("####")[-1].strip().replace(",", "")
                out.append({"uid": f"gsmsym/{var}/{r['id']}/{r['instance']}", "ds": ds, "question": r["question"],
                            "answer": ans, "kind": "num", "stratum": var, "level": {"main": 0, "p1": 1, "p2": 2}[var],
                            "group": f"orig{r['original_id']}", "meta": {"template": f"{var}/{r['id']}",
                                                                       "instance": int(r["instance"])}})
    else:
        raise ValueError(ds)
    return out


def _split_groups(items, n_disc, n_hold, rng):
    """pick whole groups (problem / template family) until the targets are met"""
    by = defaultdict(list)
    for it in items:
        by[it["group"]].append(it)
    keys = sorted(by)
    rng.shuffle(keys)
    disc, hold = [], []
    for k in keys:
        if len(disc) < n_disc:
            disc += by[k]
        elif len(hold) < n_hold:
            hold += by[k]
    return disc, hold


def freeze_selection() -> dict:
    """Deterministic frozen selection. Returns {ds: {"discovery": [uid], "heldout": [uid]}}."""
    sel = {}
    for ds in ["smallmath", "gsmp", "math500", "mmlupro"]:
        items = load(ds)
        rng = random.Random(SEED + stable_int(ds) % 1000)
        strata = defaultdict(list)
        for it in items:
            strata[it["stratum"]].append(it)
        disc, hold = [], []
        for s in sorted(strata):
            n = len(strata[s])
            if ds == "smallmath":
                nd, nh = 25, 75
            elif ds == "gsmp":
                nd, nh = 100, n - 100
            elif ds == "math500":  # proportional pilot of 100 across source levels, rest held-out
                nd = round(100 * n / len(items)); nh = n - nd
            else:  # mmlupro: 400 total across 6 subjects, ~1/4 discovery
                per = 400 // len(MMLU_SUBJECTS) + (1 if MMLU_SUBJECTS.index(s) < 400 % len(MMLU_SUBJECTS) else 0)
                nd = per // 4; nh = per - nd
            d, h = _split_groups(strata[s], nd, nh, rng)
            disc += d; hold += h
        sel[ds] = {"discovery": [x["uid"] for x in disc], "heldout": [x["uid"] for x in hold]}
    # GSM-Symbolic: Category-1 controlled complexity panel. Template families = GSM8K original_id that appear
    # in main/p1/p2; hold out whole families. 400 items: matched instances across variants.
    items = load("gsmsym")
    fam = defaultdict(lambda: defaultdict(list))
    for it in items:
        fam[it["group"]][it["stratum"]].append(it)
    full = sorted(g for g, v in fam.items() if all(k in v for k in ("main", "p1", "p2")))
    rng = random.Random(SEED + 7)
    rng.shuffle(full)
    chosen = []
    for g in full:  # up to 4 instances per variant per family, same instance ids where possible
        for var in ("main", "p1", "p2"):
            insts = sorted(fam[g][var], key=lambda x: (x["meta"]["template"], x["meta"]["instance"]))
            chosen += insts[:4]
        if len(chosen) >= 400:
            break
    gs = sorted({x["group"] for x in chosen})
    rng.shuffle(gs)
    disc_g = set(gs[: len(gs) // 4])
    sel["gsmsym"] = {"discovery": [x["uid"] for x in chosen if x["group"] in disc_g],
                     "heldout": [x["uid"] for x in chosen if x["group"] not in disc_g],
                     "families_total_with_all_variants": len(full)}
    return sel


def user_content(item: dict) -> str:
    if item["kind"] == "mcq":
        opts = "\n".join(f"({chr(65 + i)}) {o}" for i, o in enumerate(item["options"]))
        return f"{MCQ_INSTR}\n\nQuestion: {item['question']}\n\nOptions:\n{opts}"
    return f"{item['question']}\n\n{MATH_INSTR}"


def build_prompt(tok, item: dict, family: str) -> list[int]:
    msgs = [{"role": "user", "content": user_content(item)}]
    s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return tok(s, add_special_tokens=False).input_ids
