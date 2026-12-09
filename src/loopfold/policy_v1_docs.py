"""policy-v1 evaluation documents: three distinct teacher-forcing panels (raw text is read on the experiment host and
never committed; configs/policy_v1_splits/docs.json stores ids, groups and content hashes only).

  nat : natural reference prose. WikiText-103 is NOT available offline on the experiment host and new data acquisition
        was not authorised, so the pinned fallback is public Wikipedia lead paragraphs shipped in the locally cached
        HotpotQA distractor-validation parquet (hotpotqa/hotpot_qa @ 1908d6af, CC BY-SA 4.0). One document = the 10
        context articles of one HotpotQA example, each rendered 'Title\\nparagraph' and separated by a blank line
        (explicit article boundaries). Raw-text protocol: tokenizer BOS + contiguous prefix of P tokens, scored span =
        the next N tokens. Groups = union of examples sharing any article title (whole groups go to one role).
  sol : verified reasoning reference solutions under the model's chat prompt (prompt tokens never scored):
        GSM8K TRAIN worked solutions (fresh rows never selected by Cat0..corrop-v5) with calculator annotations
        '<<...>>' removed and the final '#### X' line rendered 'The final answer is $\\boxed{X}$.'; MATH-500
        reference solutions (problems EXPOSED by Cat0/C1F -> domain-transfer panel only, never 'unseen').
  gen : native greedy continuation (imitation, NOT a language-ability PPL): the same GSM8K problems with the model's
        own native full-depth greedy generation as targets (historical replay semantics).
"""
from __future__ import annotations

import hashlib
import json
import os
import re

from loopfold.data import DATA, HF_HUB, build_prompt, load

HOTPOT_REV = "1908d6afbbead072334abe2965f91bd2709910ab"
HOTPOT = f"{HF_HUB}/datasets--hotpotqa--hotpot_qa/snapshots/{HOTPOT_REV}/distractor/validation-00000-of-00001.parquet"
MATH500 = f"{DATA}/HuggingFaceH4/MATH-500/test.jsonl"


def sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()[:16]


def hotpot_docs():
    import pandas as pd
    d = pd.read_parquet(HOTPOT)
    out = {}
    for r in d.itertuples():
        titles = list(r.context["title"])
        paras = ["".join(s).strip() for s in r.context["sentences"]]
        text = "\n\n".join(f"{t}\n{p}" for t, p in zip(titles, paras) if p)
        out[f"hotpot/{r.id}"] = {"text": text, "titles": titles}
    return out


def gsm_solution(ans: str) -> str:
    body, final = ans.split("####")
    body = re.sub(r"<<[^>]*>>", "", body).strip()
    return f"{body}\nThe final answer is $\\boxed{{{final.strip().replace(',', '')}}}$."


def math500_rows():
    return {f"math500/{r['unique_id']}": r for r in (json.loads(l) for l in open(MATH500))}


_CACHE = {}


def _items(ds):
    if ds not in _CACHE:
        _CACHE[ds] = {it["uid"]: it for it in load(ds)}
    return _CACHE[ds]


def _gsm_raw():
    if "gsmraw" not in _CACHE:
        import pandas as pd
        from loopfold.data import REVS
        p = f"{HF_HUB}/datasets--openai--gsm8k/snapshots/{REVS['gsm8ktr'][1]}/main/train-00000-of-00001.parquet"
        d = pd.read_parquet(p)
        _CACHE["gsmraw"] = {f"gsm8ktr/{i}": r.answer for i, r in enumerate(d.itertuples())}
    return _CACHE["gsmraw"]


def doc_ids(tok, doc_id: str, panel: str, fam: str, P: int = 256, N: int = 256, ref=None):
    """-> (prompt_ids, target_ids, info). Prompt ids are fed natively (exact prefill); targets are scored.
    nat: BOS + text tokens, prompt = first P tokens, target = next N (shorter documents give shorter targets).
    sol/gen: chat prompt of the problem; target = reference solution tokens / native generation ids (<= N)."""
    if panel == "nat":
        if "hotpot" not in _CACHE:
            _CACHE["hotpot"] = hotpot_docs()
        text = _CACHE["hotpot"][doc_id]["text"]
        ids = tok(text, add_special_tokens=True).input_ids
        if tok.bos_token_id is not None and (not ids or ids[0] != tok.bos_token_id):
            ids = [tok.bos_token_id] + ids
        return ids[:P], ids[P:P + N], {"text_sha": sha(text), "doc_tokens": len(ids)}
    if doc_id.startswith("math500/"):
        if "m500" not in _CACHE:
            _CACHE["m500"] = math500_rows()
        item = _items("math500")[doc_id]
        sol = _CACHE["m500"][doc_id]["solution"].strip()
    else:
        item = _items("gsm8ktr")[doc_id]
        sol = gsm_solution(_gsm_raw()[doc_id])
    p_ids = build_prompt(tok, item, fam)
    if panel == "sol":
        t_ids = tok(sol, add_special_tokens=False).input_ids[:N]
        return p_ids, t_ids, {"text_sha": sha(sol), "doc_tokens": len(t_ids)}
    assert panel == "gen" and ref is not None, "gen panel needs the native reference generation"
    return p_ids, list(ref["gen_ids"])[:N], {"text_sha": sha(json.dumps(ref["gen_ids"])), "finish": ref.get("finish")}


def load_ref(raw, tag, model, D, doc_id, ds="gsm8ktr", split="pv1"):
    import glob
    for f in sorted(glob.glob(f"{raw}/e01/{tag}/{model}/d{D}/{ds}_{split}*.jsonl")):
        for l in open(f):
            if doc_id in l:
                r = json.loads(l)
                if r["uid"] == doc_id:
                    return r
    return None


def file_sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16] if os.path.exists(p) else None
