"""lf_v13 sources. nat: HotpotQA distractor TRAIN part 0 (lf_v12_docs, same file and rendering). sol: MATH TRAIN reference solutions (EleutherAI/hendrycks_math, repository card: MIT), a REPLACEMENT panel:
GSM8K train is exhausted (lf_v12 + its fitx took every remaining group), so the numbers of this panel are not comparable with the sol numbers of lf_v7..lf_v12. Files live on the server, verified by hash."""
import functools, hashlib, os
from . import lf_v12_docs, policy_v1_docs as PD
DIR = os.path.join(os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw")), "lf_v13/data/math_train")
REV = "21a5633873b6a120296cce3e2df9d5550074f4a3"
SHA = {"algebra": "73347f5b55869f21", "counting_and_probability": "d37ae017930df416", "geometry": "9dbf5e5b55499e69", "intermediate_algebra": "0c87f3798ebdfb91", "number_theory": "81c08649149b3981", "prealgebra": "765b526fb5c0b838", "precalculus": "28bb1ff95525c8d3"}
SRC = {"dataset": "EleutherAI/hendrycks_math", "revision": REV, "files": {k: f"{k}/train-00000-of-00001.parquet" for k in SHA}, "sha256_16": SHA}


@functools.lru_cache(1)
def math_train():
    import pandas as pd
    out = {}
    for s, h in SHA.items():
        f = f"{DIR}/{s}.parquet"
        assert hashlib.sha256(open(f, "rb").read()).hexdigest()[:16] == h, f
        for i, r in enumerate(pd.read_parquet(f).itertuples()):
            u = f"mathtr/{s}/{i}"
            out[u] = {"uid": u, "ds": "mathtr", "question": r.problem, "kind": "math", "level": r.level, "meta": {"subject": s}, "solution": r.solution.strip()}
    return out


_ids = PD.doc_ids


def doc_ids(tok, doc_id, panel, fam, P=256, N=256, ref=None):
    if not doc_id.startswith("mathtr/"):
        return _ids(tok, doc_id, panel, fam, P=P, N=N, ref=ref)
    assert panel == "sol"
    it = math_train()[doc_id]
    t = tok(it["solution"], add_special_tokens=False).input_ids[:N]
    return PD.build_prompt(tok, it, fam), t, {"text_sha": PD.sha(it["solution"]), "doc_tokens": len(t)}


def install():
    lf_v12_docs.install()
    PD.doc_ids = doc_ids
