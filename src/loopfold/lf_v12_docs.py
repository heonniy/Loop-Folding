"""lf_v12 nat source: HotpotQA distractor TRAIN part 0, same revision, licence (CC BY-SA 4.0) and rendering as policy_v1_docs.hotpot_docs. The file lives on the server and is verified by hash."""
import functools, hashlib, os
FILE = os.path.join(os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw")), "lf_v12/data/hotpot_distractor_train-00000-of-00002.parquet")
SHA = "76d3bb3048a7cc73"
SRC = {"dataset": "hotpotqa/hotpot_qa", "revision": "1908d6afbbead072334abe2965f91bd2709910ab", "file": "distractor/train-00000-of-00002.parquet", "sha256_16": SHA}


@functools.lru_cache(1)
def train_docs():
    import pandas as pd
    h = hashlib.sha256(open(FILE, "rb").read()).hexdigest(); assert h[:16] == SHA, h
    out = {}
    for r in pd.read_parquet(FILE, columns=["id", "context"]).itertuples():
        titles = list(r.context["title"]); paras = ["".join(s).strip() for s in r.context["sentences"]]
        out[f"hotpot_train/{r.id}"] = {"text": "\n\n".join(f"{t}\n{p}" for t, p in zip(titles, paras) if p), "titles": titles}
    return out


def install():
    """policy_v1_docs.doc_ids then finds hotpot_train/<id> beside the earlier documents"""
    from . import policy_v1_docs as PD
    if "hotpot" not in PD._CACHE: PD._CACHE["hotpot"] = PD.hotpot_docs()
    PD._CACHE["hotpot"].update(train_docs())
