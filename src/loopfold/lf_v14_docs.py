"""lf_v14 sources. nat: HotpotQA distractor TRAIN part 1 (same dataset, revision, licence and rendering as lf_v12_docs; part 0 stays available for the re-used calibration roles). sol: MATH TRAIN (lf_v13_docs, same files).
Long documents of the sol panel: 'longsol:<filler>+<filler>..+<target>'  = worked MATH problems of already exposed lf_v13 roles as context, then the fresh target problem; only the target's reference solution is scored."""
import functools, hashlib, os
from . import lf_v12_docs, lf_v13_docs, policy_v1_docs as PD
FILE = os.path.join(os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw")), "lf_v14/data/hotpot1/train-00001-of-00002.parquet")
SHA = "713661628434fbb1"
SRC = {"nat": {"dataset": "hotpotqa/hotpot_qa", "revision": "1908d6afbbead072334abe2965f91bd2709910ab", "file": "distractor/train-00001-of-00002.parquet", "sha256_16": SHA}, "sol": lf_v13_docs.SRC}


@functools.lru_cache(1)
def train1_docs():
    import pandas as pd
    h = hashlib.sha256(open(FILE, "rb").read()).hexdigest(); assert h[:16] == SHA, h
    out = {}
    for r in pd.read_parquet(FILE, columns=["id", "context"]).itertuples():
        titles = list(r.context["title"]); paras = ["".join(s).strip() for s in r.context["sentences"]]
        out[f"hotpot_train/{r.id}"] = {"text": "\n\n".join(f"{t}\n{p}" for t, p in zip(titles, paras) if p), "titles": titles}
    return out


_on = False


def install():
    global _on
    lf_v13_docs.install(); PD._CACHE["hotpot"].update(train1_docs())
    if _on: return
    _on, base = True, PD.doc_ids

    def doc_ids(tok, doc_id, panel, fam, P=256, N=256, ref=None):
        if not doc_id.startswith("longsol:"): return base(tok, doc_id, panel, fam, P=P, N=N, ref=ref)
        *fill, u = doc_id[8:].split("+"); M = lf_v13_docs.math_train(); p, t, i = base(tok, u, "sol", fam, P=P, N=N)
        c = tok("\n\n".join(M[q]["question"] + "\n" + M[q]["solution"] for q in fill) + "\n\n", add_special_tokens=False).input_ids; need = P - len(p); assert 0 < need <= len(c), (doc_id, len(p), len(c))
        return p[:1] + c[len(c) - need:] + p[1:], t, i
    PD.doc_ids = doc_ids
