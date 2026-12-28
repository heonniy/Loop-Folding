"""lf_v15 tasks: the three evaluation sets, their separate development stand-ins, prompts and answer checks. Raw text stays on the experiment host; configs/lf_v15/tasks.json holds ids and hashes only."""
import functools, hashlib, json, os, random, re
from . import data
from .data import build_prompt, stable_int  # noqa: F401
from .grading import grade_math, grade_mcq, last_boxed, split_reasoning
RAW = os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw")); D15 = f"{RAW}/lf_v15/data"
CODE_INSTR = "Please provide a self-contained Python script that solves the following problem in a markdown code block:"


def _pq(f):
    import pandas as pd
    return pd.read_parquet(f"{D15}/{f}")


@functools.lru_cache(None)
def load(ds):
    """-> {uid: item}; kind math | mcq | code"""
    out = {}
    if ds == "math500": return {i["uid"]: i for i in data.load("math500")}
    if ds == "mathdev":
        from . import lf_v13_docs
        for u, r in lf_v13_docs.math_train().items():
            a = last_boxed(r["solution"])
            if a: out[u] = dict(uid=u, ds=ds, kind="math", question=r["question"], answer=a)
    elif ds == "scidev":
        for k in ("mmlupro", "mmluprox"):
            for i in data.load(k):
                if i["stratum"] in ("physics", "chemistry", "biology"): out[i["uid"]] = dict(i, ds=ds)
    elif ds == "gpqa":
        import csv
        for r in csv.DictReader(open(f"{D15}/gpqa_diamond.csv", encoding="utf-8")):
            u = f"gpqa/{r['Record ID']}"; o = [r["Correct Answer"], r["Incorrect Answer 1"], r["Incorrect Answer 2"], r["Incorrect Answer 3"]]; o = [x.strip() for x in o]; ix = list(range(4)); random.Random(f"15|{u}").shuffle(ix)
            out[u] = dict(uid=u, ds=ds, kind="mcq", question=r["Question"].strip(), options=[o[i] for i in ix], answer="ABCD"[ix.index(0)], stratum=r.get("High-level domain", ""))
        assert len(out) == 198, len(out)
    elif ds == "humaneval":
        for r in _pq("humanevalplus.parquet").itertuples(): out[r.task_id] = dict(uid=r.task_id, ds=ds, kind="code", question=r.prompt, entry=r.entry_point)
        assert len(out) == 164
    elif ds == "codedev":
        for s in ("train", "validation", "test"):
            for r in _pq(f"mbpp_{s}.parquet").itertuples():
                t = list(r.test_list); out[f"mbpp/{r.task_id}"] = dict(uid=f"mbpp/{r.task_id}", ds=ds, kind="code", question=r.text.strip() + "\nYour code should satisfy these tests:\n" + "\n".join(t), tests=t, setup=r.test_setup_code)
    else: raise ValueError(ds)
    return out


def prompt(tok, it, fam):
    if it["kind"] != "code": return build_prompt(tok, it, fam)
    s = tok.apply_chat_template([{"role": "user", "content": f"{CODE_INSTR}\n```\n{it['question'].strip()}\n```\n"}], tokenize=False, add_generation_prompt=True)
    return tok(s, add_special_tokens=False).input_ids


def code_of(text):
    """last fenced python block of the final part (the block that defines the entry point is preferred by the caller)"""
    f, closed = split_reasoning(text)
    b = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)(?:```|\Z)", f, flags=re.S)
    return b if b else ([f] if closed is not False else [])


def pick_code(text, entry=None):
    b = code_of(text)
    if entry:
        c = [x for x in b if re.search(rf"def\s+{re.escape(entry)}\s*\(", x)]
        b = c or b
    return b[-1] if b else ""


def grade_text(it, text):
    """math / mcq only; code is executed by scripts/lf_v15_grade.py in a sandbox"""
    return grade_math(text, it["answer"]) if it["kind"] == "math" else grade_mcq(text, it["answer"], len(it["options"]))


def norm(q): return re.sub(r"[^a-z0-9]+", " ", q.lower()).strip()


def grams(q, n=8):
    w = norm(q).split(); return {hash(tuple(w[i:i + n])) for i in range(max(1, len(w) - n + 1))}
