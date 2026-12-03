"""Numerical noise floor: native bf16 and engine bf16 vs native fp32 (and engine fp32) on the same prompts."""
import json, os, sys, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from loopfold.registry import MODELS
from loopfold.engine import Engine, load_native, set_native_depth
key, out = sys.argv[1], sys.argv[2]
spec = MODELS[key]
torch.backends.cuda.matmul.allow_tf32 = False
LONG = " ".join(["The quick brown fox jumps over the lazy dog while the committee reviews section %d of the report." % i
                 for i in range(60)]) + " Summarize the report in one sentence."
REAL = open(os.path.join(os.path.dirname(__file__), "fixtures_long.txt")).read() if os.path.exists(os.path.join(os.path.dirname(__file__), "fixtures_long.txt")) else None
res = {}
def lg(m, tok, ids, d, s0):
    set_native_depth(spec, m, d)
    x = torch.tensor([ids], device="cuda")
    with torch.no_grad():
        if spec.family == "huginn":
            return m(input_ids=x, input_states=s0[:len(ids)][None].to(next(m.parameters()).dtype), num_steps=(torch.tensor(d), torch.tensor(0))).logits[0].float()
        return m(input_ids=x, use_cache=False).logits[0].float()
def cmp(a, b):
    la, lb = torch.log_softmax(a, -1), torch.log_softmax(b, -1)
    kl = (lb.exp() * (lb - la)).sum(-1)
    return {"rel_l2": float((a-b).norm()/b.norm()), "top1": float((a.argmax(-1)==b.argmax(-1)).float().mean()), "kl_mean": float(kl.mean()), "kl_max": float(kl.max())}
m16, tok = load_native(spec)
texts = {"long_synthetic": LONG}
import pandas as pd
d0 = pd.read_parquet(os.path.expanduser("~/lf_data/TIGER-Lab/MMLU-Pro/data/test-00000-of-00001.parquet"))
texts["mmlu_concat"] = "\n\n".join(d0.question.iloc[:12].tolist())
ids_all = {k: tok(v).input_ids[:1500] for k, v in texts.items()}
try:
    ids_all["long_chat"] = tok(tok.apply_chat_template([{"role": "user", "content": LONG}], tokenize=False, add_generation_prompt=True), add_special_tokens=False).input_ids
except Exception as ex:
    print("no chat template", ex)
eng16 = Engine(spec, m16, B=1, T=2048, D=spec.d_ref)
eng16.set_s0(0, 7)
s0 = eng16.s0[0].clone() if eng16.s0 is not None else None
r16 = {}
for k, ids in ids_all.items():
    for d in spec.sweep:
        r16[(k, d)] = (lg(m16, tok, ids, d, s0), eng16.prefill(0, torch.tensor(ids), depth=d, return_all_logits=True)["logits_all"])
del eng16; m16.cpu(); del m16; torch.cuda.empty_cache()
m32, _ = load_native(spec, dtype=torch.float32)
eng32 = Engine(spec, m32, B=1, T=2048, D=spec.d_ref)
for k, ids in ids_all.items():
    for d in spec.sweep:
        n32 = lg(m32, tok, ids, d, s0.float() if s0 is not None else None)
        if eng32.s0 is not None: eng32.s0[0] = s0.float()
        e32 = eng32.prefill(0, torch.tensor(ids), depth=d, return_all_logits=True)["logits_all"]
        n16, e16 = r16[(k, d)]
        res[f"{k}|d{d}|len{len(ids)}"] = {"native16_vs_native32": cmp(n16, n32), "engine16_vs_native32": cmp(e16, n32),
                                         "engine16_vs_native16": cmp(e16, n16), "engine32_vs_native32": cmp(e32, n32)}
        print(k, d, {kk: (round(v["rel_l2"], 4), round(v["kl_mean"], 5), round(v["top1"], 4)) for kk, v in res[f"{k}|d{d}|len{len(ids)}"].items()}, flush=True)
json.dump(res, open(out, "w"), indent=1)
