"""C1F GPU validation of the intervention primitives on the real engine (one model per call).

Checks (fp32 unless noted), on one fit-split problem / 3 positions:
  1 prefix-cache immutability: all KV buffers and row positions bitwise unchanged after cand_core / cand_readout /
    autograd VJP / margin gradient
  2 zero control: F_i(h_i) (candidate path) vs the prefill state h_{i+1}
  3 batch invariance: candidate rows evaluated in one batch vs one at a time
  4 native readout: cand_readout(h_D) logits vs prefill logits at the same position
  5 FD JVP vs autograd VJP adjoint consistency <w, Jv> vs <J^T w, v>
  6 determinism: identical call twice -> bitwise identical (fp32 and bf16 same shapes)
  7 bf16 vs fp32 state difference (reported, not asserted)
python tests/test_c1f_gpu.py --model ouro14t --out results/category1f/F0/gpu_validation_ouro14t.json
"""
import argparse
import hashlib
import json
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from loopfold.registry import MODELS  # noqa: E402
from loopfold.engine import Engine, load_native  # noqa: E402
from loopfold.data import load, build_prompt  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()
ROOT = os.path.join(os.path.dirname(__file__), "..")
RAW = os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw"))
spec = MODELS[args.model]
D = spec.d_ref
SPLIT = json.load(open(f"{ROOT}/configs/c1f/split_{args.model}.json"))
u = sorted(SPLIT["roles"]["fit"], key=lambda x: SPLIT["positions"][x]["G"])[len(SPLIT["roles"]["fit"]) // 4]
ds = SPLIT["meta"][u]["ds"]
item = {x["uid"]: x for x in load(ds)}[u]
import glob  # noqa: E402
ref = None
for f in glob.glob(f"{RAW}/e01/pilot/{args.model}/d{D}/{ds}_discovery*.jsonl"):
    for l in open(f):
        if u in l:
            r = json.loads(l)
            if r["uid"] == u:
                ref = r
res = {"model": args.model, "uid": u, "checks": {}}


def kv_digest(eng):
    h = hashlib.sha256()
    for t in (eng.Kpre, eng.Vpre, eng.Kpost, eng.Vpost, eng.Kcore, eng.Vcore, eng.pos):
        h.update(t.detach().float().cpu().numpy().tobytes())
    return h.hexdigest()


def run(dtype):
    model, tok = load_native(spec, depth=D, dtype=dtype)
    for p in model.parameters():
        p.requires_grad_(False)
    p_ids = build_prompt(tok, item, spec.family)
    g_ids = list(ref["gen_ids"]) if ref.get("gen_ids") is not None else tok(ref["text"], add_special_tokens=False)["input_ids"]
    ids = p_ids + g_ids
    pos = SPLIT["positions"][u]["pos"][:3]
    eng = Engine(spec, model, B=1, T=len(ids) + 8, D=D)
    if spec.family == "huginn":
        eng.set_s0(0, ref["seed"])
    with torch.no_grad():
        out = eng.prefill(0, torch.tensor(ids), depth=D, capture_pos=pos, return_all_logits=True)
    ST, E = out["states"].float(), out.get("e")
    dig0 = kv_digest(eng)
    stats = {"zero_ctrl_max_rel": 0.0, "batch_vs_single_max_rel": 0.0, "readout_max_abs_logit_diff": 0.0,
             "adjoint_rel_err_max": 0.0, "determinism_bitwise": True}
    for j, t in enumerate(pos):
        Hs = ST[:, j]
        e_t = None if E is None else E[j]
        with torch.no_grad():
            for i in range(D):
                y = eng.cand_core(0, t, i, Hs[i:i + 1], e_t).float()[0]
                stats["zero_ctrl_max_rel"] = max(stats["zero_ctrl_max_rel"], float((y - Hs[i + 1]).norm() / Hs[i + 1].norm()))
            i = D // 2
            X = Hs[i][None] + 0.05 * Hs[i].norm() * torch.nn.functional.normalize(torch.randn(5, Hs.shape[-1],
                                                                                              device=Hs.device), dim=-1)
            Yb = eng.cand_core(0, t, i, X, e_t).float()
            Ys = torch.cat([eng.cand_core(0, t, i, X[q:q + 1], e_t).float() for q in range(5)])
            stats["batch_vs_single_max_rel"] = max(stats["batch_vs_single_max_rel"],
                                                   float(((Yb - Ys).norm(dim=-1) / Ys.norm(dim=-1)).max()))
            Yb2 = eng.cand_core(0, t, i, X, e_t).float()
            stats["determinism_bitwise"] &= bool(torch.equal(Yb, Yb2))
            lg = eng.head(eng.cand_readout(0, t, Hs[D:D + 1]))[0]
            stats["readout_max_abs_logit_diff"] = max(stats["readout_max_abs_logit_diff"],
                                                      float((lg - out["logits_all"][t]).abs().max()))
        # adjoint consistency FD-JVP vs autograd-VJP
        h = Hs[i]
        v = torch.nn.functional.normalize(torch.randn_like(h), dim=0)
        w = torch.nn.functional.normalize(torch.randn_like(h), dim=0)
        eps = 1e-3 * float(h.norm())
        with torch.no_grad():
            Y = eng.cand_core(0, t, i, torch.stack([h + eps * v, h - eps * v]), e_t).float()
        Jv = (Y[0] - Y[1]) / (2 * eps)
        with torch.enable_grad():
            x = h.clone().to(eng.dtype).requires_grad_(True)
            y = eng.cand_core(0, t, i, x[None], e_t)[0].float()
            (g,) = torch.autograd.grad(y, x, grad_outputs=w.to(y.dtype))
            xr = Hs[D].clone().to(eng.dtype).requires_grad_(True)
            lgr = eng.head(eng.cand_readout(0, t, xr[None]))[0]
            top2 = lgr.topk(2).indices
            torch.autograd.grad(lgr[top2[0]] - lgr[top2[1]], xr)
        a, b = float(w @ Jv), float(g.float() @ v)
        stats["adjoint_rel_err_max"] = max(stats["adjoint_rel_err_max"], abs(a - b) / max(abs(a), abs(b), 1e-12))
    stats["prefix_cache_unchanged"] = kv_digest(eng) == dig0
    stats["states"] = ST.cpu()
    del eng, model
    torch.cuda.empty_cache()
    return stats


s32 = run(torch.float32)
s16 = run(torch.bfloat16)
st32, st16 = s32.pop("states"), s16.pop("states")
res["checks"]["fp32"] = s32
res["checks"]["bf16"] = s16
res["bf16_vs_fp32_state_rel_by_depth"] = ((st16 - st32).norm(dim=-1) / st32.norm(dim=-1)).max(-1).values.tolist()
TOL = {"zero_ctrl_max_rel": 1e-5, "batch_vs_single_max_rel": 1e-5, "readout_max_abs_logit_diff": 1e-3,
       "adjoint_rel_err_max": 5e-2}
res["pass"] = bool(s32["prefix_cache_unchanged"] and s16["prefix_cache_unchanged"] and s32["determinism_bitwise"] and
                   s16["determinism_bitwise"] and all(s32[k] <= v for k, v in TOL.items()))
res["tolerances_fp32"] = TOL
os.makedirs(os.path.dirname(args.out), exist_ok=True)
json.dump(res, open(args.out, "w"), indent=1)
print(json.dumps(res, indent=1))
