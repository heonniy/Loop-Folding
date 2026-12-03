"""Category 1 helpers: decode-position sampling, tokenizer-aware token types, native readout metrics."""
from __future__ import annotations

import random
import re

import torch

# metric columns stored per (position, depth) in the native tier
METRICS = ["entropy", "top1_id", "top1_lp", "margin_lp", "target_lp", "kl_ref_to_i", "kl_i_to_ref",
           "top1_eq_ref", "top1_eq_target", "top5_overlap_ref", "top10_overlap_ref", "rank_target",
           "kl_i_to_prev", "top1_eq_prev"]
TOPK = 20

_NUM = re.compile(r"^[\s]*[0-9][0-9.,]*[\s]*$|^[\s]*[.,][0-9]+[\s]*$")
_OP = re.compile(r"^[\s]*(\\(frac|times|cdot|div|pm|sqrt|le|ge|neq|approx|sum|prod|int|left|right|dfrac|tfrac|"
                 r"pi|infty)|[-+*/=^<>()\[\]{}|%!_]+)[\s]*$")
_STRUCT = re.compile(r"^[\s]*$|^[\s]*[#*`~>.,;:\"'\-]+[\s]*$")


def token_type(piece: str, special: bool) -> str:
    """tokenizer-aware coarse type of one decoded token piece (answer-span membership handled separately)"""
    if special:
        return "structural"
    if _NUM.match(piece):
        return "numeric"
    if _OP.match(piece) or piece.strip().startswith("\\"):
        return "operator"
    if _STRUCT.match(piece):
        return "structural"
    return "lexical"


def piece_offsets(tok, ids):
    """char offsets of each token in the concatenation of per-token decodes (approximate for split UTF-8)"""
    pieces = [tok.decode([i], skip_special_tokens=False) for i in ids]
    offs, c = [], 0
    for p in pieces:
        offs.append(c)
        c += len(p)
    return pieces, offs


def answer_span(text: str, kind: str):
    """char span [a,b) of the final answer region: last \\boxed{...} (math) or last 'answer is (X)' (mcq)"""
    if kind == "mcq":
        m = list(re.finditer(r"answer is \(?[A-J]\)?|[Aa]nswer:\s*\(?[A-J]\)?|\\boxed\{[A-J]\}", text))
        return (m[-1].start(), m[-1].end()) if m else None
    k = text.rfind("\\boxed{")
    if k < 0:
        return None
    d, j = 0, k + len("\\boxed{")
    d = 1
    while j < len(text) and d:
        d += {"{": 1, "}": -1}.get(text[j], 0)
        j += 1
    return (k, j)


def sample_positions(P: int, G: int, answer_tok: list[int], seed: int, n: int = 128, n_answer: int = 16):
    """Decode positions t (state of token x_t; readout predicts x_{t+1}) over t in [P-1, P+G-2].
    Always keeps the prompt-end position and up to n_answer final-answer positions; the remaining budget is split
    evenly over early/middle/late thirds, uniform within each third (seeded). Returns sorted positions and a
    region label per position."""
    lo, hi = P - 1, P + G - 2
    allpos = list(range(lo, hi + 1))
    if len(allpos) <= n:
        sel = allpos
    else:
        rng = random.Random(seed)
        keep = {lo}
        ans = [t for t in answer_tok if lo <= t <= hi]
        keep.update(ans[-n_answer:])
        rest = n - len(keep)
        L = hi - lo + 1
        thirds = [range(lo, lo + L // 3), range(lo + L // 3, lo + 2 * L // 3), range(lo + 2 * L // 3, hi + 1)]
        for k, rg in enumerate(thirds):
            cand = [t for t in rg if t not in keep]
            q = rest // 3 + (1 if k < rest % 3 else 0)
            keep.update(rng.sample(cand, min(q, len(cand))))
        sel = sorted(keep)
    L = max(1, hi - lo + 1)
    ans_set = set(answer_tok)
    regions = []
    for t in sel:
        if t == lo:
            regions.append("prompt_end")
        elif t in ans_set:
            regions.append("answer")
        else:
            f = (t - lo) / L
            regions.append("early" if f < 1 / 3 else "middle" if f < 2 / 3 else "late")
    return sel, regions


@torch.no_grad()
def readout_metrics(logits: torch.Tensor, target: int, ref_index: int = -1, chunk: int = 0):
    """logits [n_depth, V] (fp32). Returns metrics [n_depth, len(METRICS)] fp32, topk ids [n,TOPK] int32,
    topk logprobs [n,TOPK] fp16. Exact full-vocabulary KL (both directions) against row ref_index."""
    lp = torch.log_softmax(logits.float(), -1)
    p = lp.exp()
    ref_lp = lp[ref_index]
    ref_p = ref_lp.exp()
    ent = -(p * lp).sum(-1)
    top = lp.topk(TOPK, -1)
    top1 = top.indices[:, 0]
    kl_r_i = (ref_p[None] * (ref_lp[None] - lp)).sum(-1)
    kl_i_r = (p * (lp - ref_lp[None])).sum(-1)
    tlp = lp[:, target]
    rank_t = (lp > tlp[:, None]).sum(-1)
    ref_top = top.indices[ref_index]
    ov5 = torch.stack([torch.isin(top.indices[k, :5], ref_top[:5]).float().mean() for k in range(lp.shape[0])])
    ov10 = torch.stack([torch.isin(top.indices[k, :10], ref_top[:10]).float().mean() for k in range(lp.shape[0])])
    kl_prev = torch.zeros_like(ent)
    kl_prev[1:] = (p[1:] * (lp[1:] - lp[:-1])).sum(-1)       # KL(p_i || p_{i-1}); 0 at the first boundary
    same_prev = torch.ones_like(ent)
    same_prev[1:] = (top1[1:] == top1[:-1]).float()
    M = torch.stack([ent, top1.float(), top.values[:, 0], top.values[:, 0] - top.values[:, 1], tlp, kl_r_i, kl_i_r,
                     (top1 == top1[ref_index]).float(), (top1 == target).float(), ov5, ov10, rank_t.float(),
                     kl_prev, same_prev], -1)
    return M.float().cpu(), top.indices.int().cpu(), top.values.half().cpu()
