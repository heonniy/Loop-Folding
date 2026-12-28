"""lf_v15: attention kernel against a direct double loop, rule arithmetic, task graders. python -m pytest tests/test_lf_v15.py (kernel part needs a GPU)"""
import math
import pytest
import torch

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def ref_attn(q, K, V, n, extra=()):
    ks, vs = [K[:, i] for i in range(n)], [V[:, i] for i in range(n)]
    for k, v in extra: ks.append(k), vs.append(v)
    k, v = torch.stack(ks, 1), torch.stack(vs, 1); z = (k @ q[:, :, None])[..., 0] / math.sqrt(q.shape[1]); return (z.softmax(-1)[..., None] * v).sum(1)


@gpu
@pytest.mark.parametrize("model,arm", [("ouro14t", "v013"), ("ouro14t", "O23")])
def test_shared_pass_equals_separate_lanes(model, arm):
    """delay 2 (one pass for both tokens of the last bank) against two separate lanes with the write in between"""
    from lf_v7_roll import setup
    from loopfold.lf_v15_engine import Eng15
    spec, m, tok = setup(model, "bf16"); D = spec.d_ref; g = torch.Generator("cuda").manual_seed(0)
    with torch.no_grad():
        E = Eng15(spec, m, B=3, T=200, D=D); ids = torch.randint(100, 5000, (3, 150), generator=g, device="cuda")
        for b in range(3): E.set_s0(b, 0); E.prefill(b, ids[b], depth=D, capture_pos=[149])
        p = torch.tensor([150, 120, 97], dtype=torch.int32, device="cuda"); X = torch.randn(6, E.H, generator=g, device="cuda").to(E.dtype); d = D - 1
        a = E.lanes_call((d,), X[:3], p - 1).float(); b_ = E.lanes_call((d,), X[3:], p).float(); y = E.lanes_call((d, d), X, torch.cat([p - 1, p]), pair=True).float(); E.close()
    r = torch.cat([a, b_]); assert ((y - r).norm(dim=-1) / r.norm(dim=-1)).max() < .03


@gpu
@pytest.mark.parametrize("geo", [(16, 16, 128, False, False), (16, 4, 256, False, True), (55, 55, 96, True, False)])
@pytest.mark.parametrize("B,extra", [(1, 0), (3, 0), (2, 1)])
def test_pair_kernel(geo, B, extra):
    """pair = two lanes with the write in between, and nothing outside the buffers is read (they sit between NaN rows)"""
    from loopfold.kernels import lf_v15_kernels as K
    nh, nkv, hd, il, nm = geo; T, L = 300, 2 + extra; N, F = B * L, (nh + 2 * nkv) * hd; g = torch.Generator("cuda").manual_seed(1); dt = torch.bfloat16
    big = torch.full((3 * N, F), float("nan"), device="cuda", dtype=dt); q = big[N:2 * N]; q.copy_(torch.randn(N, F, generator=g, device="cuda") * .3); th = torch.randn(T, hd // 2, generator=g, device="cuda"); c, s = (torch.repeat_interleave(f(th), 2, -1) if il else torch.cat([f(th)] * 2, -1) for f in (torch.cos, torch.sin))
    c, s = (x.float() if il else x.to(dt) for x in (c, s)); bank = [torch.randn(1 + extra, B, nkv, T, hd, generator=g, device="cuda").to(dt) for _ in range(2)]; dep = torch.tensor([0] * extra + [extra, extra], dtype=torch.int32, device="cuda"); p = torch.arange(200, 200 + B, dtype=torch.int32, device="cuda"); pos = torch.cat([p] * extra + [p - 1, p]); out = []
    for kw in (dict(pair=True), dict(put=(L - 2, L - 1))):
        KB, VB = (x.clone() for x in bank); KB[..., 204:, :] = float("nan"); y = torch.empty(N, nh * hd, device="cuda", dtype=dt); K.attention(q, KB, VB, None, None, dep, None, pos, c, s, B, nh, nkv, hd, hd ** -.5, None, y, il=il, norm=nm, **kw); out.append((y.float(), KB[extra, torch.arange(B), :, p.long()].float()))
    assert all(torch.isfinite(x).all() for o in out for x in o); (a, ka), (b, kb) = out; assert ((a - b).norm(dim=-1) / b.norm(dim=-1)).max() < .02 and torch.equal(ka, kb)


def test_paths():
    import json, os
    from loopfold.lf_v15_fold import Arm15
    d = json.load(open(os.path.join(os.path.dirname(__file__), "../configs/lf_v15/arms.json")))["models"]
    for m, A in d.items():
        for n, c in A.items():
            a = Arm15(n, {k: v for k, v in c.items() if k not in "PH"}, m, 32 if m == "huginn" else 4); assert a.lanes >= a.calls and sum(w[2] for w in a.wins) == a.n
            if a.pipe: assert (a.calls, a.lanes, a.lag) == (1, a.n + 1, a.n - 1)
            elif a.ver: assert a.wins[-1][1] == 2 and a.delay


def test_graders():
    from loopfold import lf_v15_tasks as T
    assert hasattr(T, "prompt") and hasattr(T, "load")
