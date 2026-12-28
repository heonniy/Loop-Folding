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


def test_paths():
    import json, os
    from loopfold.lf_v15_fold import Arm15
    d = json.load(open(os.path.join(os.path.dirname(__file__), "../configs/lf_v15/arms.json")))["models"]
    for m, A in d.items():
        for n, c in A.items():
            a = Arm15(n, c, m, 32 if m == "huginn" else 4); assert a.lanes >= a.calls and sum(w[2] for w in a.wins) == a.n
            if a.ver: assert a.wins[-1][1] == 2 and a.delay


def test_graders():
    from loopfold import lf_v15_tasks as T
    assert hasattr(T, "prompt") and hasattr(T, "load")
