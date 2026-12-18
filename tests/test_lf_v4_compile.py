"""lf_v4: compiled native submodules (lf_v4_engine.compile_submodules) give the same next-token distribution as eager on a
real prompt through the native engine (BF16 tolerance). LFV4_MODELS=huginn,ouro14t pytest -q tests/test_lf_v4_compile.py"""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU")
MODELS_ = os.environ.get("LFV4_MODELS", "ouro14t").split(",")


@pytest.mark.parametrize("name", MODELS_)
def test_compiled_submodules_match_eager(name):
    from loopfold.registry import MODELS
    from loopfold.engine import Engine, load_native
    from loopfold.lf_v4_engine import compile_submodules
    spec = MODELS[name]
    m, tok = load_native(spec, depth=spec.d_ref, dtype=torch.bfloat16)
    ids = tok("The history of the loop model starts with a simple question about depth and the meaning of", return_tensors="pt").input_ids[0]
    out = []
    for comp in (False, True):
        if comp:
            assert compile_submodules(m) > 0
        E = Engine(spec, m, B=1, T=64, D=spec.d_ref)
        with torch.no_grad():
            E.prefill(0, ids[:-4])
            lps = [torch.log_softmax(E.decode(ids[-4 + j:-3 + j if j < 3 else None].cuda().view(1)).float(), -1) for j in range(4)]
        out.append(torch.stack(lps))
    kl = (out[0].exp() * (out[0] - out[1])).sum(-1).max().item()
    assert kl < 2e-3, kl
    assert torch.equal(out[0].argmax(-1), out[1].argmax(-1))
