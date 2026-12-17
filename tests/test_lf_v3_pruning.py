"""lf_v3 S3: dependency-aware lane pruning is exact. On the real checkpoint (shared primary map, physical engine), after a
real same-map prompt, a cold-Jacobi fold executed with pruning gives the same logits / committed states / banks as the
unpruned fold and as the serial path with the same depth. LFV3_MODELS=huginn,ouro14t pytest -q tests/test_lf_v3_pruning.py"""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU")
MODELS_ = os.environ.get("LFV3_MODELS", "ouro14t").split(",")
CASES = {"huginn": [("8:2+", "s24/1:1+"), ("4:2+", "s16/1:1+")], "ouro14t": [("1:1/3:2", None)], "ouro26t": [("1:1/3:2", None)],
         "dory": [("4:2", None)]}


def relmax(a, b):
    return ((a.float() - b.float()).abs().max() / b.float().abs().max().clamp_min(1e-30)).item()


@pytest.mark.parametrize("name", MODELS_)
@pytest.mark.parametrize("impl", ["fused", "triton"])
def test_pruned_fold_exact(name, impl):
    from loopfold.registry import MODELS
    from loopfold.engine import load_native
    from loopfold.lf_v3_engine import PhysEngine, parse_map
    from loopfold.lf_v3_rig import Arm3, Rig3, expand
    spec = MODELS[name]
    D = spec.d_ref
    m, tok = load_native(spec, depth=D, dtype=torch.bfloat16)
    ids = tok("The history of the loop model starts with a simple question about depth and", return_tensors="pt").input_ids[0].cuda()
    for fold, serial in CASES[name]:
        outs = {}
        for mode, sched in (("fold", fold), ("pruned", fold)) + ((("serial", serial),) if serial else ()):
            torch.manual_seed(0)
            E = PhysEngine(spec, m, B=1, T=64, D=D, bank_map=parse_map("primary", D, spec.family), impl=impl)
            if spec.family == "huginn":
                E.set_s0(0, 1234)
            with torch.no_grad():
                for t in range(len(ids) - 1):
                    E.step(ids[t:t + 1], kmax=t + 1)
                rig = Rig3(E, expand(sched, D), [Arm3("x=jac")])
                pos = E.pos.clone()
                h0, e, c = rig.begin(ids[-1:], pos, int(pos.max()) + 1)
                res = rig.run_pruned(h0, e, pos, int(pos.max()) + 1) if mode == "pruned" else rig.run(h0, e, pos, int(pos.max()) + 1)
                lg = rig.readout(res["final"], c)
                rig.commit(res, e, c[1])
                outs[mode] = (lg.float(), E.Kb[:, :, 0, :, int(pos)].clone(), res.get("live"))
            E.close()
        assert relmax(outs["pruned"][0], outs["fold"][0]) < 2e-2, (fold, relmax(outs["pruned"][0], outs["fold"][0]))
        assert relmax(outs["pruned"][1], outs["fold"][1]) < 2e-2
        if serial:
            assert relmax(outs["serial"][0], outs["fold"][0]) < 2e-2, (fold, serial, relmax(outs["serial"][0], outs["fold"][0]))
        segs = expand(fold, D)
        assert outs["pruned"][2] == sum(k for _, _, k, _ in segs)
