"""lf_v4 executors on the real checkpoint after a real same-map prompt:
  * run (all lanes), run_pruned (one call per unique lane) and run_pruned(grouped=True) (one PhysEngine4 lane-list call per
    round) give the same logits and committed banks (BF16 kernel tolerance);
  * selected-depth paths ('path:i,j') equal the explicit sequential composition and the KV map may only read evaluated
    depths;
  * the '.fc' arm keeps the corrector in window 0 only, the '.first' arm in every window (V3 Rig3.run semantics).
LFV4_MODELS=huginn,ouro14t,dory pytest -q tests/test_lf_v4_exec.py"""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU")
MODELS_ = os.environ.get("LFV4_MODELS", "ouro14t").split(",")
MAPS = {"huginn": "last", "ouro": "0_1_3_3", "dory": "last"}
CASES = {"huginn": ["8:2+", "4:2+"], "ouro": ["1:1/3:2", "4:2", "1:1/3:1"], "dory": ["4:2"]}


def relmax(a, b):
    return ((a.float() - b.float()).abs().max() / b.float().abs().max().clamp_min(1e-30)).item()


def _setup(name):
    from loopfold.registry import MODELS
    from loopfold.engine import load_native
    spec = MODELS[name]
    m, tok = load_native(spec, depth=spec.d_ref, dtype=torch.bfloat16)
    ids = tok("The history of the loop model starts with a simple question about depth and", return_tensors="pt").input_ids[0].cuda()
    return spec, m, ids


def _prefix(spec, m, ids, mp):
    from loopfold.lf_v3_engine import parse_map
    from loopfold.lf_v4_engine import PhysEngine4
    D = spec.d_ref
    E = PhysEngine4(spec, m, B=1, T=64, D=D, bank_map=parse_map(mp, D, spec.family), impl="fused")
    if spec.family == "huginn":
        E.set_s0(0, 1234)
    with torch.no_grad():
        for t in range(len(ids) - 1):
            E.step(ids[t:t + 1], kmax=t + 1)
    return E


@pytest.mark.parametrize("name", MODELS_)
def test_executors_agree(name):
    from loopfold.lf_v4_rig import Arm4, Rig4, expand4
    spec, m, ids = _setup(name)
    fam = spec.family
    for sched in CASES[fam]:
        outs = {}
        for mode in ("full", "pruned", "gpruned"):
            E = _prefix(spec, m, ids, MAPS[fam])
            with torch.no_grad():
                rig = Rig4(E, expand4(sched, spec.d_ref), [Arm4("x=jac")])
                pos = E.pos.clone()
                h0, e, c = rig.begin(ids[-1:], pos, int(pos.max()) + 1)
                res = rig.run(h0, e, pos, int(pos.max()) + 1) if mode == "full" else \
                    rig.run_pruned(h0, e, pos, int(pos.max()) + 1, grouped=mode == "gpruned")
                lg = rig.readout(res["final"], c)
                rig.commit(res, e, c[1])
                outs[mode] = (lg.float(), E.Kb[:, :, 0, :, int(pos)].clone(), rig.nF)
            E.close()
        for mode in ("pruned", "gpruned"):
            assert relmax(outs[mode][0], outs["full"][0]) < 2e-2, (name, sched, mode, relmax(outs[mode][0], outs["full"][0]))
            assert relmax(outs[mode][1], outs["full"][1]) < 2e-2, (name, sched, mode, "banks")
        assert outs["gpruned"][2] <= outs["pruned"][2]


@pytest.mark.parametrize("name", [x for x in MODELS_ if x.startswith("ouro")])
def test_path_equals_composition(name):
    from loopfold.lf_v4_rig import Arm4, Rig4, expand4, check_map
    from loopfold.lf_v3_engine import parse_map
    spec, m, ids = _setup(name)
    D = spec.d_ref
    with pytest.raises(AssertionError):
        check_map(expand4("path:0,3", D), parse_map("0_1_3_3", D, "ouro"))
    E = _prefix(spec, m, ids, "0_3_3_3")
    with torch.no_grad():
        rig = Rig4(E, expand4("path:0,3", D), [Arm4("x=jac")])
        pos = E.pos.clone()
        km = int(pos.max()) + 1
        h0, e, c = rig.begin(ids[-1:], pos, km)
        res = rig.run(h0, e, pos, km)
        h1 = rig.group(0, h0[None], e, pos, km)[0]
        h4 = rig.group(3, h1[None], e, pos, km)[0]
    assert relmax(res["final"], h4) < 1e-5
    assert relmax(res["xc"][1], h1) < 1e-5 and relmax(res["xc"][3], h1) < 1e-5  # skipped depths carry the state
    E.close()


@pytest.mark.parametrize("name", [x for x in MODELS_ if x == "huginn"])
def test_first_window_scope(name):
    """.first keeps the secant corrector in later windows (non-zero later-window secant), .fc does not"""
    from loopfold.lf_v4_rig import Arm4, Rig4, expand4
    spec, m, ids = _setup(name)
    st = {}
    for arm in ("p=ps.pf.sec.first", "p=ps.pf.sec.fc"):
        E = _prefix(spec, m, ids, "last")
        with torch.no_grad():
            rig = Rig4(E, expand4("8:2+", spec.d_ref), [Arm4(arm)])
            for _ in range(2):  # the second token has a previous-token state for the predictor
                pos = E.pos.clone()
                h0, e, c = rig.begin(ids[-1:], pos, int(pos.max()) + 1)
                res = rig.run(h0, e, pos, int(pos.max()) + 1)
                rig.commit(res, e, c[1])
                E.pos += 1
        st[arm] = float(rig.stats.get("sec_late_p", 0.0))
        E.close()
    assert st["p=ps.pf.sec.first"] > 0 and st["p=ps.pf.sec.fc"] == 0
