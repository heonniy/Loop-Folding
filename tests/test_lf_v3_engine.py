"""lf_v3 physical engine parity (GPU, loads the real checkpoints). LFV3_MODELS=huginn,ouro14t,dory pytest -q tests/test_lf_v3_engine.py

1. map 'full' (one bank per loop) == native Engine.decode (all impls)
2. physical map == logical map (native per-loop engine whose banks are overwritten with the mapped bank after prefill and
   after every token), for the primary map of the family, both prefill conventions handled the same way ('natx')
3. Dory: physical 'last' map == the author-native recurrent_kv_cache_mode='last_loop' model (HF forward, own cache)
4. memory: the physical engine allocates P / D of the core history bytes
"""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from loopfold.registry import MODELS  # noqa: E402
from loopfold.engine import Engine, load_native  # noqa: E402
from loopfold.lf_v3_engine import PhysEngine, parse_map  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU")
NAMES = [m for m in os.environ.get("LFV3_MODELS", "huginn,ouro14t,dory").split(",") if m]
TEXT = ("The committee met on Tuesday to review the proposal for the new library. After a long discussion about the "
        "budget, the members agreed that the building should include a reading room, a children's section and a small "
        "auditorium for public lectures. Construction is expected to begin next spring and to last about two years.")
_CACHE = {}


def model(name):
    if name not in _CACHE:
        _CACHE.clear()
        torch.cuda.empty_cache()
        spec = MODELS[name]
        m, tok = load_native(spec, depth=spec.d_ref)
        m.requires_grad_(False)
        _CACHE[name] = (spec, m, tok)
    return _CACHE[name]


def ids_of(tok, n=48):
    ids = tok(TEXT, add_special_tokens=True).input_ids
    return torch.tensor(ids[:n], device="cuda")


def relmax(a, b):
    return ((a.float() - b.float()).abs().max() / b.float().abs().max()).item()


def run(eng, ids, P, logical_map=None):
    """prefill ids[:P] on row 0 (all rows identical), then teacher-forced decode -> logits [n, V]"""
    for b in range(eng.B):
        eng.set_s0(b, 1234)
        eng.prefill(b, ids[:P])
    if logical_map is not None:
        m = torch.tensor(logical_map, device="cuda")
        eng.Kcore[:, :, :, :, :P] = eng.Kcore[:, m, :, :, :P].clone()
        eng.Vcore[:, :, :, :, :P] = eng.Vcore[:, m, :, :, :P].clone()
    out = []
    for t in range(P, len(ids)):
        tok = ids[t:t + 1].expand(eng.B)
        pos = eng.pos.clone()
        out.append(eng.decode(tok)[0])
        if logical_map is not None:
            ar = torch.arange(eng.B, device="cuda")
            for buf in (eng.Kcore, eng.Vcore):
                buf[:, :, ar, :, pos] = buf[:, m][:, :, ar, :, pos].clone()
    return torch.stack(out)


@pytest.mark.parametrize("name", NAMES)
def test_full_map_equals_native(name):
    spec, m, tok = model(name)
    ids = ids_of(tok)
    D, T = spec.d_ref, 64
    ref = run(Engine(spec, m, B=2, T=T, D=D), ids, 24)
    for impl in ("fused", "triton", "math", "gather"):
        E = PhysEngine(spec, m, B=2, T=T, D=D, bank_map=parse_map("full", D), impl=impl)
        out = run(E, ids, 24)
        E.close()
        assert relmax(out, ref) < 3e-2, (impl, relmax(out, ref))
        assert (out.argmax(-1) == ref.argmax(-1)).float().mean() > 0.95


@pytest.mark.parametrize("name", NAMES)
def test_physical_equals_logical_map(name):
    spec, m, tok = model(name)
    ids = ids_of(tok)
    D, T = spec.d_ref, 64
    mp = parse_map("primary", D, spec.family)
    ref = run(Engine(spec, m, B=2, T=T, D=D), ids, 24, logical_map=mp)
    E = PhysEngine(spec, m, B=2, T=T, D=D, bank_map=mp, impl="fused")
    out = run(E, ids, 24)
    assert E.P == len(set(mp)) and E.Kb.shape[1] == E.P
    full = Engine(spec, m, B=2, T=T, D=D)
    core_full = full.Kcore.numel() * 2 * full.Kcore.element_size()
    core_phys = E.Kb.numel() * 2 * E.Kb.element_size()
    assert abs(core_phys / core_full - E.P / D) < 1e-9
    E.close()
    assert relmax(out, ref) < 3e-2, relmax(out, ref)
    assert (out.argmax(-1) == ref.argmax(-1)).float().mean() > 0.95


@pytest.mark.skipif("dory" not in NAMES, reason="dory not selected")
def test_dory_native_last_loop():
    from transformers import DynamicCache
    spec, m, tok = model("dory")
    ids = ids_of(tok)
    D, T, P = spec.d_ref, 64, 24
    E = PhysEngine(spec, m, B=1, T=T, D=D, bank_map=parse_map("last", D), impl="fused")
    out = run(E, ids, P)
    E.close()
    old = m.config.recurrent_kv_cache_mode
    m.config.recurrent_kv_cache_mode = "last_loop"
    try:
        cache = DynamicCache(config=m.config)
        m(input_ids=ids[None, :P], cache=cache, use_cache=True)
        nat = []
        for t in range(P, len(ids)):
            o = m(input_ids=ids[None, t:t + 1], cache=cache, use_cache=True)
            nat.append(o.logits[0, -1].float())
        nat = torch.stack(nat)
    finally:
        m.config.recurrent_kv_cache_mode = old
    assert relmax(out, nat) < 3e-2, relmax(out, nat)
    assert (out.argmax(-1) == nat.argmax(-1)).float().mean() > 0.95
