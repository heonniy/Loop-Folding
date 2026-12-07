"""C1F CPU unit tests (no model, no data). Run: python tests/test_c1f_unit.py  (or pytest)."""
import json
import os
import shutil
import sys
import tempfile

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from loopfold.c1f import (UidStore, config_hash, decomposition_identity, decomposition_identity_scaled, mag_dir, near_duplicate_pairs,  # noqa
                          predictors, rand_in_span, rand_orth_to, rand_unit, span_basis, span_energy, UnionFind, ukey)

torch.manual_seed(0)
H = 64


def test_affine_residual_identity():
    """e_{i+1} = T_i(e_i) - r_i exactly, with T_i(e)=F_i(h+e)-F_i(h), r_i = F_i(hat_h_i) - hat_h_{i+1}"""
    D = 5
    A = [torch.randn(H, H, dtype=torch.float64) / H ** 0.5 for _ in range(D)]
    c = [torch.randn(H, dtype=torch.float64) for _ in range(D)]
    Fi = lambda i, x: torch.tanh(A[i] @ x + c[i])  # nonlinear: identity is exact, not linearized
    h = [torch.randn(H, dtype=torch.float64)]
    for i in range(D):
        h.append(Fi(i, h[i]))
    hat = [hh + 0.05 * torch.randn(H, dtype=torch.float64) for hh in h]
    for i in range(D):
        e_i, e_n = hat[i] - h[i], hat[i + 1] - h[i + 1]
        T = Fi(i, h[i] + e_i) - Fi(i, h[i])
        r = Fi(i, hat[i]) - hat[i + 1]
        assert torch.allclose(e_n, T - r, atol=1e-12)


def test_magnitude_direction_identity():
    for _ in range(20):
        d, dh = torch.randn(H), torch.randn(H) * torch.rand(1) * 3
        assert decomposition_identity(dh, d) < 1e-5
        m, u = mag_dir(d)
        assert abs(float(u.norm()) - 1) < 1e-6 and torch.allclose(m * u, d, atol=1e-5)
    # huge-ratio case: unscaled residual grows ~eps*ratio^2, scaled stays at eps
    d = torch.randn(H)
    dh = 600 * torch.randn(H)
    assert decomposition_identity_scaled(dh, d) < 1e-5


def test_projection_and_spans():
    V = torch.randn(3, H)
    Q = span_basis(V)
    assert Q.shape[0] == 3 and torch.allclose(Q @ Q.T, torch.eye(3), atol=1e-5)
    inside = torch.randn(3) @ V
    assert abs(float(span_energy(inside[None], Q)[0]) - 1) < 1e-5
    v_in = rand_in_span(Q, 7)
    assert abs(float(span_energy(v_in[None], Q)[0]) - 1) < 1e-5 and abs(float(v_in.norm()) - 1) < 1e-5
    v_or = rand_orth_to(Q, H, 7, "cpu")
    assert float(span_energy(v_or[None], Q)[0]) < 1e-10
    # rank-deficient input -> rank detected
    assert span_basis(torch.stack([V[0], 2 * V[0]])).shape[0] == 1
    # optimal scalar projection is the least-squares best along a fixed direction
    d, uh = torch.randn(H), torch.nn.functional.normalize(torch.randn(H), dim=0)
    s = float(d @ uh)
    best = float((d - s * uh).norm())
    for eps in (-0.1, 0.1):
        assert best <= float((d - (s + eps) * uh).norm()) + 1e-6


def test_predictors_no_future_leak():
    Hs = torch.randn(9, H)
    for a in range(9):
        for k in (1, 2, 4):
            p1 = predictors(Hs, a, k)
            Hs2 = Hs.clone()
            Hs2[a + 1:] += 100 * torch.randn_like(Hs2[a + 1:])
            p2 = predictors(Hs2, a, k)
            assert p1.keys() == p2.keys()
            for n in p1:
                assert torch.equal(p1[n], p2[n]), (a, k, n)
    # const at k: no displacement; linear exact for linear trajectories
    lin = torch.stack([torch.ones(H) * i for i in range(6)])
    assert torch.allclose(predictors(lin, 3, 2)["linear"], lin[5])


def test_seeded_directions():
    a, b = rand_unit(2, H, 11), rand_unit(2, H, 11)
    assert torch.equal(a, b) and not torch.equal(a, rand_unit(2, H, 23))
    assert torch.allclose(a.norm(dim=-1), torch.ones(2), atol=1e-6)


def test_uidstore_resume_semantics():
    d = tempfile.mkdtemp()
    try:
        s = UidStore(d, config_hash({"x": 1}))
        rows = [{"uid": "a/1", "v": i} for i in range(5)]
        assert not s.is_done("a/1")
        # interrupted write: temp file present, no marker -> incomplete
        rp, vp, mp = s.paths("a/1")
        open(rp + ".tmp.999", "w").write("partial")
        assert not s.is_done("a/1")
        # interrupted after rows written but before marker -> incomplete
        open(rp, "w").write(json.dumps(rows[0]) + "\n")
        assert not s.is_done("a/1")
        m = s.write("a/1", rows, expected_rows=5, vectors={"x": torch.ones(3)})
        assert s.is_done("a/1") and s.load_rows("a/1") == [dict(r) for r in rows]
        # duplicate shard writes identical content -> still complete, same checksum
        m2 = s.write("a/1", rows, expected_rows=5, vectors={"x": torch.ones(3)})
        assert m2["sha256"] == m["sha256"] and s.is_done("a/1")
        # row-count mismatch -> incomplete (requeue)
        s.write("a/2", rows[:3], expected_rows=5)
        assert not s.is_done("a/2")
        # corrupt rows -> checksum fails
        open(rp, "a").write("{}\n")
        assert not s.is_done("a/1") and s.is_done("a/1", verify=False)
        # corrupt vectors -> fails
        s.write("a/1", rows, expected_rows=5, vectors={"x": torch.ones(3)})
        open(vp, "ab").write(b"x")
        assert not s.is_done("a/1")
        # config change -> not done under the new config
        s.write("a/1", rows, expected_rows=5)
        assert not UidStore(d, config_hash({"x": 2})).is_done("a/1")
        rep = s.validate(["a/1", "a/2", "a/3"])
        assert rep["complete"] == ["a/1"] and rep["corrupt"] == ["a/2"] and rep["missing"] == ["a/3"]
        s.write("zz/9", rows, expected_rows=5)
        assert s.validate(["a/1"])["unexpected"] == [ukey("a/2"), ukey("zz/9")] or \
            sorted(s.validate(["a/1"])["unexpected"]) == sorted([ukey("a/2"), ukey("zz/9")])
        assert ukey("a/1") != ukey("a_1")  # sanitized names cannot collide
    finally:
        shutil.rmtree(d)


def test_grouping():
    uf = UnionFind()
    uf.union("a", "b"); uf.union("c", "d"); uf.union("b", "d")
    assert len({uf.find(x) for x in "abcd"}) == 1 and uf.find("e") == "e"
    texts = {"x": "Rania saw a 210-foot whale with 7 remoras attached to it. What percentage of the length?",
             "y": "Rania saw a 99-foot whale with 3 remoras attached to it. What percentage of the length?",
             "z": "Compute the derivative of a polynomial with integer coefficients and report the value."}
    pairs = {(a, b) for a, b, _ in near_duplicate_pairs(texts, thr=0.6)}
    assert ("x", "y") in pairs and not any("z" in p for p in pairs)


if __name__ == "__main__":
    n = 0
    for k, f in sorted(globals().items()):
        if k.startswith("test_") and callable(f):
            f()
            n += 1
            print("PASS", k)
    print(f"ALL {n} PASSED")
