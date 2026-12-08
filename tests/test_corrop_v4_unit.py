"""corrop-v4 unit tests (CPU): body grammar, absolute-depth schedules, protected tail, refresh, sharing maps.
python tests/test_corrop_v4_unit.py"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from loopfold import corrop_v3 as V  # noqa: E402
from loopfold import corrop_v4 as V4  # noqa: E402

torch.manual_seed(0)
H, D = 6, 8
Ws = [torch.randn(H, H) * 0.3 for _ in range(D)]
calls = []


def F(i, X):
    calls.append(i)
    return torch.tanh(X @ Ws[i].T) + 0.1 * i


def native(h):
    x = h
    for i in range(D):
        x = F(i, x[None])[0]
    return x


h0 = torch.randn(H)
xn = native(h0)
fac = lambda n: V.make_method(n, None)  # noqa: E731

# 1. 'nat' body == native, D calls
calls.clear()
r = V4.run_body(V4.parse_body("nat", D), F, h0, D)
assert torch.allclose(r["final"], xn) and r["evals"] == D and calls == list(range(D))
# 2. offset schedule at D0=0 identical to corrop_v3.run_schedule
sp = V.parse_sched("4:2/4:3", D)
a = V.run_schedule(F, h0, D, sp, ["jac"], fac)["jac"]
b = V4.run_schedule_off(F, h0, 0, D, sp, ["jac"], fac)["jac"]
assert torch.allclose(a["final"], b["final"]) and a["evals"] == b["evals"]
# 3. full-depth Jacobi with K >= W is exact; first+tail bodies are exact when the approximate part is exact
r = V4.run_body(V4.parse_body("f7:7^1", D), F, h0, D, factory=fac)
assert torch.allclose(r["final"], xn, atol=1e-6), "first + W=K Jacobi + tail must be exact"
# 4. protected tail executes depths D-L..D-1 sequentially as the last calls
calls.clear()
r = V4.run_body(V4.parse_body("4:1+^3", D), F, h0, D, factory=fac)
assert calls[-3:] == [5, 6, 7], calls
# 5. refresh: last call is F_{D-1}; ^R uses it, ^K keeps the schedule output
calls.clear()
rR = V4.run_body(V4.parse_body("8:2^R", D), F, h0, D, factory=fac)
assert calls[-1] == D - 1 and rR["evals"] == 8 * 2 + 1
rK = V4.run_body(V4.parse_body("8:2^K", D), F, h0, D, factory=fac)
r0 = V4.run_body(V4.parse_body("8:2", D), F, h0, D, factory=fac)
assert torch.allclose(rK["readout"], r0["final"]) and not torch.allclose(rR["final"], r0["final"])
# 6. paths
r = V4.run_body(V4.parse_body("@0,3,7", D), F, h0, D)
assert r["evals"] == 3
# 7. sharing maps
assert V4.share_map("full", D, set(range(D))) == []
m = V4.share_map("last", D, set(range(D)))
assert sorted(d for d, s, _ in m) == list(range(D - 1)) and all(s == D - 1 for _, s, _ in m)
m = V4.share_map("first_last", D, set(range(D)))
assert sorted(d for d, s, _ in m) == list(range(1, D - 1))
m = V4.share_map("first2_last", D, set(range(D)))
assert sorted(d for d, s, _ in m) == list(range(2, D - 1))
m = V4.share_map("first_last", D, {3, 5})  # terminal not executed -> last executed (5); slot 0 never written
assert all(s == 5 for _, s, _ in m) and 0 in [d for d, _, _ in m]
K = torch.randn(2, D, 1, 1, 3, 2)
Vv = K.clone()
V4.apply_share(K, Vv, 0, 1, "l0r1", D, set(range(D)))
assert torch.equal(K[1, 0, 0, :, 1], K[1, D - 1, 0, :, 1]) and not torch.equal(K[0, 0, 0, :, 1], K[0, D - 1, 0, :, 1])
assert V4.kv_banks_stored("first_last", 32, 4) == 8
# 8. warm-seed prefix: same body semantics, only the flag (the runner supplies the seed state)
bw, bc = V4.parse_body("w@4,5,6,7", D), V4.parse_body("@4,5,6,7", D)
assert bw.warm and not bc.warm and bw.path == bc.path and bw.raw == "w@4,5,6,7"
bw = V4.parse_body("wf7:7^1", D)
assert bw.warm and bw.first and bw.tail == 1 and bw.kind == "sched"
assert not V4.parse_body("nat", D).warm
print("ALL PASSED")
