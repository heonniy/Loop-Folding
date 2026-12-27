"""regression test for the lf_v13 defect (one step length for all lanes when the raw sizes differ by orders of magnitude). Pure Python, no GPU.  python tests/lf_v14_step_test.py"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from loopfold.lf_v14_step import global_step, lane_step
import random
R = random.Random(0); lanes = []
for k in range(40):      # true problem of every lane: slope -s, curvature c, size 1 of the ideal step; the raw direction is scaled by 10^-3 .. 10^3 as gradients of early and late lanes are
    s, c, z = R.uniform(.5, 2), R.uniform(.5, 2), 10 ** R.uniform(-3, 3); lanes.append(dict(fo=-s * z, qd=c * z * z, rel=.01 * z, best=-s * s / (2 * c), good=True))
bad = [dict(fo=.3, qd=1., rel=.01, best=0., good=False), dict(fo=-.1, qd=0., rel=.01, best=0., good=False), dict(fo=0., qd=0., rel=0., best=0., good=False)]
val = lambda l, q: q * l["fo"] + q * q / 2 * l["qd"]  # noqa
new = [lane_step(l["fo"], l["qd"], l["rel"], 1.) for l in lanes + bad]
assert all(abs(p - l["best"]) < 1e-9 for (q, p), l in zip(new, lanes)), "own curvature gives the optimum of every lane"
assert all(q == 0 and p == 0 for (q, p) in new[len(lanes):]), "no step without a held-out gain"
for l in lanes[:5]:      # scale invariance of the applied correction
    q1, _ = lane_step(l["fo"], l["qd"], l["rel"], 1.); q2, _ = lane_step(1e4 * l["fo"], 1e8 * l["qd"], 1e4 * l["rel"], 1.); assert abs(q1 - 1e4 * q2) < 1e-9 * q1
q, p = lane_step(-1., .001, 1., .05); assert q == .05 and p < 0, "size limit"
g = global_step([l["rel"] for l in lanes]); tot_new, tot_old = sum(p for _, p in new), sum(val(l, g) for l in lanes); worse = sum(val(l, g) > 0 for l in lanes); weak = sum(val(l, g) > .1 * l["best"] for l in lanes)
assert weak > len(lanes) / 2 and tot_old > .5 * tot_new, (weak, worse, tot_old, tot_new)      # the test sees the old rule as wrong
print("ALL OK", dict(sum_own=round(tot_new, 3), sum_global=round(tot_old, 3), lanes_made_worse=worse, lanes_below_10_percent=weak))
