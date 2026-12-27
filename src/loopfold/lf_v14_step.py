"""step length of additive per-lane corrections from held-out documents (used by scripts/lf_v14_fit.py; checked in tests/lf_v14_step_test.py)"""


def lane_step(fo, qd, rel, cap):
    """minimum over q >= 0 of  q fo + q^2 / 2 qd   (fo = E<g, D> first order change of the fitted loss, qd = E<g, D>^2 empirical curvature, rel = mean |D| / |z|), relative size q rel <= cap.
    -> q, predicted change (<= 0).  A lane whose direction does not lower its own held-out loss gets 0; the answer does not depend on the scale of D."""
    if not (qd > 0 and rel > 0 and fo < 0):
        return 0.0, 0.0
    q = min(-fo / qd, cap / rel)
    return q, q * fo + q * q / 2 * qd


def global_step(rel, unit=.02):
    """lf_v13's discarded rule, kept as the negative control of the regression test: one factor for all lanes from the MEAN relative size"""
    return unit / (sum(rel) / len(rel))
