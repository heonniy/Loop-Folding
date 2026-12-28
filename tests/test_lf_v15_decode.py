"""lf_v15 decode loop on a real checkpoint: future positions, graph against eager, K and V separately, stop tokens, slot reuse, order of the batch, call counts.
LF_TEST_MODEL=ouro14t|ouro26t|dory|huginn  python -m pytest tests/test_lf_v15_decode.py"""
import os
import pytest
import torch

M = os.environ.get("LF_TEST_MODEL", "ouro14t")
SEQ, FOLD = dict(ouro14t=("p013", "v013a"), ouro26t=("p013", "v013a"), dory=("p03", "v03a"), huginn=("mix13", "w3"))[M]
if os.environ.get("LF_TEST_PAIR"): SEQ, FOLD = os.environ["LF_TEST_PAIR"].split(":")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
N = 48


@pytest.fixture(scope="module")
def W():
    from lf_v7_roll import setup
    from lf_v15_gen import arms, items
    spec, m, tok = setup(M, "bf16"); J = items(tok, spec.family, "mathdev", "dev_a", 4, "0/1"); torch.set_grad_enabled(False); yield spec, m, arms(M), J; torch.set_grad_enabled(True)


def mk(W, nm, B, stops=()):
    from loopfold.lf_v15_engine import Eng15
    from loopfold.lf_v15_fold import Arm15, Dec15
    spec, m, C, J = W; arm = Arm15(nm, C[nm], M, spec.d_ref); E = Eng15(spec, m, B=B, T=max(len(p) for _, p in J) + 160, D=spec.d_ref, bank_map=arm.banks(spec.d_ref)); d = Dec15(E, arm)
    if stops: d.stops(list(stops))
    return E, d


def lag(W, nm):
    from loopfold.lf_v15_fold import Arm15
    return max(1, Arm15(nm, W[2][nm], M, W[0].d_ref).lag)


def forced(W, nm, B, ids, t, row=0, spoil=False):
    """logits along the given tokens, and the banks at the end"""
    E, d = mk(W, nm, B); L = len(ids); o = []
    for b in range(B): d.begin(b, ids if b == row else W[3][(b + 1) % len(W[3])][1], 10 ** 6)
    d.act.fill_(True); d.fin.zero_(); d.tok.fill_(t[0])
    for k in range(len(t) - 1):
        if spoil: E.Kb[:, :, :, :, L + k + 1:] = 77.; E.Vb[:, :, :, :, L + k + 1:] = -55.
        d.force = torch.full((B,), t[k + 1], device="cuda"); d.step(); o.append(d.lg[row].float().clone())
    K, V = (x[:, :, row, :, :L + len(t) - 2].float().clone() for x in (E.Kb, E.Vb)); E.close(); return torch.stack(o), K, V


@pytest.fixture(scope="module")
def T0(W):
    """greedy tokens of the sequential path"""
    E, d = mk(W, SEQ, 1); p = W[3][0][1]; d.begin(0, p, N + 8); [d.step() for _ in range(N)]; t = d.out[0, len(p):len(p) + N].tolist(); E.close(); return p, t


@pytest.mark.parametrize("nm", [SEQ, FOLD])
def test_future_positions_are_not_read(W, T0, nm):
    a, b = forced(W, nm, 1, *T0), forced(W, nm, 1, *T0, spoil=True); assert torch.isfinite(a[0]).all() and torch.equal(a[0], b[0])
    k = a[1].shape[3] - lag(W, nm) + 1; assert all(torch.equal(x[:, :, :, :k], y[:, :, :, :k]) for x, y in zip(a[1:], b[1:]))     # later positions of a one-call fold are still open


@pytest.mark.parametrize("nm", [SEQ, FOLD])
def test_graph_equals_eager_over_many_tokens(W, nm):
    r = []
    for g in (False, True):
        E, d = mk(W, nm, 2)
        for b in range(2): d.begin(b, W[3][b][1], 10 ** 6)
        G = d.capture() if g else None
        for b in range(2): d.begin(b, W[3][b][1], 10 ** 6)
        [G.replay() if g else d.step() for _ in range(N)]; torch.cuda.synchronize(); r.append([x.clone() for x in (d.out, d.pos, d.miss, d.steps, E.Kb, E.Vb)]); E.close()
    n = int(r[0][1].min()); assert n > W[0].d_ref and torch.equal(r[0][1], r[1][1]) and torch.equal(r[0][2], r[1][2])
    for b in range(2):
        e = int(r[0][1][b]); assert torch.equal(r[0][0][b, :e], r[1][0][b, :e]); assert all(torch.equal(r[0][i][:, :, b, :, :e], r[1][i][:, :, b, :, :e]) for i in (4, 5))


def test_k_and_v_history(W, T0):
    """K and V of the whole history, each on its own. A verified fold must stay within the noise that the batch size alone makes; the last position is still open"""
    LAG = lag(W, FOLD); r = SEQ if M != "huginn" else FOLD; a, n, f = forced(W, r, 1, *T0), forced(W, r, 4, *T0), forced(W, FOLD, 1, *T0);   # Huginn's fold follows no sequential path: batch size only
    e = lambda x, y: float((x - y).norm() / y.norm())  # noqa: E731
    for i, nm in ((1, "K"), (2, "V")):
        k = a[i].shape[3] - LAG; z = [x[i][:, :, :, :k] for x in (a, n, f)]; print(M, nm, "batch-size noise", e(z[1], z[0]), FOLD, e(z[2], z[0]))
        if M != "huginn": assert e(z[2], z[0]) < 2 * e(z[1], z[0]) + 1e-3


@pytest.mark.parametrize("nm", [SEQ, FOLD])
def test_stop_token_and_slot_reuse(W, nm):
    from lf_v15_gen import run
    J, ctx = W[3], 1 << 12; E, d = mk(W, nm, 1); d.begin(0, J[0][1], 64); G = d.capture(); free = {r["uid"]: r["tokens"] for r in run(E, d, G, J, 40, ctx)[0]}; back = {r["uid"]: r["tokens"] for r in run(E, d, G, J[::-1], 40, ctx)[0]}; E.close()
    assert free == back and all(len(t) == 40 for t in free.values())          # a used slot leaves nothing behind
    t = free[J[0][0]]; s = t[17]; E, d = mk(W, nm, 1, [s]); d.begin(0, J[0][1], 64); G = d.capture(); r = run(E, d, G, J[:1], 40, ctx)[0][0]; E.close()
    assert r["reason"] == "stop" and r["tokens"] == t[:t.index(s) + 1]          # ends with the first stop token, nothing after it


def test_row_of_the_batch(W, T0):
    """the row and the neighbours of a request change its logits by no more than rounding"""
    a, b, c = (forced(W, FOLD, 3, *T0, row=r)[0] for r in (0, 1, 2)); s = forced(W, SEQ, 1, *T0)[0]; q = forced(W, SEQ, 3, *T0)[0]; ix = s.topk(20, -1).indices; e = lambda x, y: float((x - y).gather(1, ix).abs().median())  # noqa: E731
    print(M, "row 0/1", e(a, b), "row 0/2", e(a, c), "sequential, batch of 3 against 1", e(q, s)); assert max(e(a, b), e(a, c)) < 2 * e(q, s) + .02


def test_wrong_schedule_is_refused(W):
    E, d = mk(W, FOLD, 1); d.begin(0, W[3][0][1], 64); d.a.lanes += 1
    with pytest.raises(AssertionError, match="backbone calls"): d.capture()
    E.close()
