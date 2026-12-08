"""corrop-v4 helpers: item bodies with first-loop protection / protected sequential tail / terminal refresh, offset
schedules (absolute depth seen by depth-dependent operators), and decode-KV sharing maps (last-only, first+last,
first2+last, protected (layer0, loop1) bank).

Item body grammar (D = model depth):
    [w][f]<core>[^L][^R|^K]
  w     : warm seed (Huginn, whose recurrent h0 is a random draw independent of the token): the body starts from the
          row's OWN previously committed final state (previous generated token, same row/policy) instead of s0;
          the first generated position falls back to s0. Causal, no extra F call; the runner owns the state.
  core  : 'nat'            -> sequential native depths (lo..hi-1)
          '@i,j,...'       -> explicit selected-depth path (f / ^L ignored: the path lists every executed depth)
          W:K:S/...[+]     -> v3 sliding schedule (corrop_v3.parse_sched) over depths lo..hi-1
  f     : depth 0 executed once sequentially first (W1,K1 call); the approximate part starts at depth 1
  ^L    : protected tail: depths D-L..D-1 executed sequentially (W1,K1 each) on the corrected predecessor
  ^R    : terminal refresh: after the schedule, re-execute F_{D-1} on the committed x_{D-1} (charged) and use it
  ^K    : KV-only refresh (diagnostic): re-execute F_{D-1} for its KV, keep the schedule output for the readout
Every executed F call writes its own K/V (last-eval commit) when F is a fill-mode closure; nothing is copied from a
reference. Sharing maps are applied AFTER the token is finished and only to generated (decode) positions by default.
"""
from dataclasses import dataclass, field

import torch

from loopfold import corrop_v3 as V

POLICIES = ("full", "last", "first_last", "first2_last", "l0r1")


@dataclass
class Body:
    raw: str
    kind: str                      # nat | path | sched
    first: bool = False
    tail: int = 0
    refresh: str = ""              # '' | 'R' | 'K'
    path: list = field(default_factory=list)
    sp: dict = None
    warm: bool = False


def parse_body(raw: str, D: int) -> Body:
    if raw.startswith("w"):
        b = parse_body(raw[1:], D)
        b.raw, b.warm = raw, True
        return b
    s = raw
    refresh = ""
    if s.endswith("^R") or s.endswith("^K"):
        refresh, s = s[-1], s[:-2]
    tail = 0
    if "^" in s:
        s, t = s.rsplit("^", 1)
        tail = int(t)
    first = False
    if s.startswith("f") and not s.startswith("@"):
        first, s = True, s[1:]
    assert 0 <= tail <= D - (1 if first else 0)
    if s == "nat":
        return Body(raw, "nat", first, tail, refresh)
    if s.startswith("@"):
        p = [int(t) for t in s[1:].split(",") if t]
        assert p == sorted(set(p)) and all(0 <= i < D for i in p), f"bad path {raw}"
        assert not refresh, "refresh is defined for schedules"
        return Body(raw, "path", False, 0, "", path=p)
    sp = V.parse_sched(s, D)
    lo, hi = (1 if first else 0), D - tail
    assert hi > lo, f"empty approximate range in {raw}"
    V.expand_sched(sp, hi - lo)
    assert not (refresh and tail), "refresh only for schedules without a protected tail"
    return Body(raw, "sched", first, tail, refresh, sp=sp)


def executed_depths(b: Body, D: int):
    """depths whose F is executed at least once (for dependency / KV bookkeeping)"""
    if b.kind == "path":
        return list(b.path)
    return list(range(D))


def run_schedule_off(F, h0, D0, D1, sp, names, factory, warm=True):
    """corrop_v3.run_schedule over ABSOLUTE depths D0..D1-1: identical sliding commit / warm start semantics, but every
    window is solved at absolute anchor depth a + D0 (F calls and depth-aware operators both see absolute depth)."""
    anchor = {n: h0 for n in names}
    tail = {n: {} for n in names}
    st = {n: {"rounds": 0, "evals": 0.0, "extra": 0, "commits": [], "seg": []} for n in names}
    for (a, W, K, S) in V.expand_sched(sp, D1 - D0):
        a_abs = a + D0
        meths = [factory(n) for n in names]
        inits = {}
        for n in names:
            X0 = anchor[n][None].repeat(W + 1, 1)
            if warm:
                for jj in range(1, W + 1):
                    if a_abs + jj in tail[n]:
                        X0[jj] = tail[n][a_abs + jj]
            inits[n] = X0
        traj = V.solve_window_v3(F, anchor, W, meths, K, a=a_abs, init=inits)
        for m in meths:
            n = m.name
            X = traj[n][K]
            ex = getattr(m, "extra_calls", 0)
            st[n]["rounds"] += K
            st[n]["evals"] += K * W + ex
            st[n]["extra"] += ex
            st[n]["seg"].append((a_abs, W, K, S))
            for jj in range(1, S + 1):
                st[n]["commits"].append((a_abs + jj, X[jj]))
            anchor[n] = X[S]
            tail[n] = {a_abs + jj: X[jj] for jj in range(S + 1, W + 1)}
    for n in names:
        st[n]["final"] = anchor[n]
    return st


def run_body(b: Body, F, h0, D, method="jac", factory=None, warm=True):
    """-> dict(final, readout_state, rounds, evals, commits). F(i, X[R,H]) -> [R,H]."""
    x = h0
    rounds = ev = 0
    if b.kind == "path":
        x = V.run_path(F, x, b.path)
        return {"final": x, "readout": x, "rounds": len(b.path), "evals": len(b.path)}
    lo, hi = (1 if b.first else 0), D - b.tail
    if b.first:
        x = F(0, x[None])[0]
        rounds += 1
        ev += 1
    out_state = None
    if b.kind == "nat":
        x = V.run_path(F, x, range(lo, hi))
        rounds += hi - lo
        ev += hi - lo
    else:
        st = run_schedule_off(F, x, lo, hi, b.sp, [method], factory, warm=warm)[method]
        x = st["final"]
        rounds += st["rounds"]
        ev += st["evals"]
        if b.refresh:
            xm1 = dict(st["commits"]).get(D - 1)
            if xm1 is None:  # last segment had W=1: its input is the previous anchor
                xm1 = st["commits"][-2][1] if len(st["commits"]) > 1 else h0
            y = F(D - 1, xm1[None])[0]
            rounds += 1
            ev += 1
            if b.refresh == "R":
                x = y
            else:
                out_state = x
    if b.tail:
        x = V.run_path(F, x, range(hi, D))
        rounds += b.tail
        ev += b.tail
    return {"final": x, "readout": x if out_state is None else out_state, "rounds": rounds, "evals": ev}


# ------------------------------------------------------------------------------------------------ KV sharing
def share_map(policy: str, D: int, written):
    """-> list of (dst_slot, src_slot, layer_sel) copies realizing `policy` for one finished token.
    layer_sel None = all layers of the loop bank; int = only that layer index excluded/included as noted.
    src = terminal slot D-1 if it was executed for this token, else the last executed slot (flagged by caller)."""
    if policy == "full" or not written:
        return []
    src = D - 1 if (D - 1) in written else max(written)
    keep = {"last": set(), "first_last": {0}, "first2_last": {0, 1}, "l0r1": set()}[policy]
    keep = {j for j in keep if j in written}
    out = []
    for j in range(D):
        if j == src or j in keep:
            continue
        out.append((j, src, None))
    if policy == "l0r1" and 0 in written and src != 0:
        out = [(j, s, None) for j, s, _ in out if j != 0] + [(0, src, "except_layer0")]
    return out


@torch.no_grad()
def apply_share(Kcore, Vcore, r, t, policy, D, written):
    """Kcore/Vcore [L, D, B, nkv, T, hd]: realize the read mapping of `policy` for position t of row r."""
    for dst, src, sel in share_map(policy, D, written):
        if sel is None:
            Kcore[:, dst, r, :, t] = Kcore[:, src, r, :, t]
            Vcore[:, dst, r, :, t] = Vcore[:, src, r, :, t]
        else:  # keep layer 0 of loop 1, share the rest of loop 1
            Kcore[1:, dst, r, :, t] = Kcore[1:, src, r, :, t]
            Vcore[1:, dst, r, :, t] = Vcore[1:, src, r, :, t]


def kv_banks_stored(policy: str, D: int, L: int):
    """distinct (layer, loop) K/V banks stored per generated token under the policy (memory accounting)."""
    return {"full": L * D, "last": L, "first_last": 2 * L, "first2_last": 3 * L, "l0r1": L + 1}[policy]


# ------------------------------------------------------------------------------------------------ adapter-aware op
ADAPTER = {"Wh": None}


def set_adapter(model, family):
    """Huginn: W_h = adapter.weight[:, :H] (adapter input is cat([h, e]); for fixed e the adapter perturbation of an
    input correction d is EXACTLY W_h d). Other families: None (the Whd feature is then unavailable)."""
    if family == "huginn":
        W = model.transformer.adapter.weight
        ADAPTER["Wh"] = W[:, : W.shape[0]].detach()
    else:
        ADAPTER["Wh"] = None


class WhdOp:
    """A_i(d) = sum_f c[i, mbin(m), f] * feat_f(d),  m = ||d|| / ||x||, feats in {'d', 'Whd', 'Pu'}:
    d, W_h d (exact adapter-linear map of d; one dense matvec), Pu = u (u.d)/(u.u) with u = y - x (observable).
    Linear and odd in d within an m bin; coefficients fitted offline on actual paired (d, T) (per-pair normalized)."""
    name = "whd"
    online = False

    def __init__(self, coef, feats, mcuts, name="whd"):
        self.coef = torch.as_tensor(coef, dtype=torch.float32)  # [D, nm, F]
        self.feats, self.mcuts, self.name = list(feats), list(mcuts), name
        self.matvecs = 0

    def apply(self, i, d, obs):
        x = obs["x"]
        nd = float(d.norm())
        if nd == 0.0:
            return torch.zeros_like(d)
        m = nd / max(float(x.norm()), 1e-30)
        mb = sum(1 for c in self.mcuts if m >= c)
        c = self.coef[min(i, self.coef.shape[0] - 1), mb].to(d)
        out = torch.zeros_like(d)
        for f, cf in zip(self.feats, c):
            if float(cf) == 0.0:
                continue
            if f == "d":
                out = out + cf * d
            elif f == "Whd":
                Wh = ADAPTER["Wh"]
                self.matvecs += 1
                out = out + cf * (d.to(Wh.dtype) @ Wh.T).to(d.dtype)
            elif f == "Pu":
                u = obs["y"] - x
                uu = float(u @ u)
                if uu > 0:
                    out = out + cf * u * (float(u @ d) / uu)
        return out

    def observe(self, i, s, z):
        pass

    def reset(self):
        pass


V.WhdOp = WhdOp  # resolvable by corrop_v3.op_from_spec (profile spec {"cls": "WhdOp", "kwargs": {...}})


def make_method(name, profile=None):
    """'v4:<op>[~mods]' = corrop_v3 grammar on a v4 profile op (e.g. WhdOp); everything else -> corrop_v3.make_method"""
    if name.startswith("v4:"):
        m = V.make_method("v3:" + name[3:], profile)
        m.name = name
        return m
    return V.make_method(name, profile)
