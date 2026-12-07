"""Category 1-F shared helpers (pure torch / stdlib; no model code).

- restartable per-UID storage: atomic temp->rename record files + completion markers with expected row counts
  and checksums; merge validation (duplicates / missing / corrupt)
- split grouping: union-find over problem / template / cross-dataset near-duplicate groups
- trajectory algebra: predictors (same definitions as C1-B), magnitude-direction decomposition, local span bases,
  seeded directions
All functions are deterministic given their seeds; nothing here reads future truth beyond what callers pass in.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from collections import defaultdict
from typing import Iterable, Optional

import torch

PROTOCOL = "c1f-v1"


# ------------------------------------------------------------------------------------------------ storage
def ukey(uid: str) -> str:
    """filesystem-safe, collision-free key for a uid"""
    return re.sub(r"[^A-Za-z0-9_.-]", "_", uid) + "-" + hashlib.sha256(uid.encode()).hexdigest()[:8]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write(path: str, data: bytes):
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


class UidStore:
    """One directory per (experiment, split, model, shard-independent). Each uid -> rows/<key>.jsonl (+ optional
    vectors/<key>.safetensors) written atomically, then done/<key>.json marker {uid, n_rows, expected_rows, sha256,
    config_hash}. A uid is complete iff its marker exists, checksums match and n_rows == expected_rows.
    Markers are written last, so a crash at any point leaves the uid incomplete and it is recomputed (the partial
    temp file is ignored). Records are never appended to, so duplicate shards cannot interleave rows."""

    def __init__(self, root: str, config_hash: str):
        self.root, self.cfg = root, config_hash
        for d in ("rows", "vectors", "done"):
            os.makedirs(os.path.join(root, d), exist_ok=True)

    def paths(self, uid):
        k = ukey(uid)
        return (os.path.join(self.root, "rows", k + ".jsonl"), os.path.join(self.root, "vectors", k + ".safetensors"),
                os.path.join(self.root, "done", k + ".json"))

    def is_done(self, uid, verify: bool = True) -> bool:
        rp, vp, mp = self.paths(uid)
        if not os.path.exists(mp):
            return False
        try:
            m = json.load(open(mp))
        except (json.JSONDecodeError, OSError):
            return False
        if m.get("config_hash") != self.cfg or m.get("n_rows") != m.get("expected_rows"):
            return False
        if not verify:
            return True
        if not os.path.exists(rp) or sha256_file(rp) != m["sha256"]:
            return False
        if m.get("vec_sha256") and (not os.path.exists(vp) or sha256_file(vp) != m["vec_sha256"]):
            return False
        return True

    def write(self, uid: str, rows: list, expected_rows: int, vectors: Optional[dict] = None, extra: dict = None):
        rp, vp, mp = self.paths(uid)
        data = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows).encode()
        _atomic_write(rp, data)
        vsha = None
        if vectors:
            from safetensors.torch import save_file
            tmp = f"{vp}.tmp.{os.getpid()}"
            save_file({k: v.contiguous().cpu() for k, v in vectors.items()}, tmp)
            os.replace(tmp, vp)
            vsha = sha256_file(vp)
        m = {"uid": uid, "n_rows": len(rows), "expected_rows": int(expected_rows), "sha256": hashlib.sha256(data).hexdigest(),
             "vec_sha256": vsha, "config_hash": self.cfg, "protocol": PROTOCOL, **(extra or {})}
        _atomic_write(mp, json.dumps(m, sort_keys=True).encode())
        return m

    def load_rows(self, uid) -> list:
        rp, _, _ = self.paths(uid)
        return [json.loads(l) for l in open(rp)]

    def validate(self, expected_uids: Iterable[str]) -> dict:
        """merge check: complete / missing / corrupt / unexpected uids"""
        exp = list(expected_uids)
        keys = {ukey(u): u for u in exp}
        rep = {"expected": len(exp), "complete": [], "missing": [], "corrupt": [], "unexpected": [], "rows": 0}
        for u in exp:
            rp, _, mp = self.paths(u)
            if self.is_done(u):
                rep["complete"].append(u)
                rep["rows"] += json.load(open(mp))["n_rows"]
            elif os.path.exists(mp) or os.path.exists(rp):
                rep["corrupt"].append(u)
            else:
                rep["missing"].append(u)
        for f in os.listdir(os.path.join(self.root, "done")):
            if f.endswith(".json") and f[:-5] not in keys:
                rep["unexpected"].append(f[:-5])
        return rep


def config_hash(d: dict) -> str:
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]


# ------------------------------------------------------------------------------------------------ grouping
class UnionFind:
    def __init__(self):
        self.p = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if rb < ra:
                ra, rb = rb, ra
            self.p[rb] = ra


def shingles(text: str, n: int = 5) -> set:
    t = re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()
    t = re.sub(r"\d+", "#", t)  # numbers vary across GSM-Symbolic instances / perturbations
    return {t[i:i + n] for i in range(max(1, len(t) - n + 1))}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / max(1, len(a | b))


def near_duplicate_pairs(texts: dict, thr: float = 0.6, n: int = 5, band_tokens: int = 8):
    """texts {uid: str} -> list of (uid_a, uid_b, jaccard) with jaccard >= thr. Candidate pairs by shared rare
    shingles (inverted index over the band_tokens rarest shingles per item), then exact Jaccard."""
    sh = {u: shingles(t, n) for u, t in texts.items()}
    df = defaultdict(int)
    for s in sh.values():
        for g in s:
            df[g] += 1
    inv = defaultdict(list)
    for u, s in sh.items():
        for g in sorted(s, key=lambda g: (df[g], g))[:band_tokens]:
            inv[g].append(u)
    cand = set()
    for us in inv.values():
        if len(us) > 200:
            continue
        for i in range(len(us)):
            for j in range(i + 1, len(us)):
                cand.add((min(us[i], us[j]), max(us[i], us[j])))
    out = []
    for a, b in sorted(cand):
        jv = jaccard(sh[a], sh[b])
        if jv >= thr:
            out.append((a, b, jv))
    return out


# ------------------------------------------------------------------------------------------------ algebra
def nrm(x: torch.Tensor) -> torch.Tensor:
    return x.float().norm(dim=-1)


def predictors(Hs: torch.Tensor, a: int, k: int) -> dict:
    """Exact-history extrapolations of h_{a+k} from h_0..h_a (identical definitions to C1-B c1_probe.predictors).
    Only Hs[:a+1] is read (no future leakage; tested)."""
    Hs = Hs[: a + 1]
    h = Hs[a]
    out = {"const": h}
    if a >= 1:
        d1 = Hs[a] - Hs[a - 1]
        out["linear"] = h + k * d1
    if a >= 2:
        d2 = Hs[a - 1] - Hs[a - 2]
        out["mean2"] = h + k * 0.5 * (d1 + d2)
        out["second"] = h + k * d1 + 0.5 * k * (k + 1) * (d1 - d2)
        rho = float(nrm(d1) / nrm(d2).clamp_min(1e-30))
        rho = min(rho, 1.0)
        out["geom"] = h + d1 * sum(rho ** j for j in range(1, k + 1))
    if a >= 4:
        out["mean4"] = h + k * (Hs[a] - Hs[a - 4]) / 4
    return out


def mag_dir(v: torch.Tensor, eps: float = 1e-30):
    m = nrm(v)
    return m, v / m.clamp_min(eps).unsqueeze(-1)


def decomposition_identity(dhat: torch.Tensor, d: torch.Tensor) -> float:
    """| ||dhat-d||^2 - (m^2 + mhat^2 - 2 m mhat cos) | / ||d||^2  (should be ~fp eps)"""
    m, mh = nrm(d), nrm(dhat)
    cos = torch.nn.functional.cosine_similarity(dhat.float(), d.float(), dim=-1)
    lhs = nrm(dhat - d) ** 2
    rhs = m ** 2 + mh ** 2 - 2 * m * mh * cos
    return float((lhs - rhs).abs() / (m ** 2).clamp_min(1e-30))


def decomposition_identity_scaled(dhat: torch.Tensor, d: torch.Tensor) -> float:
    """same residual normalized by (||d||^2 + ||dhat||^2): the fp32 cancellation floor of the identity when
    ||dhat|| >> ||d|| (e.g. long-horizon second-order extrapolation) is ~eps*(1 + mag_ratio^2) relative to ||d||^2"""
    m, mh = nrm(d), nrm(dhat)
    cos = torch.nn.functional.cosine_similarity(dhat.float(), d.float(), dim=-1)
    lhs = nrm(dhat - d) ** 2
    rhs = m ** 2 + mh ** 2 - 2 * m * mh * cos
    return float((lhs - rhs).abs() / (m ** 2 + mh ** 2).clamp_min(1e-30))


def span_basis(vectors: torch.Tensor, tol: float = 1e-6) -> Optional[torch.Tensor]:
    """orthonormal basis [r,H] of span(vectors [n,H]) via SVD (rank by relative singular threshold)"""
    if vectors.shape[0] == 0:
        return None
    U, S, Vh = torch.linalg.svd(vectors.double(), full_matrices=False)
    r = int((S > tol * S[0]).sum()) if S.numel() and S[0] > 0 else 0
    return Vh[:r].to(vectors.dtype) if r else None


def span_energy(v: torch.Tensor, Q: Optional[torch.Tensor]) -> torch.Tensor:
    """||Proj_Q v||^2 / ||v||^2 for rows of v; Q orthonormal rows"""
    if Q is None:
        return torch.zeros(v.shape[:-1], device=v.device)
    p = (v.double() @ Q.double().T)
    return (p.pow(2).sum(-1) / v.double().pow(2).sum(-1).clamp_min(1e-300)).float()


def rand_unit(n: int, H: int, seed: int, device="cpu", dtype=torch.float32) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(int(seed) & 0x7FFFFFFFFFFFFFFF)
    v = torch.randn(n, H, generator=g, dtype=torch.float64)
    return (v / v.norm(dim=-1, keepdim=True)).to(device=device, dtype=dtype)


def rand_in_span(Q: torch.Tensor, seed: int) -> torch.Tensor:
    """unit vector uniformly random inside span(Q) (Q orthonormal rows)"""
    c = rand_unit(1, Q.shape[0], seed, device=Q.device, dtype=torch.float64)[0]
    v = c @ Q.double()
    return (v / v.norm()).to(Q.dtype)


def rand_orth_to(Q: Optional[torch.Tensor], H: int, seed: int, device, dtype=torch.float32) -> torch.Tensor:
    v = rand_unit(1, H, seed, device=device, dtype=torch.float64)[0]
    if Q is not None:
        Qd = Q.double()
        v = v - (v @ Qd.T) @ Qd
    return (v / v.norm()).to(dtype)


def ess_quantiles(x, qs=(0.1, 0.5, 0.9, 0.95, 0.99)):
    t = torch.as_tensor(x, dtype=torch.float64)
    t = t[torch.isfinite(t)]
    if t.numel() == 0:
        return {f"p{int(q * 100)}": None for q in qs}
    return {f"p{int(q * 100)}": float(torch.quantile(t, q)) for q in qs}
