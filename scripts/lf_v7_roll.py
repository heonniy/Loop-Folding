"""lf_v7 teacher-forced rollouts (E1 sliding, E2 oracles). Every arm branches from the SAME native full-depth prefill and then
follows its own history (@own), the native history (@nat) or another arm's history (@fork:<arm>, no write).

Per document batch one npz: kl, nll, agree [A,b,n]; hid [A,b,n,D+1] committed-state error vs native; perr [A,b,n,D+1] error of
the predicted lane inputs vs native (nan if not predicted); cerr / ccos [A,b,n,D] corrector operator error (diag arms);
bad [A,b,n] direction undefined; nat_nll [b,n]. trace_<hash>.json: the actual calls, lanes and input sources of one token.
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from loopfold.registry import MODELS  # noqa: E402
from loopfold.data import stable_int  # noqa: E402
from loopfold.c1f import config_hash  # noqa: E402
from loopfold import corrop_v3 as V, policy_v1_docs as PD, lf_v2_kv as LK  # noqa: E402
from loopfold.lf_v4_engine import PhysEngine4  # noqa: E402
from loopfold.lf_v7_rig import Arm7, Rig7, arm_id  # noqa: E402
from loopfold.engine import Engine, load_native  # noqa: E402

RAW = os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw"))


def file_sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]


def load_prior(model, fam):
    """frozen corrop-v3 operator (calibrated coefficients, never refitted here)"""
    p = f"{RAW}/corrop/v3/profiles/{model}_a.pt"
    r = (LK.load_ret if fam == "ouro" else LK.load_lin)(p)
    cv = lambda t: (torch.as_tensor(t[0]).cuda().float(), t[1].cuda().float())  # noqa: E731
    return {"anchors": {k: cv(v) for k, v in r["anchors"].items()}, "fallback": cv(r["fallback"])}, file_sha(p)


def setup(model_key, dtype):
    spec = MODELS[model_key]
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    m, tok = load_native(spec, depth=spec.d_ref, dtype=torch.float32 if dtype == "fp32" else torch.bfloat16)
    m.requires_grad_(False)
    V.set_norm(m.model.norm.weight.float() if spec.family == "ouro" else
               (m.transformer.core_block[-1].norm_4.weight.float() if spec.family == "huginn" else None))
    return spec, m, tok


def get_docs(tok, panel, role, n, skip, fam, P, N, split="lf_v7"):
    S = json.load(open(f"{ROOT}/configs/{split}/splits/docs.json"))
    us = S["roles"]["nat" if panel == "nat" else "gsm"][role][skip:skip + n]
    out = []
    for u in us:
        p, t, _ = PD.doc_ids(tok, u, panel, fam, P=P, N=N + 1)
        if len(t) >= 9:
            out.append((u, p, t))
    return out, S["roles_sha256"][:16]


def copy_prefix(E, N, rows, L):
    """native banks of all rows, positions < L, into the physical engine (identity map)"""
    for x, y in ((E.Kpre, N.Kpre), (E.Vpre, N.Vpre), (E.Kpost, N.Kpost), (E.Vpost, N.Vpost)):
        x[..., :L, :] = y[..., rows, :, :L, :]
    E.Kb[..., :L, :] = N.Kcore[:, :, rows, :, :L]
    E.Vb[..., :L, :] = N.Vcore[:, :, rows, :, :L]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--panel", required=True, choices=["nat", "sol"])
    ap.add_argument("--role", default="dev")
    ap.add_argument("--n_docs", type=int, default=16)
    ap.add_argument("--skip_docs", type=int, default=0)
    ap.add_argument("--P", type=int, default=256)
    ap.add_argument("--N", type=int, default=128)
    ap.add_argument("--arms", required=True)
    ap.add_argument("--bd", type=int, default=16)
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"])
    ap.add_argument("--impl", default="triton")
    ap.add_argument("--split", default="lf_v7")
    ap.add_argument("--exp", default="e1")
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    D = MODELS[a.model].d_ref
    arms = [Arm7(s, D) for s in a.arms.split(";") if s]
    names = [x.name for x in arms]
    assert len(set(names)) == len(names)
    for x in arms:
        assert x.base is None or (x.base in names and arms[names.index(x.base)].hist == "own"), x.raw
    spec, model, tok = setup(a.model, a.dtype)
    fam = spec.family
    impl = a.impl if a.dtype == "bf16" else "fused"
    ret, psha = load_prior(a.model, fam) if any(x.cs.prior for x in arms) else (None, None)
    docs, split_sha = get_docs(tok, a.panel, a.role, a.n_docs, a.skip_docs, fam, a.P, a.N, a.split)
    cfg = dict(vars(a), impl=impl, protocol="lf-v7-roll", revision=spec.revision, split_sha=split_sha, profile_sha=psha,
               segs={x.name: x.segs for x in arms}, arm_ids={x.name: arm_id(x, impl, a.dtype) for x in arms}, code_sha=file_sha(f"{ROOT}/src/loopfold/lf_v7_rig.py"),
               roll_sha=file_sha(os.path.abspath(__file__)))
    H_ = config_hash(cfg)
    OUT = f"{RAW}/lf_v7/{a.exp}/{a.model}/{a.panel}_{a.role}/{a.tag}"
    os.makedirs(OUT, exist_ok=True)
    json.dump(cfg, open(f"{OUT}/config_{H_}.json", "w"), indent=1, sort_keys=True)
    docs.sort(key=lambda r: len(r[2]))
    A = len(arms)
    t_all, trace = time.time(), {}
    for bi, i0 in enumerate(range(0, len(docs), a.bd)):
        batch = docs[i0:i0 + a.bd]
        fn = f"{OUT}/b{a.skip_docs:03d}_{bi:03d}_{H_}.npz"
        if os.path.exists(fn):
            continue
        t0, b = time.time(), len(batch)
        n = max(len(t) for _, _, t in batch) - 1
        T = max(len(p) for _, p, _ in batch) + n + 3
        N = Engine(spec, model, B=b, T=T, D=D)
        for q in (N.Kpre, N.Vpre, N.Kcore, N.Vcore, N.Kpost, N.Vpost):
            q.zero_()
        plen = torch.tensor([len(p) for _, p, _ in batch], device="cuda")
        tgt, val = torch.zeros(b, n + 1, dtype=torch.long), torch.zeros(b, n, dtype=torch.bool)
        with torch.no_grad():
            pf = []
            for d, (u, p, t) in enumerate(batch):
                tgt[d, :len(t)] = torch.tensor(t)
                val[d, :len(t) - 1] = True
                N.set_s0(d, stable_int(f"pv1seed|{u}") % (2 ** 31))
                pf.append(N.prefill(d, torch.tensor(p), depth=D, capture_pos=[len(p) - 1])["states"][-1, 0].float())
            tgt, val = tgt.cuda(), val.cuda()
            mk = lambda: PhysEngine4(spec, model, B=b, T=T, D=D, bank_map=list(range(D)), impl=impl)  # noqa: E731
            eng = {}
            for x in arms:
                key = x.name if x.hist == "own" else ("@nat" if x.hist == "nat" else x.base)
                if key not in eng:
                    eng[key] = mk()
                    copy_prefix(eng[key], N, slice(0, b), int(plen.max()))
                    if fam == "huginn":
                        eng[key].s0.copy_(N.s0)
            rigs = []
            for x in arms:
                r = Rig7(eng[x.name if x.hist == "own" else ("@nat" if x.hist == "nat" else x.base)], x, ret)
                r.prevf = torch.stack(pf)
                rigs.append(r)
            order = sorted(range(A), key=lambda i: arms[i].hist == "own")  # forks first: the owner writes last
            R = {k: torch.zeros(A, b, n, device="cuda") for k in ("kl", "nll", "agree", "bad")}
            R["hid"] = torch.zeros(A, b, n, D + 1, device="cuda")
            R["perr"] = torch.full((A, b, n, D + 1), float("nan"), device="cuda")
            if any(x.diag for x in arms):
                R["cerr"] = torch.full((A, b, n, D), float("nan"), device="cuda")
                R["ccos"] = torch.full((A, b, n, D), float("nan"), device="cuda")
            nat_nll = torch.zeros(b, n, device="cuda")
            for k in range(n):
                pos = plen + k
                kmax = int(pos.max()) + 1
                ids, nxt = tgt[:, k], tgt[:, k + 1]
                lgn, hn = N.decode(ids, capture=True)
                hn = hn.float()
                lpn = torch.log_softmax(lgn, -1)
                nat_nll[:, k] = -lpn.gather(-1, nxt[:, None])[:, 0]
                hnn = hn.norm(dim=-1).clamp_min(1e-30)
                for i in order:
                    x, rig = arms[i], rigs[i]
                    E = rig.E
                    if k == 0 and bi == 0:
                        rig.trace = []
                    nf, nl = rig.nF, rig.lane_evals
                    h0, e, c = rig.begin(ids, pos, kmax)
                    res = rig.run7(h0, e, pos, kmax)
                    assert rig.nF - nf == x.rounds and rig.lane_evals - nl == x.lanes, "call count differs from the schedule"
                    lp = torch.log_softmax(rig.readout(res["final"], c), -1)
                    R["kl"][i, :, k] = (lpn.exp() * (lpn - lp)).sum(-1)
                    R["nll"][i, :, k] = -lp.gather(-1, nxt[:, None])[:, 0]
                    R["agree"][i, :, k] = (lp.argmax(-1) == lpn.argmax(-1)).float()
                    R["hid"][i, :, k] = ((res["xc"] - hn).norm(dim=-1) / hnn).T
                    for j, p in res["pin"].items():
                        R["perr"][i, :, k, j] = (p - hn[j]).norm(dim=-1) / hnn[j]
                    for j, er, co in rig.cerr:
                        R["cerr"][i, :, k, j], R["ccos"][i, :, k, j] = er, co
                    for bd in rig.bad.values():
                        R["bad"][i, :, k] += bd.float()
                    if rig.trace is not None:
                        trace[x.name] = {"online": x.online, "F_calls": x.rounds, "lane_evals": x.lanes, "oracle_calls": rig.nF_oracle, "rounds": rig.trace}
                        rig.trace = None
                    if x.hist == "own":
                        E.commit(pos=pos)
                if "@nat" in eng:
                    E, ar = eng["@nat"], torch.arange(b, device="cuda")
                    E.Kb[:, :, ar, :, pos] = N.Kcore[:, :, ar, :, pos]
                    E.Vb[:, :, ar, :, pos] = N.Vcore[:, :, ar, :, pos]
                    E.Kpost[:, ar, :, pos] = N.Kpost[:, ar, :, pos]
                    E.Vpost[:, ar, :, pos] = N.Vpost[:, ar, :, pos]
                    for i in range(A):
                        if arms[i].hist == "nat" and arms[i].mix is not None:
                            rigs[i].prevf = hn[-1]
        out = {k: v.float().cpu().numpy() for k, v in R.items()}
        for q in ("hid", "perr", "cerr", "ccos"):
            if q in out:
                out[q] = np.clip(out[q], -6e4, 6e4).astype(np.float16)
        v_ = val.cpu().numpy()
        out.update(nat_nll=nat_nll.cpu().numpy(), valid=v_, uids=np.array([u for u, _, _ in batch]), arms=np.array(names), sec=time.time() - t0)
        assert np.isfinite(out["nat_nll"][v_]).all()
        np.savez_compressed(fn + ".tmp.npz", **out)
        os.replace(fn + ".tmp.npz", fn)
        print(f"[b{bi}] b={b} n={n} {time.time() - t0:.0f}s mem={torch.cuda.max_memory_allocated() / 1e9:.0f}G " +
              " ".join(f"{x}:{out['kl'][i][v_].mean():.2e}/{(out['nll'][i] - out['nat_nll'])[v_].mean():+.1e}" for i, x in enumerate(names)), flush=True)
        for E in eng.values():
            E.close()
        del N, eng, rigs, E
        torch.cuda.empty_cache()
    json.dump(trace, open(f"{OUT}/trace_{H_}.json", "w"), indent=1)
    json.dump({"sec": time.time() - t_all, "docs": len(docs)}, open(f"{OUT}/done_{H_}.json", "w"))
    print("ALLDONE", round(time.time() - t_all), flush=True)


if __name__ == "__main__":
    main()
