"""lf_v14 teacher-forced rollouts on lf_v14_rig (docs/LF_V13_RECOVERY_AWARE_CORRECTOR.md); lf_v12_roll with the lf_v14 arms, coefficient hashes and, per predicted depth,
the applied input change |p - anchor| / |anchor| (pchg). Same protocol, documents and metrics as lf_v8_roll; every arm branches from the native prefill, then follows @own, @nat (one-token intervention under the common
native history) or @fork:<arm> (one-token intervention under that arm's history; nothing is written).
--diag: per lane (static table in config) errors against the sequential run under the arm's own history, and applied vs exact response.
Backbone calls, lanes and partial attention / MLP / projection evaluations are counted inside the engine. st_* = per token diagnostics of the
predictor (nan where undefined), use = share of two-point corrections with a valid observed direction, mem = allocator state after each batch.
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lf_v7_roll import ROOT, RAW, MODELS, Engine, config_hash, copy_prefix, file_sha, get_docs, load_prior, setup, stable_int  # noqa: E402
from loopfold import lf_v7_rig, lf_v8_rig, lf_v9_engine, lf_v9_rig, lf_v10_rig, lf_v11_rig, lf_v12_rig, lf_v13_rig, lf_v14_rig, lf_v14_docs  # noqa: E402
from loopfold.lf_v10_rig import Eng10 as Eng9  # noqa: E402
from loopfold.lf_v14_rig import ALLOW, Arm14, Rig14, arm_id14  # noqa: E402

ST = ("pres1", "plen", "psim", "cos_h2", "rat_h2", "cos_y3", "rat_y3", "pagr", "pfr", "kfr")
LOG = ("xerr", "yerr", "zerr", "pres", "pcos", "prat", "ierr", "rerr", "tcos", "trat", "tgain", "dcos")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=ALLOW)
    ap.add_argument("--panel", required=True, choices=["nat", "sol"])
    ap.add_argument("--role", default="dev")
    ap.add_argument("--n_docs", type=int, default=16)
    ap.add_argument("--skip_docs", type=int, default=0)
    ap.add_argument("--P", type=int, default=256)
    ap.add_argument("--N", type=int, default=256)
    ap.add_argument("--arms", required=True)
    ap.add_argument("--bd", type=int, default=16)
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"])
    ap.add_argument("--impl", default="triton")
    ap.add_argument("--split", default="lf_v14")
    ap.add_argument("--exp", default="p")
    ap.add_argument("--diag", action="store_true")
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    D = MODELS[a.model].d_ref
    arms = [Arm14(s, D, a.model) for s in a.arms.split(";") if s]
    names = [x.name for x in arms]
    assert len(set(names)) == len(names)
    for x in arms:
        assert x.base is None or (x.base in names and arms[names.index(x.base)].hist == "own"), x.raw
    spec, model, tok = setup(a.model, a.dtype)
    fam = spec.family
    impl = a.impl if a.dtype == "bf16" else "fused"
    ret, psha = load_prior(a.model, fam) if any(x.cs.prior for x in arms) else (None, None)
    lf_v14_docs.install()
    docs, split_sha = get_docs(tok, a.panel, a.role, a.n_docs, a.skip_docs, fam, a.P, a.N, a.split)
    cfg = dict(vars(a), impl=impl, protocol="lf-v14-roll", revision=spec.revision, split_sha=split_sha, profile_sha=psha,
               segs={x.name: x.segs for x in arms}, table={x.name: x.table for x in arms}, stale={x.name: x.stale for x in arms}, arm_ids={x.name: arm_id14(x, impl, a.dtype) for x in arms}, code_sha=[file_sha(m.__file__) for m in (lf_v7_rig, lf_v8_rig, lf_v9_engine, lf_v9_rig, lf_v10_rig, lf_v11_rig, lf_v12_rig, lf_v13_rig, lf_v14_rig)], coef={x.name: x.csha for x in arms},
               roll_sha=file_sha(os.path.abspath(__file__)))
    H_ = config_hash(cfg)
    OUT = f"{RAW}/lf_v14/{a.exp}/{a.model}/{a.panel}_{a.role}/{a.tag}"
    os.makedirs(OUT, exist_ok=True)
    json.dump(cfg, open(f"{OUT}/config_{H_}.json", "w"), indent=1, sort_keys=True)
    docs.sort(key=lambda r: len(r[2]))
    A = len(arms)
    t_all, trace, memlog = time.time(), {}, []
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
                pf.append(N.prefill(d, torch.tensor(p), depth=D, capture_pos=[len(p) - 1])["states"][:, 0].float())
            tgt, val = tgt.cuda(), val.cuda()
            mk = lambda: Eng9(spec, model, B=b, T=T, D=D, bank_map=list(range(D)), impl=impl)  # noqa: E731
            eng = {}
            for x in arms:
                key = x.name if x.hist == "own" else ("@nat" if x.hist == "nat" else x.base)
                if key not in eng:
                    eng[key] = mk()
                    copy_prefix(eng[key], N, slice(0, b), int(plen.max()))
                    if fam == "huginn":
                        eng[key].s0.copy_(N.s0)
            rigs, mems = [], {}
            owner_need = {x.base for x in arms if x.base}
            for x in arms:
                key = x.name if x.hist == "own" else ("@nat" if x.hist == "nat" else x.base)
                r = Rig14(eng[key], x, ret, mem=mems.setdefault(key, torch.stack(pf, 1)))   # [D+1,b,H] states of the previous token
                r.own_mem, r.diag = x.hist == "own", a.diag
                rigs.append(r)
            order = sorted(range(A), key=lambda i: arms[i].hist == "own")  # forks first: the owner writes last
            R = {k: torch.zeros(A, b, n, device="cuda") for k in ("kl", "nll", "agree", "bad")}
            R["hid"] = torch.zeros(A, b, n, D + 1, device="cuda")
            if a.diag:
                LN = max(x.lanes for x in arms)
                R.update({q: torch.full((A, b, n, LN), float("nan"), device="cuda") for q in LOG})
            R["pchg"] = torch.zeros(A, b, n, D + 1, device="cuda")
            R["perr"] = torch.full((A, b, n, D + 1), float("nan"), device="cuda")
            if any(x.diag for x in arms):
                R["cerr"] = torch.full((A, b, n, D), float("nan"), device="cuda")
                R["ccos"] = torch.full((A, b, n, D), float("nan"), device="cuda")
            IV = [i for i, x in enumerate(arms) if "iv" in x.y3]      # one-place interventions: injected size, size of the change of the last state, KL(owner || fork)
            if IV:
                R.update({q: torch.full((A, b, n), float("nan"), device="cuda") for q in ("i_in", "i_out", "i_kl")})
                nm_ = {x.name: i for i, x in enumerate(arms)}
            nat_nll = torch.zeros(b, n, device="cuda")
            R.update({"st_" + q: torch.full((A, b, n), float("nan"), device="cuda") for q in ST})
            R["use"] = torch.full((A, b, n), float("nan"), device="cuda")
            for k in range(n):
                pos = plen + k
                kmax = int(pos.max()) + 1
                ids, nxt = tgt[:, k], tgt[:, k + 1]
                lgn, hn = N.decode(ids, capture=True)
                hn = hn.float()
                lpn = torch.log_softmax(lgn, -1)
                nat_nll[:, k] = -lpn.gather(-1, nxt[:, None])[:, 0]
                hnn = hn.norm(dim=-1).clamp_min(1e-30)
                fin = {}
                for i in order:
                    x, rig = arms[i], rigs[i]
                    rig.hn_ = hn                                       # read by oracle interventions only
                    E = rig.E
                    if k == 0 and bi == 0:
                        rig.trace = []
                    nf, nl, no, part = E.calls, E.lane_n, rig.nF_oracle, (E.n_att, E.n_mlp, E.n_proj)
                    h0, e, c = rig.begin(ids, pos, kmax)
                    res = rig.run9(h0, e, pos, kmax)
                    extra = rig.nF_oracle - no
                    assert E.calls - nf - extra == x.rounds and (extra or E.lane_n - nl == x.lanes), "backbone calls differ from the schedule"
                    assert not x.online or a.diag or extra == 0, "an online arm used extra backbone calls"
                    if x.hist == "own" and x.name in owner_need and not x.need_mem:
                        rig.mem.copy_(res["xc"])
                    lp = torch.log_softmax(rig.readout(res["final"], c), -1)
                    if IV and (i in IV or x.name in owner_need):
                        fin[i] = (res["final"].float(), lp)
                        if i in IV:
                            R["i_in"][i, :, k] = rig.inj
                    R["kl"][i, :, k] = (lpn.exp() * (lpn - lp)).sum(-1)
                    R["nll"][i, :, k] = -lp.gather(-1, nxt[:, None])[:, 0]
                    R["agree"][i, :, k] = (lp.argmax(-1) == lpn.argmax(-1)).float()
                    R["hid"][i, :, k] = ((res["xc"] - hn).norm(dim=-1) / hnn).T
                    for j, p in res["pin"].items():
                        R["perr"][i, :, k, j] = (p - hn[j]).norm(dim=-1) / hnn[j]
                        if j in rig.anc:
                            R["pchg"][i, :, k, j] = (p - rig.anc[j]).norm(dim=-1) / rig.anc[j].norm(dim=-1)
                    for j, er, co in rig.cerr:
                        R["cerr"][i, :, k, j], R["ccos"][i, :, k, j] = er, co
                    for ln, q in rig.lane_log.items():
                        for w, z in q.items():
                            R[w][i, :, k, ln] = z
                    for q, z in rig.stat.items():
                        R["st_" + q][i, :, k] = z
                    if rig.used:
                        R["use"][i, :, k] = torch.stack(list(rig.used.values())).float().mean(0)
                    for bd in rig.bad.values():
                        R["bad"][i, :, k] += bd.float()
                    if rig.trace is not None:
                        trace[x.name] = {"online": x.online, "F_calls": x.rounds, "lane_evals": x.lanes, "oracle_calls": extra, "kv_projected_depths": rig.nK, "partial_attention_mlp_projection": [v - w for v, w in zip((E.n_att, E.n_mlp, E.n_proj), part)], "rounds": rig.trace}
                        rig.trace = None
                    if x.hist == "own":
                        E.commit(pos=pos)
                for i in IV:
                    (f0, l0), (f1, l1) = fin[nm_[arms[i].base]], fin[i]
                    R["i_out"][i, :, k], R["i_kl"][i, :, k] = (f1 - f0).norm(dim=-1) / f0.norm(dim=-1), (l0.exp() * (l0 - l1)).sum(-1)
                if "@nat" in eng:
                    E, ar = eng["@nat"], torch.arange(b, device="cuda")
                    E.Kb[:, :, ar, :, pos] = N.Kcore[:, :, ar, :, pos]
                    E.Vb[:, :, ar, :, pos] = N.Vcore[:, :, ar, :, pos]
                    E.Kpost[:, ar, :, pos] = N.Kpost[:, ar, :, pos]
                    E.Vpost[:, ar, :, pos] = N.Vpost[:, ar, :, pos]
                    mems["@nat"].copy_(hn)
        out = {k: v.float().cpu().numpy() for k, v in R.items()}
        for q in ("hid", "perr", "pchg", "cerr", "ccos") + LOG:
            if q in out:
                out[q] = np.clip(out[q], -6e4, 6e4).astype(np.float16)
        v_ = val.cpu().numpy()
        out.update(nat_nll=nat_nll.cpu().numpy(), valid=v_, uids=np.array([u for u, _, _ in batch]), arms=np.array(names), sec=time.time() - t0)
        assert np.isfinite(out["nat_nll"][v_]).all()
        np.savez_compressed(fn + ".tmp.npz", **out)
        os.replace(fn + ".tmp.npz", fn)
        print(f"[b{bi}] b={b} n={n} {time.time() - t0:.0f}s mem={torch.cuda.max_memory_allocated() / 1e9:.0f}G " +
              " ".join(f"{x}:{out['kl'][i][v_].mean():.2e}/{(out['nll'][i] - out['nat_nll'])[v_].mean():+.1e}" for i, x in enumerate(names)), flush=True)
        for g in rigs:
            g.close()
        for E in eng.values():
            E.close()
        del N, eng, rigs, E, g, mems, rig, r, R
        torch.cuda.empty_cache()
        memlog.append([round(q / 2 ** 30, 3) for q in (torch.cuda.memory_allocated(), torch.cuda.memory_reserved(), torch.cuda.max_memory_allocated())])
        torch.cuda.reset_peak_memory_stats()
        assert memlog[-1][0] <= memlog[0][0] + 0.5, ("memory accumulates across batches", memlog)
    json.dump(trace, open(f"{OUT}/trace_{H_}.json", "w"), indent=1)
    json.dump({"sec": time.time() - t_all, "docs": len(docs), "mem_allocated_reserved_peak_gib": memlog}, open(f"{OUT}/done_{H_}.json", "w"))
    print("ALLDONE", round(time.time() - t_all), flush=True)


if __name__ == "__main__":
    main()
