"""S0: V14's frozen P / H / K programs, original rig (lf_v14_rig on the V14 engine) against the port on the V16 decoder, same stored coefficients, same history before every token, no delayed lane.
A  the port is given the original's raw outputs: used inputs, corrected states, K/V changes and request memory are compared on identical inputs (operator port)
B  the port runs its own calls (V16 kernels): the same quantities, and the KL of the next-token distribution.   floor = the lane outputs of the two engines on the same inputs
python scripts/lf_v16_s0.py --model ouro14t --arm lo8 [--steps 24]"""
import argparse, json
import torch
from lf_v7_roll import ROOT, RAW, copy_prefix, setup
from loopfold.engine import Engine
from loopfold.lf_v10_rig import Eng10
from loopfold.lf_v14_rig import Arm14, Rig14, coef
from loopfold.lf_v16_fold import Eng16
from loopfold.lf_v16_port14 import Port14
ap = argparse.ArgumentParser(); A = ap.add_argument; A("--model"); A("--arm"); A("--steps", type=int, default=24); a = ap.parse_args(); torch.set_grad_enabled(False)
fz = {}
for f in ("bench.json", "freeze.json", "bench_val.json"):
    def walk(o):
        if isinstance(o, dict):
            for k, v in o.items(): fz.setdefault(k, v) if isinstance(v, str) and v.count("|") >= 3 else walk(v)
    d_ = json.load(open(f"{ROOT}/configs/lf_v14/{f}")); d_ = d_.get("models", d_); walk(d_.get(a.model, d_))
s14 = fz[a.arm]; assert "dx" not in s14, "delayed lane"; spec, model, tok = setup(a.model, "bf16"); D, fam, B = spec.d_ref, spec.family, 4; arm = Arm14(f"{a.arm}={s14}", D, a.model); assert "dx=" not in s14
TX = ["Let x be a positive integer such that x^2 - 5x + 6 = 0. Factor the quadratic and list every solution, then add them. ", "A bag holds 4 red and 6 blue marbles; two are drawn without replacement. The probability that both are red is computed step by step. ",
      "Consider the triangle with sides 5, 12 and 13. Because 25 + 144 = 169 it has a right angle, so its area is 30. ", "The sum of the first n odd numbers equals n squared; we prove this by induction on n and check n = 1, 2, 3. "]
ids = [tok(t * 40)["input_ids"] for t in TX]; PL = torch.tensor([130, 97, 151, 84], device="cuda"); T = 260
N = Engine(spec, model, B=B, T=T, D=D); [q.zero_() for q in (N.Kpre, N.Vpre, N.Kcore, N.Vcore, N.Kpost, N.Vpost)]; pf = []
for b in range(B): N.set_s0(b, 7 + b); pf.append(N.prefill(b, torch.tensor(ids[b][:PL[b]]), depth=D, capture_pos=[int(PL[b]) - 1])["states"][:, 0].float())
O, E = Eng10(spec, model, B=B, T=T, D=D, bank_map=list(range(D)), impl="triton"), Eng16(spec, model, B=B, T=T, D=D, bank_map=list(range(D)))
for q in (O, E): copy_prefix(q, N, slice(0, B), int(PL.max())); fam == "huginn" and q.s0.copy_(N.s0)
mem = torch.stack(pf, 1); rig = Rig14(O, arm, None, mem=mem.clone()); rig.own_mem = True; P = Port14(E, a.arm, arm.segs, lambda k: coef(a.model, k)[0]); P.mem = mem.clone(); P.stale = getattr(rig, "k_deps", []); lay = sorted(arm.layers); cap = {}
print(a.model, a.arm, "windows", arm.segs, "taps", lay, "K depths", P.stale, flush=True); assert int(P.w1) == min(arm.win)


def tap(r):
    q = [rig.lrec[r["a"] + j] for j in range(r["W"])]; rec = q[0][0]; s_ = lambda t: sum(x.float() for x in t).view(r["W"] * B, -1)
    if r["si"] == 0: cap["taps"] = {l: rec.r[l].reshape(-1, E.H)[:B].float() for l in lay}
    cap[r["si"]] = (r["Y"], (s_(rec.a), s_(rec.m)), r["X"], r["Z"]); cap["kv"] = torch.stack([O.Ks[:, :D], O.Vs[:, :D]]).float().clone()


rig.tap = tap; rel = lambda p, q: ((p - q).norm(dim=-1) / q.norm(dim=-1).clamp_min(1e-9)).flatten().tolist(); R = {}; push = lambda k, v: R.setdefault(k, []).extend(v)
for t in range(a.steps):
    pos = PL + t; tk = torch.tensor([ids[b][int(pos[b])] for b in range(B)], device="cuda"); cap.clear(); h0, e, c = rig.begin(tk, pos, int(pos.max()) + 1); r = rig.run9(h0, e, pos, int(pos.max()) + 1); p0 = rig.readout(r["final"], c).float().log_softmax(-1)
    kv1 = torch.stack([O.Ks[:, :D], O.Vs[:, :D]]).float(); O.commit(pos=pos); h, ee = E.head_call(tk, pos.to(torch.int32)); h = E.s0[P.d.ar, pos] if fam == "huginn" else h; push("0 token entry", rel(h.float(), h0) if arm.mix is None else [0.]); sv = [x.clone() for x in (*P.d.HV.values(), *P.d.HW.values(), *P.d.HF.values(), P.d.hok, P.d.hptr, P.kvf, P.mem)]
    for md in "AB":
        for x, y in zip((*P.d.HV.values(), *P.d.HW.values(), *P.d.HF.values(), P.d.hok, P.d.hptr), sv): x.copy_(y)
        P.kvf, P.mem = sv[-2].clone(), sv[-1].clone(); cap["evin"] = dict(rig.evin); com, log, _ = P.token(h, e[:, 0] if md == "A" and e is not None else ee, pos, dict(cap) if md == "A" else None, lay)
        for w, (X, Y, Z) in enumerate(log):
            Y0, _, X0, Z0 = cap[w]
            if len(X) > 1:
                n0 = arm.win[w][1] if w in arm.win else 0; cl = "first" if w == P.w1 else "later"
                for j in range(len(X) - n0, len(X)): b_ = len(X) - n0 - 1; push(f"{md} P used input", rel(X[j], X0[j])), push(f"{md} P change {cl}", rel(X[j] - X[b_], X0[j] - X0[b_]))
                for j in range(2, len(X) + 1): push(f"{md} H state", rel(Z[j], Z0[j])), push(f"{md} H change", rel(Z[j] - (Y0 if md == "A" else Y)[j - 1], Z0[j] - Y0[j - 1]) if not torch.equal(Z0[j], Y0[j - 1]) else [])
            [push(f"{md} raw output", rel(y, q)) for y, q in zip(Y, Y0)]
        k0, k1 = P.kv0, P.own(pos); d0, d1 = (kv1 - cap["kv"]).permute(0, 2, 3, 1, 4, 5).flatten(3), (k1 - k0).flatten(3)
        for i in range(D):
            if float(d0[:, i].norm()) > 0:
                for n_, nm in enumerate("KV"): push(f"{md} {nm} change", rel(d1[n_, i], d0[n_, i])), push(f"{md} {nm} change / stored", (d0[n_, i].norm(dim=-1) / kv1.permute(0, 2, 3, 1, 4, 5)[n_, i].flatten(1).norm(dim=-1)).tolist()), push(f"{md} {nm} stored", rel(k1[n_, i].flatten(1), kv1.permute(0, 2, 3, 1, 4, 5)[n_, i].flatten(1)))
            elif md == "A": assert float(d1[:, i].norm()) == 0, ("K/V corrected where V14 does not", i)
        push(f"{md} final state", rel(com[D], r["final"])); p1 = E.m.lm_head(E.tail_call(com[D].to(E.dtype), pos.to(torch.int32))).float().log_softmax(-1); push(f"{md} KL", (p0.exp() * (p0 - p1)).sum(-1).tolist()); push(f"{md} top-1 differs", (p0.argmax(-1) != p1.argmax(-1)).float().tolist())
        q = rig.mems[P.w1][0]; i = t % q.M; push(f"{md} memory W", rel(P.d.HW[0][:, i], q.W[:, i])), push(f"{md} memory v", rel(P.d.HV[0][:, i], q.V[:, i])); push(f"{md} kv signature", rel(P.kvf, rig.kvf))
    P.d.HV[0].copy_(q.V); P.d.HW[0].copy_(q.W); P.d.HF[0].copy_(q.F); P.d.hok.copy_(q.ok); P.kvf, P.mem = rig.kvf.clone(), rig.mem.clone()                # every token starts from the original's history
    for x, y in ((E.Kb, O.Kb), (E.Vb, O.Vb), (E.Kpre, O.Kpre), (E.Vpre, O.Vpre), (E.Kpost, O.Kpost), (E.Vpost, O.Vpost)): x.numel() and x.copy_(y)
res = {k: dict(mean=sum(v) / len(v), p99=sorted(v)[int(.99 * (len(v) - 1))], worst=max(v), n=len(v)) for k, v in sorted(R.items()) if v}
for k, v in res.items(): print(f"{k:22s} mean {v['mean']:.2e}  p99 {v['p99']:.2e}  worst {v['worst']:.2e}  n {v['n']}")
import os; os.makedirs(f"{RAW}/lf_v16/s0", exist_ok=True); json.dump(dict(model=a.model, arm=a.arm, string=s14, res=res), open(f"{RAW}/lf_v16/s0/{a.model}_{a.arm}.json", "w"), indent=1); print("ALLDONE")
