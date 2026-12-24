"""Pre-launch gate. python scripts/lf_v10_preflight.py --wave W --model M  (exit 1 on any violation)
For every arm of every job of the wave: (1) a declared control exists in the same job; 'calls' controls have identical rounds, lanes and
schedule and the same history rule; (2) one real token is executed and backbone calls / lanes are counted inside the engine (Eng9.core);
(3) extra calls appear only in arms that are flagged as diagnostics; (4) the job has one model, panel, split and document range for all arms."""
import argparse, json, os, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lf_v7_roll import setup, load_prior  # noqa
from loopfold.lf_v10_rig import Eng10 as Eng9  # noqa
from loopfold.lf_v10_rig import Arm10, Rig10  # noqa
from lf_v10_jobs import control, lines  # noqa
ap = argparse.ArgumentParser(); ap.add_argument("--wave", required=True); ap.add_argument("--model", required=True); a = ap.parse_args()
spec, model, tok = setup(a.model, "bf16"); D = spec.d_ref; ret = load_prior(a.model, spec.family)[0]
meas, fail = {}, False


@torch.no_grad()
def wave(w):
    J = [j for j in lines(w) if f"--model {a.model} " in j[1] and j[2]]; bad, T = [], []
    if not J: return False
    first = {}
    for q in J:
        for s in q[2]: first.setdefault(s.partition("=")[0], q[0])
    for jn, cmd, A in J:
        P = {x.name: x for x in (Arm10(s, D) for s in A)}
        if len(P) != len(A): bad.append((jn, "duplicate arm names"))
        for n, x in P.items():
            c = control(n, P)
            if c is None:
                bad.append((jn, n, "no control"))
            else:
                y = P.get(c[0])
                if y is None: bad.append((jn, n, "control missing", c[0])); continue
                if c[1] == "calls" and (x.segs != y.segs or (x.rounds, x.lanes) != (y.rounds, y.lanes)): bad.append((jn, n, "calls differ from control", c[0]))
                if c[1] == "calls" and n.rsplit("_", 1)[1] == c[0].rsplit("_", 1)[1] and (x.hist, x.base) != (y.hist, y.base): bad.append((jn, n, "history differs from control"))
                if c[1] == "calls" and x.mix != y.mix: bad.append((jn, n, "mix differs from control"))
            k = x.raw.partition("=")[2].partition("@")[0]
            if k not in meas:
                E = Eng9(spec, model, B=2, T=24, D=D, bank_map=list(range(D)), impl="triton")
                for z in (E.Kpre, E.Vpre, E.Kpost, E.Vpost, E.Kb, E.Vb): z.normal_(0, .5)
                r = Rig10(E, x, ret, mem=torch.randn(D + 1, 2, E.H, device="cuda")); pos = torch.tensor([16, 16], device="cuda")
                h0, e, _ = r.begin(torch.tensor([5, 7], device="cuda"), pos, 17); r.run9(h0, e, pos, 17); r.close(); E.close()
                meas[k] = (E.calls, E.lane_n, r.nF_oracle, [E.n_att, E.n_mlp, E.n_proj])
            calls, lanes, extra, part = meas[k]
            if calls - extra != x.rounds: bad.append((jn, n, "measured calls", calls - extra, x.rounds))
            if not extra and lanes != x.lanes: bad.append((jn, n, "measured lanes", lanes, x.lanes))
            if extra and (x.online or (x.hist != "own" and Arm10("z=" + k, D).online)): bad.append((jn, n, "undeclared extra calls", extra))
            if jn == first[n]: T.append(dict(job=jn, arm=n, control=c and c[0], kind=c and c[1], calls=calls - extra, lanes=x.lanes, extra=extra, partial_att_mlp_proj=part, online=x.online, body=x.raw.partition("=")[2]))
    os.makedirs("results/lf_v10/preflight", exist_ok=True)
    json.dump({"wave": w, "model": a.model, "jobs": len(J), "fail": [list(map(str, b)) for b in bad], "arms": T}, open(f"results/lf_v10/preflight/{w}_{a.model}.json", "w"), indent=1)
    print(w, a.model, "jobs", len(J), "arms", len(T), "calls", sorted({(t["calls"], t["lanes"]) for t in T}), "FAIL" if bad else "OK", bad[:8]); return bool(bad)


for w in a.wave.split(","): fail |= bool(wave(w))
sys.exit(fail)
