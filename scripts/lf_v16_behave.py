"""Section 3.2 of the plan on the decoder that is timed: does every operation act where it should, and only there?  Same tokens, same shapes, so everything that must not change is compared bit for bit.
python scripts/lf_v16_behave.py --model ouro14t --cfg ../configs/lf_v16/dev2.json --arm PHK_g25 [--out file.json]"""
import argparse, json
import torch
from lf_v7_roll import setup
from loopfold.lf_v16_fast import make
from loopfold.lf_v16_fold import Arm16, Eng16
ap = argparse.ArgumentParser(); A = ap.add_argument; A("--model"); A("--cfg"); A("--arm"); A("--out", default=""); a = ap.parse_args(); torch.set_grad_enabled(False)
spec, model, tok = setup(a.model, "bf16"); D, B = spec.d_ref, 2; arm = Arm16(a.arm, json.load(open(a.cfg))[a.model][a.arm], a.model, D); E = Eng16(spec, model, B=B, T=600, D=D, bank_map=list(range(D))); d = make(E, arm); ok = {}
TX = ["Let x be a positive integer such that x^2 - 5x + 6 = 0. Factor the quadratic and list every solution, then add them. ", "A bag holds 4 red and 6 blue marbles; two are drawn without replacement. The probability that both are red is computed step by step. "]
ids = [tok(t * 40)["input_ids"] for t in TX]; PL = [150, 97]; FT = torch.tensor([ids[b][PL[b]:PL[b] + 41] for b in range(B)], device="cuda"); N0 = 20; print(a.model, a.arm, type(d).__name__, "windows", arm.wins, "starts", arm.starts, flush=True)


def fresh(n=N0):
    """both requests from the start, n forced tokens"""
    d.edit = d.log = None; E.Kb.zero_(); E.Vb.zero_()
    for b in range(B): d.begin(b, ids[b][:PL[b]], 10 ** 6, 7 + b)
    d.act.fill_(True); d.fin.zero_(); d.tok.copy_(FT[:, 0])
    for t in range(n): d.force = FT[:, t + 1]; d.step()


def tk(t):
    d.log, d.force, E.seen = [], FT[:, t + 1], []; p = d.pos.clone(); d.step(); o = dict(log=d.log, lg=d.lg.clone(), p=p, seen=[tuple(s[0]) for s in E.seen]); d.log = E.seen = None; return o


eq = torch.equal; bump = lambda x: x + .05 * x.norm(dim=-1, keepdim=True) * torch.nn.functional.normalize(torch.randn(x.shape, device="cuda", generator=torch.Generator("cuda").manual_seed(1)), dim=-1)  # noqa: E731
fresh(); r0 = tk(N0); kv0 = (E.Kb.clone(), E.Vb.clone()); r1 = tk(N0 + 1); fresh(); q0 = tk(N0); ok["repeat is bit-identical"] = eq(q0["lg"], r0["lg"]); ok["backbone calls follow the windows"] = r0["seen"] == [tuple(range(j, j + W)) for j, (W, S) in zip(arm.starts, arm.wins)]
nm = lambda t: [round(float(x), 2) for x in t.norm(dim=-1)]  # noqa: E731
fresh(0)
for t in range(2):
    for g in tk(t)["log"][:3]: print(f"token {t} window {g['w']} lanes h{g['j0']}..h{g['j0'] + g['W'] - 1}: input norms {[nm(x)[0] for x in g['xs']]} raw {[nm(x)[0] for x in g['ys']]} adopted {[nm(x)[0] for x in g['z'][1:]]} |z-y| {[nm(x - y)[0] for x, y in zip(g['z'][1:], g['ys'])]} new depths {g['new']}", flush=True)
wm = [w for w, (W, _) in enumerate(arm.wins) if W > 1][0]; W, S = arm.wins[wm]; c = r0["log"]
for w in range(1, len(arm.wins)):                                    # a depth that was computed is used as it is, a carried one too
    kn = {**{j: x for g in c[:w] for j, x in ((g["j0"] + k, g["z"][k]) for k in range(1, g["S"] + 1))}, **{c[w - 1]["j0"] + k: c[w - 1]["z"][k] for k in range(c[w - 1]["S"] + 1, c[w - 1]["W"] + 1)}}; ok["known and carried states are the lane inputs"] = ok.get("known and carried states are the lane inputs", True) and all(eq(c[w]["xs"][k], kn[c[w]["j0"] + k]) for k in range(c[w]["W"]) if c[w]["j0"] + k in kn)
if arm.P:
    fresh(); d.edit = lambda s, w, x: (x[:-1] + [bump(x[-1])]) if s == "P" and w == wm else x; e = tk(N0); d.edit = None; g, h = e["log"][wm], c[wm]
    ok["P: its output is the backbone input"] = not eq(g["xs"][-1], h["xs"][-1]) and not eq(g["ys"][-1], h["ys"][-1]); ok["P: shallower lanes do not see it"] = all(eq(x, y) for x, y in zip(g["ys"][:-1], h["ys"][:-1])); ok["P: predictions differ from a copy"] = all(not eq(h["xs"][-1 - i], h["known"][h["av"]]) for i in range(h["new"])); ok["P: reaches the logits"] = not eq(e["lg"], r0["lg"])
if arm.H:
    fresh(); d.edit = lambda s, w, x: bump(x) if s == "H" and w == (wm, 1) else x; e = tk(N0); d.edit = None; g, h = e["log"][wm], c[wm]
    ok["H: raw outputs of the same call stay"] = all(eq(x, y) for x, y in zip(g["ys"], h["ys"])); ok["H: this and every later state move"] = eq(g["z"][1], h["z"][1]) and all(not eq(g["z"][k], h["z"][k]) for k in range(2, W + 1)); ok["H: reaches the logits"] = not eq(e["lg"], r0["lg"]); ok["H: is not the identity"] = all(not eq(h["z"][k + 1], h["ys"][k]) for k in range(1, W))
if arm.K:
    f, fl = d.fix_kv, d.flush; fresh(); d.fix_kv = lambda *x: None; e = tk(N0); d.fix_kv = f; k1 = (E.Kb.clone(), E.Vb.clone()); e1 = tk(N0 + 1); fin = sorted({j + k for j, (W_, S_) in zip(arm.starts, arm.wins) for k in range(1, S_) if arm.krule(j + k)[1] is not None}); other = [E.bidx[x] for x in range(D) if x not in fin]
    ok["K: this token's logits stay"] = eq(e["lg"], r0["lg"]); ok["K: the next token reads it"] = not eq(e1["lg"], r1["lg"]); ar = torch.arange(B, device="cuda"); at = lambda t, x: t[:, E.bidx[x]][:, ar, :, e["p"]]  # noqa: E731
    ok["K: every corrected depth is rewritten"] = all(not eq(at(u, x), at(v, x)) for u, v in zip(k1, kv0) for x in fin); ok["K: the other depths stay"] = all(eq(u[:, other], v[:, other]) for u, v in zip(k1, kv0)); m = torch.ones(B, E.T, dtype=torch.bool, device="cuda"); m[ar, e["p"]] = False; ok["K: older and later positions stay"] = all(eq(u.movedim(4, 3)[:, :, m], v.movedim(4, 3)[:, :, m]) for u, v in zip(k1, kv0)); print("K corrects depths", fin, flush=True)
if d.hist:
    w0 = d.wh[0]; HW, HV = d.HW[w0], d.HV[w0]
    fresh(); HW[0] = HW[0].roll(1, 0); e = tk(N0); ok["history: shuffled steps change the prediction"] = not eq(e["log"][wm]["xs"][-1][0], c[wm]["xs"][-1][0]); ok["history: another request's memory is not read"] = eq(e["lg"][1], r0["lg"][1])
    fresh(); d.hok[:] = False; e = tk(N0); ok["history: an empty memory is allowed and differs"] = bool(e["lg"].isfinite().all()) and not eq(e["log"][wm]["xs"][-1], c[wm]["xs"][-1])
    fresh(); n = d.hptr.clone(); e = tk(N0); ok["history: one entry per token, written after use"] = eq(d.hptr, n + 1)
fresh(); [t.__setitem__((slice(None), slice(None), b, slice(None), slice(int(d.pos[b]), None)), 7.) for t in (E.Kb, E.Vb) for b in range(B)]; ok["future positions are not read"] = eq(tk(N0)["lg"], r0["lg"])
fresh(); E.Kb[:, :, 1] = 3.; E.Vb[:, :, 1] = 3.; ok["another request's K, V are not read"] = eq(tk(N0)["lg"][0], r0["lg"][0])


def run(G, o, lim=(10 ** 6, 10 ** 6), n=60):
    d.force = None
    for b in range(B): d.begin(b, ids[o[b]][:PL[o[b]]], lim[b], 7 + o[b])
    for _ in range(n): G.replay() if G else d.step()
    return d.out.clone(), d.pos.clone(), d.fin.clone()


e = run(None, (0, 1)); G = d.capture(); g1 = run(G, (0, 1)); run(G, (1, 0)); g2 = run(G, (0, 1)); z = [PL[0] + 61, PL[1] + 61]; ok["graph = eager, 60 free tokens"] = all(eq(g1[0][b, PL[b]:z[b]], e[0][b, PL[b]:z[b]]) for b in range(B)); ok["graph: nothing left over from the previous request"] = all(eq(g2[0][b, PL[b]:z[b]], e[0][b, PL[b]:z[b]]) for b in range(B))
s = run(G, (0, 1), lim=(12, 10 ** 6)); ok["a request stops at its limit"] = int(s[1][0]) == PL[0] + 11 and int(s[2][0]) == 2; ok["the other request goes on unchanged"] = eq(s[0][1, PL[1]:z[1]], e[0][1, PL[1]:z[1]])
st = int(e[0][0, PL[0] + 25]); d.stops([st]); s = run(G, (0, 1)); f0 = (e[0][0, PL[0]:] == st).nonzero()[0, 0]; ok["a request ends at a stop token"] = int(s[2][0]) == 1 and int(s[1][0]) == PL[0] + int(f0)
for k, v in ok.items(): print("PASS" if v else "FAIL", k, flush=True)
if a.out: json.dump(dict(model=a.model, arm=a.arm, id=str(arm.id()), checks={k: bool(v) for k, v in ok.items()}), open(a.out, "w"), indent=1)
print("FAILED", [k for k, v in ok.items() if not v]) if not all(ok.values()) else print("ALLDONE")
