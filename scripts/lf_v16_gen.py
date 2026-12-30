"""V16 free generation on MATH: greedy, all methods of one model on the SAME device, question group by question group, order rotated.  B = 1 or 4 real requests; a finished request is masked, never replaced; the next group starts when all are done.
time = first prompt ids handed over .. last output ids on the host (prefill, retrieval, corrections, stopping included; loading, graph capture, grading excluded).
python scripts/lf_v16_gen.py --model M --cfg arms.json --arms full_depth,ours --role dev_a|dev_b|test --B 1 --shard 0/4 --tag main   (test only with --frozen configs/lf_v16/frozen.json)
--trace n: additionally replays the first n groups without a graph, collects depth lists and inputs that really enter the backbone, and compares every token with the graph run."""
import argparse, hashlib, json, os, sys, time
import torch
from lf_v7_roll import ROOT, RAW, setup
from loopfold import lf_v15_tasks as T
from loopfold.data import stable_int
from loopfold.generate import stop_ids
from loopfold.lf_v16_fast import make
from loopfold.lf_v16_fold import Arm16, Eng16, baselines
ap = argparse.ArgumentParser(); A = ap.add_argument
for k, d in (("model", None), ("cfg", ""), ("arms", "full_depth,depth_reduction,naive_parallel"), ("role", "dev_a"), ("shard", "0/1"), ("tag", "g"), ("frozen", "")): A("--" + k, default=d)
for k, d in (("B", 1), ("n", 0), ("cap", 8192), ("rep", 0), ("trace", 0), ("poll", 4)): A("--" + k, type=int, default=d)
a = ap.parse_args(); torch.set_grad_enabled(False); assert a.B in (1, 4) and a.role in ("dev_a", "dev_b", "test") and (a.role != "test" or a.frozen), "V16 scope"
PLAN = json.load(open(a.frozen or f"{ROOT}/configs/lf_v16/plan.json")); prof = PLAN["profiles"][PLAN["models"][a.model]]; C = baselines(prof); C.update(json.load(open(a.cfg))[a.model] if a.cfg else {}); S = json.load(open(f"{ROOT}/configs/lf_v15/tasks.json")); ds = "math500" if a.role == "test" else "mathdev"; us = S["test"]["math500"] if a.role == "test" else S["dev"]["mathdev"][a.role]
spec, model, tok = setup(a.model, "bf16"); D, fam = spec.d_ref, spec.family; ctx = 4096 if fam == "huginn" else min(getattr(model.config, "max_position_embeddings", 1 << 20), 1 << 20); st = stop_ids(tok); I = T.load(ds); us = us[:a.n or None]
if a.role == "test":      # the frozen details name every coefficient file by content and every source file by content
    Z = json.load(open(a.frozen.replace("frozen.json", "frozen_detail.json"))); sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()  # noqa: E731
    assert C["ours"] == Z["arms"][a.model]["ours"], "ours is not the frozen configuration"; bad = [p for p, h in {**{f"{RAW}/lf_v16/coef/{a.model}/{q}": h for q, h in Z["coef"][a.model].items()}, **{f"{ROOT}/{q}": h for q, h in Z["source"].items()}}.items() if sha(p) != h]; assert not bad, bad
    assert hashlib.sha256(json.dumps(I, sort_keys=True, ensure_ascii=False).encode()).hexdigest() == Z["data"]["math500"], "the questions changed since the freeze"
G4 = [us[i:i + 4] for i in range(0, len(us), 4)]; i, k = map(int, a.shard.split("/")); G4 = G4[len(G4) * i // k:len(G4) * (i + 1) // k]; groups = [g[j:j + a.B] for g in G4 for j in range(0, len(g), a.B)]; P = {u: T.prompt(tok, I[u], fam) for g in groups for u in g}      # B4 groups are fixed runs of four, shards never split one
T_ = min(ctx, max(map(len, P.values())) + a.cap) + 8; T_ = min(T_, model.freqs_cis.shape[1], ctx) if fam == "huginn" else T_; names = a.arms.split(","); E = Eng16(spec, model, B=a.B, T=T_, D=D, bank_map=list(range(D))); X = {}
OUT = f"{RAW}/lf_v16/gen/{a.tag}/{a.model}/{a.role}"; os.makedirs(OUT, exist_ok=True); W0 = T.load("mathdev"); cu = S["dev"]["mathdev"]["cal"][:a.B]; w = [T.prompt(tok, W0[u], fam) for u in cu]; P.update(zip(cu, w)); NEW = []
for nm in names:
    arm = Arm16(nm, C[nm], a.model, D); fn = f"{OUT}/{nm}_B{a.B}_n{a.n}_s{a.shard.replace('/', 'of')}_r{a.rep}_{arm.id()}.json"
    NEW.append((nm, arm, fn))
if all(os.path.exists(q[2]) for q in NEW) or a.role != "test": NEW = [q for q in NEW if not os.path.exists(q[2]) or print("have", q[2])]      # test: a shard with some methods missing is run again as a whole, so that times stay paired on one device
for nm, arm, fn in NEW:
    d = make(E, arm); assert a.role != "test" or arm.method != "ours" or type(d).__name__ == "Fast16", "ours must use the fused path"; d.stops(st); [d.begin(b, x, 64) for b, x in enumerate(w)]; X[nm] = (arm, d, d.capture(), fn, [])


def run(nm, g, graph=True, cap=None):
    arm, d, G, _, _ = X[nm]; d.act.zero_(); d.fin.zero_(); torch.cuda.synchronize(); t0 = time.perf_counter(); m = []
    for b, u in enumerate(g):
        L = len(P[u]); lim = min(cap or a.cap, ctx - L); assert lim >= 1, u
        d.begin(b, P[u], lim, stable_int(f"v15|{u}") % (2 ** 31)); int(d.tok[b]); m.append(dict(uid=u, n_prompt=L, ttft=time.perf_counter() - t0))
    for b in range(len(g), a.B): d.act[b], d.fin[b] = False, 1
    left, tr = set(range(len(g))), []
    while left:
        f = d.fin.tolist()
        for b in list(left):
            if f[b]: L = m[b]["n_prompt"]; m[b].update(tokens=d.out[b, L:int(d.pos[b]) + 1].tolist(), sec=time.perf_counter() - t0, reason="stop" if f[b] == 1 else "len", steps=int(d.steps[b])); left.discard(b)
        if left:
            for _ in range(a.poll):
                if graph: G.replay()
                else:
                    if not bool(d.act.any()): break
                    E.seen, d.log, kd = [], [], []; fk = d.fix_kv; d.fix_kv = lambda w_, k_, dep_, *r_: (kd.append((dep_, (arm.krule(dep_)[1] or ["off"])[0])), fk(w_, k_, dep_, *r_))[1]; d.step(); del d.fix_kv; tr.append((E.seen, d.log, d.fin_state)); E.seen = None
                    for l in d.log:                              # which operation really changed a value, by depth
                        for q_ in range(l["W"]):
                            if q_ >= l["W"] - l["new"]: did["P" if not torch.equal(l["xs"][q_], l["known"][l["av"]]) else "copy"].add(l["j0"] + q_)
                            if q_: did["H" if not torch.equal(l["z"][q_ + 1], l["ys"][q_]) else "raw"].add(l["j0"] + q_ + 1)
                        if l["new"] and l["J"] is not None and bool((l["J"] != 0).any()): did["history"].add(l["w"])
                    did["K"] |= {f"{x_}:{y_}" for x_, y_ in kd if y_ != "off"}; d.log = None
    torch.cuda.synchronize(); return m, time.perf_counter() - t0, tr


for nm in X: run(nm, cu, cap=48)      # warm-up of this device on a dev question, not recorded
for n, g in enumerate(groups):
    o = list(X); o = o[n % len(o):] + o[:n % len(o)] if o else []
    for nm in o:
        m, sec, _ = run(nm, g); X[nm][4].append(dict(group=n, wall=sec, order=o.index(nm), rec=m))
    if n % 8 == 7 or n < 2: print(a.model, f"B{a.B} group {n + 1}/{len(groups)}", {nm: round(sum(q["wall"] for q in X[nm][4])) for nm in o}, flush=True)
TR = {}


def save(nm):
    arm, d, G, fn, R = X[nm]; json.dump(dict(vars(a), arm=nm, cfg=C[nm], arm_id=arm.id(), revision=spec.revision, engine=type(d).__name__, device=os.environ.get("CUDA_VISIBLE_DEVICES"), ranks=dict(H=max([m_["U"].shape[0] for m_ in (arm.hc or {}).values()] or [0]), K=max([m_["UK"].shape[1] for c_ in (arm.kc or {}).values() for m_ in c_.values()] or [0])), stops=st, wall=sum(q["wall"] for q in R), calls=arm.calls, lanes=arm.lanes, peak_all_methods=torch.cuda.max_memory_allocated(), gpu=torch.cuda.get_device_name(), torch=torch.__version__, trace=TR.get(nm), groups=R), open(fn + ".tmp", "w")); os.replace(fn + ".tmp", fn)


for nm in X: save(nm)          # the timed answers are safe before anything is replayed
def trace(nm):
    global did
    arm, d, G, fn, R = X[nm]
    if a.trace:
        sch, same = set(), 0; did = {k_: set() for k_ in ("P", "copy", "H", "raw", "history", "K")}
        for n, g in enumerate(groups[:a.trace]):
            m, _, tr = run(nm, g, graph=False, cap=min(256, a.cap)); q = [r["tokens"][:256] for r in R[n]["rec"]]; same += sum(x["tokens"][:256] == y for x, y in zip(m, q))
            for seen, log, fin in tr:
                calls = [list(s[0]) for s in seen]; stride, cur, use = [], 0, []
                for c_, l in zip(calls, log):      # what was committed is read off the states that the next call starts from, not from the arm
                    use.append(max(float((s_ - x_).norm() / x_.norm()) for s_, x_ in zip(seen[len(use)][1].view(l["W"], a.B, -1), l["xs"])))
                nx = [c_[0] for c_ in calls[1:]]; read = next(j for r in reversed(log) for j in range(r["j0"] + r["W"], r["j0"], -1) if torch.equal(r["z"][j - r["j0"]], fin)); stride = [q_ - c_[0] for q_, c_ in zip(nx, calls)] + [1 if arm.method == "naive_parallel" else read - calls[-1][0]]; sch.add(json.dumps([calls, stride, read])); assert max(use) < 5e-3, use
        TR[nm] = dict(schedules=[json.loads(s) for s in sch], did={k_: sorted(v_) for k_, v_ in did.items()}, same_tokens=[same, sum(len(g) for g in groups[:a.trace])]); print("trace", nm, TR[nm]["schedules"][:1], "schedules", len(sch), "graph = eager tokens", TR[nm]["same_tokens"], flush=True)


for nm, (arm, d, G, fn, R) in X.items():
    try: trace(nm)
    except AssertionError as e: TR[nm] = dict(error=str(e)[:300]); print("TRACE FAILED", nm, str(e)[:300], flush=True)
    save(nm); rec = [r for q in R for r in q["rec"]]
    k = sum(len(r["tokens"]) for r in rec); w_ = sum(q["wall"] for q in R); print(f"{a.model} {nm} B{a.B} n={len(rec)} wall {w_:.1f}s mean tokens {k / len(rec):.0f} trunc {sum(r['reason'] == 'len' for r in rec)} ms/token {w_ / k * 1e3:.3f}", flush=True)
print("ALLDONE")
