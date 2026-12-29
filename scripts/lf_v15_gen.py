"""lf_v15 free generation: greedy, every arm through the same loop. A closed set of requests, B slots; a slot is refilled as soon as its request ends (own prefill, own positions, no padding).
B = 1 is one request after the other. Per request: token ids, reason, prompt / output length, submit-to-ids wall time, time to first token; per run: wall time of the set, steps.
python scripts/lf_v15_gen.py --model ouro14t --arm p013 --task mathdev --role dev_a --B 16 [--n 64 --shard 0/2] --tag t"""
import argparse, gc, glob, json, os, sys, time
import torch
from lf_v7_roll import ROOT, RAW, setup
from loopfold import lf_v15_tasks as T
from loopfold.data import stable_int
from loopfold.generate import stop_ids
from loopfold.lf_v15_engine import Eng15
from loopfold.lf_v15_fold import Arm15, Dec15


def arms(model): return json.load(open(f"{ROOT}/configs/lf_v15/arms.json"))["models"][model]


def sample(us, I, n):
    """fixed stratified sample: proportional over the strata of the task (subject x level / domain / none), order by hash"""
    import hashlib
    h = lambda u: hashlib.sha256(f"v15s|{u}".encode()).hexdigest(); G = {}  # noqa: E731
    for u in us: G.setdefault(str(I[u].get("stratum", "")), []).append(u)
    r = sorted(((k + .5) / len(g), h(u), u) for g in G.values() for k, u in enumerate(sorted(g, key=h))); keep = {u for *_, u in r[:n]}
    return [u for u in us if u in keep]


def items(tok, fam, task, role, n, shard, smp=0):
    S = json.load(open(f"{ROOT}/configs/lf_v15/tasks.json")); us = S["test"][task] if role == "test" else S["dev"][task][role]; I = T.load(task); us = sample(us, I, smp) if smp else us; i, k = map(int, shard.split("/")); us = us[:n or None][i::k]
    return [(u, T.prompt(tok, I[u], fam)) for u in us]


def run(E, dec, G, jobs, cap, ctx, poll=4, on=None, warm=True):
    """-> records, wall seconds of the set"""
    B, q, slot, rec = E.B, list(jobs)[::-1], [None] * E.B, []; dec.act.zero_(); dec.fin.zero_(); dec.pos.fill_(1); torch.cuda.synchronize(); t0 = time.perf_counter()

    def refill(b):
        if not q: slot[b] = None; dec.act[b] = False; dec.pos[b] = 1; return
        u, ids = q.pop(); lim = min(cap, ctx - len(ids)); t1 = time.perf_counter()
        if lim < 1: rec.append(dict(uid=u, tokens=[], reason="prompt_too_long", n_prompt=len(ids), sec=0., ttft=0., at=t1 - t0)); return refill(b)
        dec.begin(b, ids, lim, stable_int(f"v15|{u}") % (2 ** 31)); int(dec.tok[b]); slot[b] = (u, len(ids), t1, time.perf_counter() - t1)
    for b in range(B): refill(b)
    n = 0
    while any(slot):
        f = dec.fin.tolist()
        for b in range(B):
            if slot[b] and f[b]:
                u, L, t1, tt = slot[b]; ids = dec.out[b, L:int(dec.pos[b]) + 1].tolist(); t2 = time.perf_counter()
                rec.append(dict(uid=u, tokens=ids, reason="stop" if f[b] == 1 else "len", n_prompt=L, sec=t2 - t1, ttft=tt, at=t2 - t0, steps=int(dec.steps[b]), miss=int(dec.miss[b])))
                if on: on(rec[-1])
                dec.fin[b] = 0; refill(b)
        if any(slot):
            for _ in range(poll): G.replay()
            n += poll
    torch.cuda.synchronize(); return rec, time.perf_counter() - t0, n


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k, d in (("model", None), ("arm", None), ("task", None), ("role", "dev_a"), ("shard", "0/1"), ("tag", "g")): ap.add_argument("--" + k, default=d)
    for k, d in (("B", 1), ("n", 0), ("cap", 8192), ("rep", 0), ("sample", 0), ("maxprompt", 0)): ap.add_argument("--" + k, type=int, default=d)
    a = ap.parse_args(); spec, model, tok = setup(a.model, "bf16"); fam, D = spec.family, spec.d_ref; ctx = 4096 if fam == "huginn" else 1 << 20; st = stop_ids(tok); C = arms(a.model)
    for task in a.task.split(","):
        J = items(tok, fam, task, a.role, a.n, a.shard, a.sample); J = [j for j in J if not a.maxprompt or len(j[1]) <= a.maxprompt]; T_ = min(ctx, max(len(p) for _, p in J) + a.cap) + 8
        if fam == "huginn": T_ = min(T_, model.freqs_cis.shape[1], ctx)          # positions 0 .. ctx - 1
        for nm in a.arm.split(","):
            arm = Arm15(nm, C[nm], a.model, D); OUT = f"{RAW}/lf_v15/gen/{a.tag}/{a.model}/{task}_{a.role}/{nm}"; os.makedirs(OUT, exist_ok=True); fn = f"{OUT}/B{a.B}_n{a.sample or a.n}_s{a.shard.replace('/', 'of')}_r{a.rep}_{arm.id()}.json"
            if os.path.exists(fn) or a.tag in ("dev", "cal") and glob.glob(fn.replace(arm.id(), "*")): print("have", fn); continue            # development: any code version counts
            with torch.no_grad():
                E = Eng15(spec, model, B=a.B, T=T_, D=D, bank_map=arm.banks(D)); dec = Dec15(E, arm); dec.stops(st)
                dec.begin(0, J[0][1], 64); G = dec.capture(); run(E, dec, G, J[:1], 48, ctx); torch.cuda.reset_peak_memory_stats(); part = open(fn + ".part", "w")
                R, sec, n = run(E, dec, G, J, a.cap, ctx, on=lambda r: (part.write(json.dumps({k: v for k, v in r.items() if k != "tokens"}) + "\n"), part.flush()))
            m = sum(r["steps"] for r in R if "steps" in r); o = dict(vars(a), arm=nm, cfg=C[nm], arm_id=arm.id(), revision=spec.revision, stops=st, wall=sec, graph_steps=n, peak=torch.cuda.max_memory_allocated(), gpu=torch.cuda.get_device_name(), rec=R)
            json.dump(o, open(fn + ".tmp", "w")); os.replace(fn + ".tmp", fn); os.remove(fn + ".part"); k = sum(len(r["tokens"]) for r in R)
            print(f"{a.model} {task} {nm} B{a.B} n={len(R)} wall {sec:.1f}s tokens {k} mean {k / len(R):.0f} trunc {sum(r['reason'] == 'len' for r in R)} ms/tok {sec / k * 1e3:.3f} miss {sum(r.get('miss', 0) for r in R) / max(m, 1):.4f}", flush=True)
            E.close(); del E, dec, G; gc.collect(); torch.cuda.empty_cache()
    print("ALLDONE")
