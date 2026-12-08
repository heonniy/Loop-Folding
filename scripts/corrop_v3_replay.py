"""corrop-v3 V5 AR-readiness diagnostic: teacher-forced replay with an APPROXIMATE committed cache.

For each problem the prompt is prefilled at native depth (exact). Then the frozen native generation tokens are replayed
for --ntok positions. Row 0 decodes natively (all depths) = reference. Every schedule item gets its own batch row whose
cache is written ONLY by its own approximate computation (no native / future / reference KV):
  * '@path' items: F_i is evaluated (fill mode) only at the selected depths; these calls write depth-i KV of the
    current position. Skipped depths are never read by a fixed path, so their KV slot stays unwritten.
  * W:K:S schedules (+ operator): every lane evaluation F_i(x) writes depth-i KV of the current position; the LAST
    evaluation of depth i wins ("last-eval commit": no extra calls). The readout section (Huginn coda / Dory output
    layers) writes its KV from the approximate final state.
  * cascade 'cas:A>B@theta' (Ouro only): A path first; keep it if A's own top-1/top-2 log-prob margin >= theta,
    else continue with schedule B (cont: depth-0 result reused). Depths A skipped are filled by copying the KV of the
    deepest depth A computed ('copy' fill), so later tokens that run B read a defined cache.
Paired control per item: the same schedule at the same position on the EXACT native prefix (row 0 committed cache, no
writes) = the stride numbers. Per token: KL / top-1 agreement vs native for approx-cache and exact-cache, final hidden
relative error, KV drift of the committed depths (relative K error of the last core layer vs native) and calls.

python scripts/corrop_v3_replay.py --model ouro14t --data fresh --split test --n_problems 2 --ntok 16 \
  --sched 'p023=@0,2,3;s13_12=1:1/3:2' --sched_methods jac --exp v5 --tag replay_smoke
"""
import argparse
import glob
import hashlib
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from loopfold.registry import MODELS  # noqa: E402
from loopfold.data import load, build_prompt, stable_int  # noqa: E402
from loopfold.c1f import UidStore, config_hash  # noqa: E402
from loopfold import corrop_v3 as V  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
C1F = json.load(open(f"{ROOT}/configs/c1f_plan.json"))
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--data", default="fresh", choices=["old", "fresh"])
ap.add_argument("--split", required=True, choices=["fit", "cal", "test", "policy"])
ap.add_argument("--n_problems", type=int, required=True)
ap.add_argument("--skip_problems", type=int, default=0)
ap.add_argument("--ntok", type=int, default=128, help="replayed generated tokens per problem (approximate cache)")
ap.add_argument("--max_prompt", type=int, default=1536, help="skip problems with a longer prompt (memory)")
ap.add_argument("--sched", required=True, help="'name=W:K:S/..;name=@i,j;name=cas:<pathname>><schedname>@theta'")
ap.add_argument("--sched_methods", default="jac", help="methods for W:K:S schedules (paths ignore it)")
ap.add_argument("--cascade_method", default="", help="method of the B schedule of cascades")
ap.add_argument("--profile", default="")
ap.add_argument("--dtype", default="fp32", choices=["fp32", "bf16"])
ap.add_argument("--exp", default="v5")
ap.add_argument("--tag", default="replay")
ap.add_argument("--shard", default="0/1")
args = ap.parse_args()

RAW = os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw"))
spec = MODELS[args.model]
D = spec.d_ref
FAM = spec.family
SPLIT = json.load(open(f"{ROOT}/configs/c1f/split_{args.model}.json" if args.data == "old" else
                       f"{ROOT}/configs/corrop_v3_splits/split_{args.model}.json"))
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
PROFILE, PROF_SHA = None, None
if args.profile:
    PROFILE = {"ops": {}}
    shas = []
    for pf in args.profile.split(","):
        P_ = torch.load(pf, map_location="cpu")
        for k_, v_ in P_.get("ops", {}).items():
            PROFILE["ops"].setdefault(k_, v_)
        shas.append(hashlib.sha256(open(pf, "rb").read()).hexdigest()[:16])
    PROF_SHA = ",".join(shas)

# ------------------------------------------------------------------------------------------------ items
SP = {}
for part in args.sched.split(";"):
    if part.strip():
        nm, body = part.split("=", 1)
        SP[nm] = body
ITEMS = []  # (item_name, kind, payload)
for nm, body in SP.items():
    if body.startswith("cas:"):
        continue
    sp = V.parse_sched(body, D)
    if "path" in sp:
        ITEMS.append((f"{nm}|path", "path", {"path": sp["path"]}))
    else:
        V.expand_sched(sp, D)
        for m in args.sched_methods.split(","):
            V.make_method(m, PROFILE)
            ITEMS.append((f"{nm}|{m}", "sched", {"sp": sp, "method": m, "warm": not nm.endswith("!cold")}))
for nm, body in SP.items():
    if body.startswith("cas:"):
        assert FAM == "ouro", "cascade replay implemented for Ouro (no readout-section KV)"
        ab, th = body[4:].split("@")
        a, b = ab.split(">")
        pa = V.parse_sched(SP[a], D)["path"]
        bm = args.cascade_method or args.sched_methods.split(",")[0]
        ITEMS.append((f"{nm}|{a}>{b}:{bm}", "cascade", {"pathA": pa, "spB": V.parse_sched(SP[b], D), "method": bm,
                                                      "theta": float(th)}))
NR = 1 + len(ITEMS)

uids = SPLIT["roles"][args.split]
by_ds = {}
for u in sorted(uids, key=lambda u: stable_int(f"{C1F['seeds']['selection']}|order|{u}")):
    by_ds.setdefault(SPLIT["meta"][u]["ds"], []).append(u)
order = []
while any(by_ds.values()):
    for d in sorted(by_ds):
        if by_ds.get(d):
            order.append(by_ds[d].pop(0))
order = order[args.skip_problems:args.n_problems]
k_sh, n_sh = map(int, args.shard.split("/"))
mine = [u for u in order if stable_int(u) % n_sh == k_sh]
cfg = {k: v for k, v in vars(args).items() if k != "shard"}
cfg.update({"protocol": "corrop-v3-replay", "revision": spec.revision, "profile_sha": PROF_SHA, "runner_version": 1})
CH = config_hash(cfg)
store = UidStore(f"{RAW}/corrop/v3/{args.data}_{args.split}/{args.model}/{args.exp}_{args.tag}", CH)
todo = [u for u in mine if not store.is_done(u)]
print(json.dumps({"model": args.model, "items": [i[0] for i in ITEMS], "todo": len(todo), "store": store.root,
                  "config_hash": CH}), flush=True)
json.dump(cfg, open(f"{store.root}/config_{CH}.json", "w"), indent=1, sort_keys=True)
if not todo:
    print("ALLDONE (nothing to do)")
    sys.exit(0)

from loopfold.engine import Engine, Ctx, load_native  # noqa: E402

dt = {"fp32": torch.float32, "bf16": torch.bfloat16}[args.dtype]
model, tok = load_native(spec, depth=D, dtype=dt)
for p_ in model.parameters():
    p_.requires_grad_(False)
if FAM == "ouro":
    V.set_norm(model.model.norm.weight.float())
elif FAM == "huginn":
    V.set_norm(model.transformer.core_block[-1].norm_4.weight.float())
else:
    V.set_norm(None)
items = {}
for d in {SPLIT["meta"][u]["ds"] for u in todo}:
    for it in load(d):
        items[it["uid"]] = it
prepared, maxlen = [], 0
for u in todo:
    pi = SPLIT["positions"][u]
    sp_ = pi.get("ref_split") or ("discovery" if args.split in ("fit", "cal") else "heldout")
    ds = SPLIT["meta"][u]["ds"]
    ref = None
    for f in sorted(glob.glob(f"{RAW}/e01/{pi['ref_tag']}/{args.model}/d{D}/{ds}_{sp_}*.jsonl")):
        for l in open(f):
            if u in l:
                r = json.loads(l)
                if r["uid"] == u:
                    ref = r
    p_ids = build_prompt(tok, items[u], FAM)
    g_ids = list(ref["gen_ids"]) if ref.get("gen_ids") is not None else tok(ref["text"], add_special_tokens=False)["input_ids"]
    if len(p_ids) > args.max_prompt or len(g_ids) < 4:
        print("  skip", u, len(p_ids), len(g_ids))
        store.write(u, [], expected_rows=0, extra={"skipped": True, "P": len(p_ids), "G": len(g_ids)})
        continue
    n = min(args.ntok, len(g_ids) - 1)
    prepared.append((u, ref, p_ids, g_ids, n))
    maxlen = max(maxlen, len(p_ids) + n + 1)
if not prepared:
    print("ALLDONE (all skipped)")
    sys.exit(0)
T_eng = maxlen + 4
if getattr(model, "freqs_cis", None) is not None:
    T_eng = min(T_eng, model.freqs_cis.shape[1])
eng = Engine(spec, model, B=NR, T=T_eng, D=D)
CALLS = {}


def row_ctx(r, t):
    posids = torch.tensor([[t]], dtype=torch.long, device=eng.dev)
    ctx = Ctx("fill", rows=slice(r, r + 1), posids=posids, kmax=t + 1, contig=False)
    ctx.masks = eng._masks(ctx, 1)
    return ctx, posids, eng._pe(eng._dummy(1, 1), posids)


@torch.no_grad()
def pre_row(r, t, tok_id):
    ctx, posids, pe = row_ctx(r, t)
    h, e = eng.pre(torch.tensor([[tok_id]], device=eng.dev), posids, ctx, pe)
    if FAM == "huginn":
        h = eng.s0[r, t][None, None]
    return h[0, 0].float(), (None if e is None else e[0, 0]), (ctx, posids, pe)


def F_fill(r, t, e_t, cpp, name):
    ctx, posids, pe = cpp
    e = None if e_t is None else e_t.view(1, 1, -1)

    def F(i, X):
        assert X.shape[0] == 1, "fill-mode replay evaluates one lane per call"
        CALLS[name] = CALLS.get(name, 0) + 1
        WROTE[name].add(i)
        return eng.core(i, X.view(1, 1, -1).to(dt), e, posids, ctx, pe)[0].float()
    return F


def F_cand(t, e_t, name):
    def F(i, X):
        CALLS["ctl:" + name] = CALLS.get("ctl:" + name, 0) + 1
        return eng.cand_core(0, t, i, X.to(dt), e_t).float()
    return F


def readout_fill(h, cpp):
    ctx, posids, pe = cpp
    return eng.head(eng.post_hidden(h.view(1, 1, -1).to(dt), posids, ctx, pe)[0])[0].float()


def readout_cand(h, t):
    return eng.head(eng.cand_readout(0, t, h.view(1, -1).to(dt)))[0].float()


def run_item(kind, P, F, h0, readout):
    """-> (logits, final state, rounds)"""
    if kind == "path":
        x = V.run_path(F, h0, P["path"])
        return readout(x), x, len(P["path"])
    if kind == "sched":
        st = V.run_schedule(F, h0, D, P["sp"], [P["method"]], lambda n: V.make_method(n, PROFILE), warm=P["warm"])[P["method"]]
        return readout(st["final"]), st["final"], st["rounds"]
    xa = V.run_path(F, h0, P["pathA"])
    la = readout(xa)
    top2 = torch.log_softmax(la, -1).topk(2).values
    if float(top2[0] - top2[1]) >= P["theta"]:
        return la, xa, len(P["pathA"])
    st = V.run_schedule(F, h0, D, P["spB"], [P["method"]], lambda n: V.make_method(n, PROFILE))[P["method"]]
    return readout(st["final"]), st["final"], st["rounds"]


def kl_agree(lg, ref_lp):
    lp = torch.log_softmax(lg, -1)
    return float((ref_lp.exp() * (ref_lp - lp)).sum()), int(lp.argmax() == ref_lp.argmax())


def copy_fill(r, t, wrote):
    """Ouro: KV of depths not written at position t <- KV of the deepest written depth (cascade exits)."""
    if not wrote:
        return
    src = max(wrote)
    for i in range(D):
        if i not in wrote:
            eng.Kcore[:, i, r, :, t] = eng.Kcore[:, src, r, :, t]
            eng.Vcore[:, i, r, :, t] = eng.Vcore[:, src, r, :, t]


t_all = time.time()
for n_done, (u, ref, p_ids, g_ids, n) in enumerate(prepared):
    t0w = time.time()
    ids = p_ids + g_ids
    P0 = len(p_ids)
    if FAM == "huginn":
        for r in range(NR):
            eng.set_s0(r, ref["seed"])
    with torch.no_grad():
        eng.prefill(0, torch.tensor(ids[:P0], dtype=torch.long), depth=D)
        for r in range(1, NR):  # identical exact prompt cache for every item row
            for buf in (eng.Kpre, eng.Vpre, eng.Kpost, eng.Vpost):
                buf[:, r, :, :P0] = buf[:, 0, :, :P0]
            eng.Kcore[:, :, r, :, :P0] = eng.Kcore[:, :, 0, :, :P0]
            eng.Vcore[:, :, r, :, :P0] = eng.Vcore[:, :, 0, :, :P0]
    rows = []
    CALLS.clear()
    for k in range(n):
        t = P0 + k
        tid = ids[t]
        with torch.no_grad():
            h0, e0, cpp0 = pre_row(0, t, tid)
            x = h0
            ctx0, pos0, pe0 = cpp0
            for i in range(D):  # native reference row (writes all depths)
                x = eng.core(i, x.view(1, 1, -1).to(dt), None if e0 is None else e0.view(1, 1, -1), pos0, ctx0,
                             pe0)[0, 0].float()
            xnat = x
            ref_lp = torch.log_softmax(readout_fill(xnat, cpp0), -1)
            for ri, (name, kind, P) in enumerate(ITEMS, start=1):
                # exact-prefix control (row 0 committed native cache [0,t), no writes)
                lgc, xc, _ = run_item(kind, P, F_cand(t, e0, name), h0, lambda h: readout_cand(h, t))
                klc, agc = kl_agree(lgc, ref_lp)
                # approximate committed cache (row ri)
                h0r, e0r, cppr = pre_row(ri, t, tid)
                WROTE = {name: set()}
                lga, xa, rounds = run_item(kind, P, F_fill(ri, t, e0r, cppr, name), h0r, lambda h: readout_fill(h, cppr))
                if kind == "cascade":
                    copy_fill(ri, t, WROTE[name])
                kla, aga = kl_agree(lga, ref_lp)
                lw = sorted(WROTE[name])
                Ka = eng.Kcore[-1, lw, ri, :, t].float()
                Kn = eng.Kcore[-1, lw, 0, :, t].float()
                kvd = float((Ka - Kn).norm() / Kn.norm().clamp_min(1e-30)) if lw else None
                rows.append({"uid": u, "group": SPLIT["group"][u], "ds": SPLIT["meta"][u]["ds"], "model": args.model,
                             "item": name, "k": k, "pos": t, "rounds": rounds, "kl_approx": kla, "agree_approx": aga,
                             "kl_exact": klc, "agree_exact": agc,
                             "hid_err_approx": float((xa - xnat).norm() / xnat.norm()),
                             "hid_err_exact": float((xc - xnat).norm() / xnat.norm()), "kv_drift_lastlayer": kvd,
                             "depths_written": len(lw)})
        eng.pos[:] = t + 1
    m = store.write(u, rows, expected_rows=len(rows),
                    extra={"sec": round(time.time() - t0w, 2), "P": P0, "ntok": n, "calls": dict(CALLS),
                           "peak_alloc_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)})
    s = {}
    for rw in rows:
        e = s.setdefault(rw["item"], [0.0, 0.0, 0])
        e[0] += rw["kl_approx"]
        e[1] += rw["kl_exact"]
        e[2] += 1
    print(f"  {n_done + 1}/{len(prepared)} {u} P={P0} ntok={n} {m['sec']}s peak={m['peak_alloc_gb']}GB "
          + " ".join(f"{k_}:{v[0] / v[2]:.2e}/{v[1] / v[2]:.2e}" for k_, v in s.items()), flush=True)
print("ALLDONE", round(time.time() - t_all, 1))
