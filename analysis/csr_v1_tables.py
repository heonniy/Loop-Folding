"""csr-v1 markdown tables from the committed aggregates -> results/csr_v1/tables.md (source of the numbers quoted in
findings/*.md and RESULTS_CSR_V1.md).

python analysis/csr_v1_tables.py [--root .]
"""
import argparse
import json
import math

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=".")
args = ap.parse_args()
R = f"{args.root}/results/csr_v1"
MODELS = ["huginn", "ouro14t", "ouro26t", "dory"]
FIN = json.load(open(f"{args.root}/configs/csr_v1/finalists.json"))["finalists"]
ARMS = ["scalar", "random_ctl", "common", "structural", "combined", "structural_damped", "combined_ret"]
out = []


def load(p):
    try:
        return json.load(open(f"{R}/{p}"))
    except OSError:
        return None


def f(x, d=3):
    if x is None:
        return "–"
    if isinstance(x, float) and (abs(x) < 1e-3 and x != 0 or abs(x) >= 1e4):
        return f"{x:.1e}"
    return f"{x:.{d}f}" if isinstance(x, float) else str(x)


def arm_of(m, meth):
    if meth == "jac":
        return "Jacobi"
    if meth == FIN[m]["prior"]:
        return "prior"
    return next((a for a, v in FIN[m]["arms"].items() if v == meth), meth)


# ---------------------------------------------------------------- T1
F1 = load("CSR1/csr1_fits.json")
if F1:
    out.append("## T1 CSR1 local residual (energy-weighted Σ‖T−Ad‖²/Σ‖T‖²; Jacobi = 1) — dev / test\n")
    out.append("| model | " + " | ".join(ARMS[:5]) + " | LOFO structural (S1) | LOFO common (C16) | pairs fit/dev/test |")
    out.append("|---|" + "---|" * 8)
    for m in MODELS:
        M = F1["models"][m]
        cells = []
        for a in ARMS[:5]:
            k = FIN[m]["arms"].get(a, "").replace("v3:csr_", "")
            e = M["fits"].get(k, {})
            cells.append(f"{f((e.get('dev') or {}).get('agg'))} / {f((e.get('test') or {}).get('agg'))} `{k}`")
        fam = {"huginn": "huginn", "ouro14t": "ouro", "ouro26t": "ouro", "dory": "dory"}[m]
        lo = [f((M["fits"].get(f"{a}_LOFO-{fam}", {}).get("test") or M["fits"].get(f"{a}_LOFO-{fam}", {}).get("dev") or {}).get("agg"))
              for a in ("S1", "C16")]
        out.append(f"| {m} | " + " | ".join(cells) + f" | {lo[0]} | {lo[1]} | {M['n_pairs']} |")
    out.append("\nstructure diagnostics (fit pairs, median): gain ‖T‖/‖d‖, cos(T,d), cos(T, J_skip d)\n")
    out.append("| model | gain | cos(T,d) | cos(T,Sd) |\n|---|---|---|---|")
    for m in MODELS:
        d = F1["models"][m]["diag"].get("fit") or {}
        out.append(f"| {m} | {f(d.get('gain_med'))} | {f(d.get('cos_Td_med'))} | {f(d.get('cos_TS_med'))} |")

# ---------------------------------------------------------------- T2
S2 = load("CSR2/csr2_surface.json")
if S2:
    out.append("\n## T2 CSR2 closed-loop window: paired vs Jacobi (same anchor, same S), pooled over windows/S (src = nat)\n")
    out.append("| model | arm | K | n | median Δlog10 KL (sameK) | frac better (sameK) | median Δlog10 KL vs Jacobi@K+1 | frac better vs K+1 |")
    out.append("|---|---|---|---|---|---|---|---|")
    for m in MODELS:
        P = S2.get(m, {}).get("paired", {})
        agg = {}
        for key, v in P.items():
            src, reg, W, mth, k, lab = key.split("|")
            if src != "nat" or v["n"] == 0:
                continue
            e = agg.setdefault((mth, int(k)), {"sameK": [], "Kplus1": []})
            e[lab].append(v)
        for (mth, k), e in sorted(agg.items(), key=lambda t: (arm_of(m, t[0][0]), t[0][1])):
            def pool(L, key):
                n = sum(x["n"] for x in L)
                return (sum(x[key] * x["n"] for x in L if x[key] is not None) / n) if n else None
            n = sum(x["n"] for x in e["sameK"])
            out.append(f"| {m} | {arm_of(m, mth)} | {k} | {n} | {f(pool(e['sameK'], 'dlog10kl_med'))} | {f(pool(e['sameK'], 'frac_better'))} | "
                       f"{f(pool(e['Kplus1'], 'dlog10kl_med'))} | {f(pool(e['Kplus1'], 'frac_better'))} |")
    out.append("\n### T2b safe stride: mean max feasible S (KL ≤ τ) in matched windows (Huginn W=8 at a = 0/16/24, D=4 models W=4 at a=0), src = nat\n")
    out.append("| model | region | arm | τ | K=1 | K=2 | K=3 | K=4 | frac S_max > K (K=2) | frac non-prefix (K=2) |")
    out.append("|---|---|---|---|---|---|---|---|---|---|")
    for m in MODELS:
        st = S2.get(m, {}).get("stride", {})
        Wr = "8" if m == "huginn" else "4"
        regs = ["a0", "a16", "a24"] if m == "huginn" else ["a0"]
        mets = sorted({k.split("|")[3] for k in st}, key=lambda x: arm_of(m, x))
        for reg in regs:
            for mth in mets:
                for tau in ("0.0001", "0.001", "top1"):
                    row, ext = [], {}
                    for k in (1, 2, 3, 4):
                        e = st.get(f"nat|{reg}|{Wr}|{mth}|{k}|{tau}")
                        row.append(f(e["smax_mean"], 2) if e else "–")
                        if k == 2 and e:
                            ext = e
                    if any(x != "–" for x in row):
                        out.append(f"| {m} | {reg} | {arm_of(m, mth)} | {tau} | " + " | ".join(row) +
                                   f" | {f(ext.get('frac_smax_gt_K'), 2)} | {f(ext.get('frac_nonprefix'), 2)} |")
    out.append("\n### T2c lane error after K rounds in matched windows (median max-lane post error; Huginn a=0 and a=16 W=8, D=4 models a=0 W=4)\n")
    out.append("| model | window | arm | K=1 | K=2 | K=3 | K=4 | fallback rate |\n|---|---|---|---|---|---|---|---|")
    for m in MODELS:
        LN = S2.get(m, {}).get("lane", {})
        wins = [("a0", "8"), ("a16", "8")] if m == "huginn" else [("a0", "4")]
        mets = sorted({k.split("|")[3] for k in LN}, key=lambda x: arm_of(m, x))
        for reg, Wr in wins:
            for mth in mets:
                row, fb = [], []
                for k in (1, 2, 3, 4):
                    e = LN.get(f"nat|{reg}|{Wr}|{mth}|{k}")
                    row.append(f(e["post_max_med"]) if e else "–")
                    if e:
                        fb.append(e["fallback_rate"])
                if any(x != "–" for x in row):
                    out.append(f"| {m} | {reg} W={Wr} | {arm_of(m, mth)} | " + " | ".join(row) + f" | {f(max(fb) if fb else None, 3)} |")
    out.append("\n### T2d skip-Jacobian validation on the real models (autograd, detached branches)\n")
    out.append("| model | n | max rel err vs autograd-frozen | median cos(J_skip v, J v) | median ‖J_skip v‖/‖J v‖ | true gain | skip gain |")
    out.append("|---|---|---|---|---|---|---|")
    for m in MODELS:
        v = S2.get(m, {}).get("skip_validation") or {}
        out.append(f"| {m} | {v.get('n')} | {f(v.get('rel_err_max'))} | {f(v.get('cos_skip_true_med'))} | {f(v.get('ratio_skip_true_med'))} | "
                   f"{f(v.get('gain_true_med'))} | {f(v.get('gain_skip_med'))} |")

# ---------------------------------------------------------------- T3
S3 = load("CSR3/csr3_recovery.json")
if S3:
    out.append("\n## T3 CSR3 recovery after a commit at depth b: median E_{b+l}/E_b (all b < D)\n")
    out.append("| model | source | n | l=1 | l=2 | l=3 | l=4 | l=8 | l=16 | l=24 | final/E_b | KL/E_b² | top-1 |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for m in MODELS:
        rec = S3.get(m, {}).get("recovery", {})
        keys = [k for k in rec if k.endswith("|ball") and not k.startswith("inj")]
        for k in sorted(keys):
            e = rec[k]
            src = k.rsplit("|", 1)[0]
            if src.startswith("commit|"):
                src = "commit " + arm_of(m, src.split("|", 1)[1])
            out.append(f"| {m} | {src} | {e['n']} | " + " | ".join(f(e.get(f"R{l}_med")) for l in (1, 2, 3, 4, 8, 16, 24)) +
                       f" | {f(e.get('Efinal_over_Eb_med'))} | {f(e.get('kl_over_Eb2_med'))} | {f(e.get('agree'))} |")
        out.append(f"| {m} | precision floor (zero injection, max KL) | | {f(S3.get(m, {}).get('floor_kl_max'))} |||||||||| |")
    out.append("\n### T3b fixed-norm injection (relative ε at depth b): median KL and E_final/E_b, pooled over b\n")
    out.append("| model | ε | dir | n | KL median | final/E_b | top-1 |\n|---|---|---|---|---|---|---|")
    for m in MODELS:
        rec = S3.get(m, {}).get("recovery", {})
        agg = {}
        for k, e in rec.items():
            if k.startswith("inj|") and not k.endswith("|ball"):
                _, eps, dn, b = k.split("|")
                agg.setdefault((eps, dn), []).append(e)
        for (eps, dn), L in sorted(agg.items()):
            n = sum(e["n"] for e in L)
            if not n or dn == "zero":
                continue
            kl = sorted((e["kl_med"], e["n"]) for e in L if e["kl_med"] is not None)
            med = None
            c = 0
            for v, w in kl:
                c += w
                if c >= n / 2:
                    med = v
                    break
            out.append(f"| {m} | {eps} | {dn} | {n} | {f(med)} | "
                       f"{f(sum((e['Efinal_over_Eb_med'] or 0) * e['n'] for e in L) / n)} | {f(sum((e['agree'] or 0) * e['n'] for e in L) / n)} |")

# ---------------------------------------------------------------- T4 KV
KV = load("KV/kv_mechanism.json")
if KV:
    out.append("\n## T4 CSR3-KV (BF16, own cache, 128 scored tokens/doc after a 256-token prompt)\n")
    for key in sorted(KV, key=lambda k: (MODELS.index(k.split("|")[0]), k)):
        T = KV[key]
        m, tg = key.split("|")
        out.append(f"\n### {m} — {tg}\n")
        out.append("| row | tokens | docs | mean KL | KL p99 | rel PPL [95% CI] | top-1 | rounds | mean bank K err | mean stale gap |")
        out.append("|---|---|---|---|---|---|---|---|---|---|")
        for r, e in T.items():
            if r.startswith("_"):
                continue
            ci = e.get("relppl_ci")
            kk = [x for x in (e.get("kv_k_med") or []) if x is not None]
            sg = [x for x in (e.get("stale_med") or []) if x is not None]
            out.append(f"| {r} | {e['n_tok']} | {e['n_doc']} | {f(e['kl_mean'])} | {f(e['kl_p99'])} | {f(e['relppl'], 4)}"
                       f"{' [' + f(ci[0], 4) + ', ' + f(ci[1], 4) + ']' if ci else ''} | {f(e['agree'])} | {f(e.get('rounds_mean'), 2)} | "
                       f"{f(sum(kk) / len(kk) if kk else None)} | {f(sum(sg) / len(sg) if sg else None)} |")
        x = T.get("_2x2", {})
        if x.get("n"):
            out.append(f"\n2×2 (n={x['n']} tokens): mean KL hidden-only {f(x['kl_mean']['hid'])}, KV-only {f(x['kl_mean']['kv'])}, "
                       f"joint {f(x['kl_mean']['joint'])}; mean ΔNLL hid {f(x['dnll_mean']['hid'])}, KV {f(x['dnll_mean']['kv'])}, "
                       f"joint {f(x['dnll_mean']['joint'])}; interaction (ΔNLL) {f(x['interaction_nll_mean'])}")
        fk = [(r, T[r].get("kl_after")) for r in ("SW", "FK", "FK_NKV", "FK_RA", "FK_B0", "FK_BM", "FK_BL", "FK_POST") if r in T]
        if fk:
            offs = ["0", "1", "2", "4", "8", "16", "32", "64"]
            out.append("\nKL after the single approximate token (offset 0 = the token itself): mean (fraction of tokens with KL > 1e-6)\n")
            out.append("| row | " + " | ".join(f"+{o}" for o in offs) + " |\n|---|" + "---|" * len(offs))
            for r, ka in fk:
                if ka:
                    out.append(f"| {r} | " + " | ".join(f"{f(ka[o]['mean'])} ({f(ka[o]['frac_gt_1e-6'], 2)})" if o in ka else "–" for o in offs) + " |")
        if T.get("APX", {}).get("kv_k_med"):
            out.append("\nper-bank median relative K error (APX / APX_RA / FK at k*): " +
                       "; ".join(f"{r}: [" + ", ".join(f(v, 3) for v in T[r]["kv_k_med"]) + "]" for r in ("APX", "APX_RA", "FK") if T.get(r, {}).get("kv_k_med")))

# ---------------------------------------------------------------- T5 CSR4
C4 = load("CSR4/csr4_owncache.json")
if C4:
    out.append("\n## T5 CSR4 own-cache reference PPL (BF16, full per-loop KV, teacher-forced 128 tokens/doc, fresh test)\n")
    out.append("| model | schedule | arm | method | docs | tokens | rel PPL [95% CI] | mean KL | KL p99 | top-1 | rounds/token |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for key in sorted(C4, key=lambda k: MODELS.index(k.split("|")[0])):
        m = key.split("|")[0]
        T = C4[key]
        for r in sorted(T, key=lambda r: (r.split("|")[0], arm_of(m, r.split("|")[1]) if r.count("|") == 2 else "")):
            e = T[r]
            p = r.split("|")
            if p[0] == "native":
                continue
            ci = e.get("relppl_ci")
            out.append(f"| {m} | {p[0]} | {arm_of(m, p[1])} | `{p[1]}` | {e['n_doc']} | {e['n_tok']} | {f(e['relppl'], 4)}"
                       f"{' [' + f(ci[0], 4) + ', ' + f(ci[1], 4) + ']' if ci else ''} | {f(e['kl_mean'])} | {f(e['kl_p99'])} | {f(e['agree'])} | {f(e['rounds'], 2)} |")

L = load("audit/csr_v1_ledger.json")
if L:
    out.append(f"\n## Ledger\n\nwall {L['wall_hours']} h, allocation {L['allocation_gpu_hours']} GPU-h (cap 80), occupied {L['occupied_gpu_hours']} GPU-h; "
               + "; ".join(f"{w}: {v['job_slot_hours']} slot-h {v['jobs']}" for w, v in L["waves"].items()))
open(f"{R}/tables.md", "w").write("# csr-v1 tables (generated by analysis/csr_v1_tables.py)\n\n" + "\n".join(out) + "\n")
print("\n".join(out))
