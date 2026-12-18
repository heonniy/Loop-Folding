"""lf_v4 Phase 4: final tables = fresh-test quality (lf_v4_agg --exp t) x exclusive-GPU timing (bench final_* eager and
finalc_* compiled) of the frozen finalists, per model and batch size.

Quality columns (test, KL vs native full depth): nat / sol / long (P=2048) KL, PPL ratio, top-1, final hidden error.
Timing columns per B in {1,2,4,8,16,32} at the short context (1024) and the long context: ms/token, tokens/s (= B*1000/ms),
speedup vs native at the same B, KV GB, OOM marks. Native rows have KL 0 by definition (reference).
python scripts/lf_v4_final_table.py --test analysis/lf_v4/t_test.json --bench results/lf_v4/bench --out analysis/lf_v4/final_table
"""
import argparse
import json
import os

ap = argparse.ArgumentParser()
ap.add_argument("--test", required=True)
ap.add_argument("--bench", required=True)
ap.add_argument("--finalists", default="configs/lf_v4/finalists/finalists.json")
ap.add_argument("--out", required=True)
args = ap.parse_args()
F = json.load(open(args.finalists))["models"]
T = json.load(open(args.test))
BS = [1, 2, 4, 8, 16, 32]
CTXL = {"huginn": 3072, "ouro14t": 4096, "ouro26t": 4096, "dory": 4096}
LXE = {"r12", "r10"}  # finalists whose deployed arm is lxe (frozen with the definition)
out, md = {}, []


def qual(m, tag, panel, long_):
    name = f"t_{m}_{tag}_{panel}{'L' if long_ else ''}"
    rows = [r for r in T if r["tag"] == name and r.get("done")]
    if not rows:
        return None
    want = "lxe" if tag in LXE else None
    r = next((x for x in rows if want and x["arm"] == want), None) or next((x for x in rows if x["arm"] != "lxe"), rows[0])
    return {k: r.get(k) for k in ("kl", "ppl", "top1", "hidf", "docs", "arm")} | {"ci": r["ci"]["kl"]}


for m, rows in F.items():
    bench = {}
    for kind in ("final", "finalc"):
        fn = f"{args.bench}/{kind}_{m}.json"
        if os.path.exists(fn):
            for r in json.load(open(fn)):
                bench[(kind, r["item"], r["ctx"], r["B"])] = r
    items = [("native", "nat", None)] + [(r["kind"], r["bench"].split("=")[0], r["tag"]) for r in rows]
    ent = {}
    md.append(f"\n## {m}\n")
    md.append("| method | kind | KL nat [CI] | KL sol | KL long | top1 nat | hid nat | " +
              " | ".join(f"B{b} ms (×)" for b in BS) + " | B32 tok/s | KV GB@B32 |")
    md.append("|" + "---|" * (8 + len(BS) + 1))
    for kind_, item, tag in items:
        q = {p: (qual(m, tag, p, False) if tag else None) for p in ("nat", "sol")}
        q["long"] = qual(m, tag, "nat", True) if tag else None
        tim = {}
        for bk in ("final", "finalc"):
            for ctx in (1024, CTXL[m]):
                for b in BS:
                    r = bench.get((bk, item, ctx, b))
                    nat = bench.get((bk, "nat", ctx, b))
                    if r is None:
                        continue
                    oom = bool(r.get("oom"))
                    tim[f"{bk}|{ctx}|{b}"] = {"ms": None if oom else r["ms"], "oom": oom,
                                              "tok_s": None if oom else b * 1000.0 / r["ms"],
                                              "x_native": None if oom or nat is None or nat.get("oom") else nat["ms"] / r["ms"],
                                              "kv_gb": None if oom else r["kv_bytes"] / 2 ** 30}
        ent[item] = {"kind": kind_, "tag": tag, "quality": q, "timing": tim}

        def cell(b, bk="finalc", ctx=1024):
            t = tim.get(f"{bk}|{ctx}|{b}")
            if t is None:
                return "—"
            if t["oom"]:
                return "OOM"
            return f"{t['ms']:.1f} ({t['x_native']:.2f})" if t["x_native"] else f"{t['ms']:.1f}"
        qn, qs, ql = q["nat"], q["sol"], q["long"]
        t32 = tim.get("finalc|1024|32", {})
        md.append(f"| {item} | {kind_} | " + (f"{qn['kl']:.2e} [{qn['ci'][0]:.1e}, {qn['ci'][1]:.1e}]" if qn else ("0 (ref)" if item == "nat" else "—"))
                  + (f" | {qs['kl']:.2e}" if qs else " | —")
                  + (f" | {ql['kl']:.2e}" if ql else " | —") + (f" | {qn['top1']:.3f} | {qn['hidf']:.3f}" if qn else " | — | —")
                  + " | " + " | ".join(cell(b) for b in BS)
                  + f" | {t32.get('tok_s') or 0:.0f} | {t32.get('kv_gb') or 0:.1f} |")
    out[m] = ent
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
json.dump(out, open(args.out + ".json", "w"), indent=1)
open(args.out + ".md", "w").write("# LF V4 final table (fresh test quality x exclusive-GPU timing; compiled submodules, ctx 1024)\n"
                                  "Timing cells: ms/token (speedup vs native at the same B). Native KL = 0 by definition.\n" + "\n".join(md) + "\n")
print("\n".join(md))
