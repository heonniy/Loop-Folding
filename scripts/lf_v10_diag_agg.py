"""S1 summary (CPU): document means of per-token means -> analysis/lf_v10/diag.{json,txt}"""
import glob, json, os
import numpy as np
RAW = os.environ.get("LF_RAW", os.path.expanduser("~/lf_raw")); J = {}
for tag in sorted(os.listdir(f"{RAW}/lf_v10/diag")):
  if tag=="smoke": continue
  for m in ("ouro14t", "ouro26t", "huginn"):
      for p in ("nat", "sol"):
          F = [np.load(f) for f in sorted(glob.glob(f"{RAW}/lf_v10/diag/{tag}/{m}/{p}/d*.npz"))]
          if not F: continue
          G = {}
          for z in F:
              for k, s, c in zip(z["keys"], z["sum"], z["cnt"]):
                  n, w, i = k.split("\t"); g = w if m == "huginn" else "d" + i
                  for u, a, b in zip(z["uid"], s, c): q = G.setdefault((n, g), {}).setdefault(str(u), [0., 0.]); q[0] += a; q[1] += b
          for (n, g), v in G.items():
              x = np.array([a / b for a, b in v.values() if b > 0]);
              if len(x): J.setdefault(f"{tag}/{m}/{p}", {}).setdefault(n, {})[g] = [round(float(x.mean()), 4), round(float(x.std(ddof=1) / len(x) ** .5) if len(x) > 1 else 0., 4), len(x)]
os.makedirs("analysis/lf_v10", exist_ok=True); json.dump(J, open("analysis/lf_v10/diag.json", "w"), indent=0)
T = []
for k, v in J.items(): T.append(f"\n## {k}"); T += [f"{n:52s} " + "  ".join(f"{g} {q[0]:+.3f}±{q[1]:.3f}" for g, q in sorted(d.items())) for n, d in sorted(v.items())]
open("analysis/lf_v10/diag.txt", "w").write("\n".join(T) + "\n"); print(len(T), "lines")
