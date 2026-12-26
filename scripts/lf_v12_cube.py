"""lf_v12 frozen test, the 2^3 cells against the all-off cell on the documents every cell has (256 per panel). Descriptive.   python scripts/lf_v12_cube.py -> analysis/lf_v12/cube_test.json"""
import json
from concurrent.futures import ProcessPoolExecutor as E
import numpy as np
from lf_v12_agg import load, boot, star
MAP = json.load(open("configs/lf_v12/waves/test.json"))["map"]


def one(k):
    m, p = k; L = load(["test", "test2"], m, p); S = MAP[m]["S"]; N = {"110": "N_P", "11V": "N", "11S": S}; C = {f"{a}{b}{h}": N.get(f"{a}{b}{h}", f"c{a}{b}{h}") for a in "01" for b in "01" for h in "0VS"}; us = sorted(L["c000"]); assert all(set(us) <= set(L[n]) for n in C.values()) and len(us) == 256
    den = np.array([L["c000"][u][0] for u in us]); r = np.array([L["c000"][u][1] for u in us]); return m, p, {c: boot(np.array([L[n][u][1] for u in us]) - r, den) for c, n in C.items()}


if __name__ == "__main__":
    out = {}
    with E(3) as ex:
        for m, p, r in ex.map(one, [(m, p) for m in MAP for p in ("nat", "sol")]): out.setdefault(m, {})[p] = r
    json.dump(out, open("analysis/lf_v12/cube_test.json", "w"), indent=1)
    for m, o in out.items(): print("##", m, "vs 000"); [print(c, star(o["nat"][c]), star(o["sol"][c])) for c in o["nat"]]
