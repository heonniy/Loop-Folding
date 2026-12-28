"""variants of a fitted predictor without a new fit: --s scales the predicted move, --nr 1 puts the prediction back on the norm sphere of the deepest known state.  python scripts/lf_v15_scale.py --model ouro14t --key P_f013a --s 1,.5 --nr 0,1"""
import argparse, torch
from loopfold.lf_v15_fold import COEF
ap = argparse.ArgumentParser(); [ap.add_argument("--" + k, default=d) for k, d in (("model", None), ("key", None), ("s", "1,.5"), ("nr", "0,1"))]; a = ap.parse_args(); f = f"{COEF}/{a.model}/{a.key}"
for s in a.s.split(","):
    for nr in a.nr.split(","):
        d = torch.load(f + ".pt", map_location="cpu", weights_only=True)
        for c in d["P"].values(): c["U"], c["mu"], c["nr"] = c["U"] * float(s), c["mu"] * float(s), int(nr)
        torch.save(d, f"{f}_s{s}n{nr}.pt"); print(f"{a.key}_s{s}n{nr}")
