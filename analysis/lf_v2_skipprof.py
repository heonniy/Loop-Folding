"""control profiles for the hidden commit correction (D4 models): 'skip' = every lane whose input was not exact inside its window returns its
committed input (the loop is dead: output = Xn_j, written as Y + 1*d - 1*u); 'skip_last' = only the last lane of the window.
If a fitted hidden correction is not better than this, its gain is loop skipping, not correction."""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import lf_v2_jobs as J  # noqa: E402
from loopfold import lf_v2_kv as LK  # noqa: E402

RAW = os.environ["LF_RAW"] + "/lf_v2"
print(LK.HFEATS)
iD, iU = LK.HFEATS.index("d"), LK.HFEATS.index("u")
for m in ("ouro14t", "ouro26t", "dory"):
    for sn, s, w in J.xsched(m):
        base = torch.load(f"{RAW}/profx/{m}_{sn}.pt", map_location="cpu", weights_only=False)["hid"]["all_layer"]
        A, B = torch.zeros_like(base), torch.zeros_like(base)
        a = 0
        for x in s.rstrip("+").split("/"):
            q = [int(v) for v in x.split(":")]
            W, K, S = q[0], q[1], q[2] if len(q) > 2 else q[0]
            for j in range(K, S):
                A[a + j + 1, :, iD], A[a + j + 1, :, iU] = 1, -1
            if S > K:
                B[a + S, :, iD], B[a + S, :, iU] = 1, -1
            a += S
        torch.save({"kv": {}, "hid": {"skip": A, "skip_last": B}}, f"{RAW}/profx/skip_{m}_{sn}.pt")
print("ok")
