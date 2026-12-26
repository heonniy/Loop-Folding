"""lf_v12_roll on the 'long' role: 48 composites of 6 unused train contexts joined by a blank line. The scored tokens are the same for every prefix length: positions 2048 .. 2048 + N of the composite.
LF_KEEP=<n>: the prefix is its first token plus the last n - 1 tokens before position 2048. Same arguments as lf_v12_roll.py, always with --P 2048."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lf_v12_roll as M  # noqa: E402
from loopfold import lf_v12_docs as LD, policy_v1_docs as PD  # noqa: E402
S = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../configs/lf_v12/splits/docs.json"))); K = int(os.environ.get("LF_KEEP", 2048)); g0 = M.get_docs
LD.install(); PD._CACHE["hotpot"] = H = PD.hotpot_docs()
for u in S["roles"]["nat"]["long"]: H[u] = {"text": "\n\n".join(H[m]["text"] for m in u[5:].split("+")), "titles": []}


def get_docs(*a, **k):
    d, sha = g0(*a, **k)
    for _, p, _ in d: assert len(p) == 2048, len(p)
    return [(u, (p[:1] + p[-(K - 1):] if K < 2048 else p), t) for u, p, t in d], sha


M.get_docs = get_docs; LD.install = lambda *a, **k: None
if __name__ == "__main__": M.main()
