"""lf_v10_roll on the 'long' role (configs/lf_v10/splits): 12 composites of never-used nat groups joined by a blank line, cut at the prefix.
Same arguments as lf_v10_roll.py. python scripts/lf_v10_long.py --split lf_v10 --role long --panel nat --P 2048 ..."""
import json
import os

import lf_v10_roll
from loopfold import policy_v1_docs as PD

S = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../configs/lf_v10/splits/docs.json")))
PD._CACHE["hotpot"] = H = PD.hotpot_docs()
for u in S["roles"]["nat"]["long"]:
    H[u] = {"text": "\n\n".join(H[m]["text"] for m in u[5:].split("+")), "titles": []}
if __name__ == "__main__":
    lf_v10_roll.main()
