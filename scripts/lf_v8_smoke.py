"""run the first job of (wave, model) with 2-4 documents and 8 tokens under tag/exp 'smoke' (never aggregated)"""
import re, subprocess, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lf_v8_jobs import lines  # noqa
w, m, t = sys.argv[1:4]; c = next(c for n, c, _ in lines(w) if n.startswith(f"{t}_{m}_"))
if "kvfork" in c: c = re.sub(r"--n_docs \d+", "--n_docs 2", re.sub(r"--npos \d+", "--npos 1 --fut 6 --role dev --tag smoke", c)); os.environ["LF_RAW"] += "/smoke_v8"
else: c = re.sub(r"--exp \w+", "--exp smoke", re.sub(r"--n_docs \d+", "--n_docs 3", c)) + " --N 9"
sys.exit(subprocess.call(f"{os.environ['LF_PY_KVP']} {c}", shell=True))
