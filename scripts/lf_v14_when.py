"""lf_v14 dependencies. python scripts/lf_v14_when.py '<wave>:<regex>[,<wave>:<regex>..]' <wave to submit> [HH:MM queue place]
waits until every job of the listed waves whose name matches has status 'done' (exit 0), then submits the next wave. A job that failed three times stops the chain and is written to when.log; nothing is submitted on partial data."""
import json, os, re, subprocess, sys, time
from lf_v14_heal import can  # memory failures are requeued there
Q = os.environ["LF_RAW"] + "/lf_v14/queue"; dep = [d.split(":", 1) for d in sys.argv[1].split(",")]; w = sys.argv[2]; say = lambda t: open(f"{Q}/when.log", "a").write(time.strftime("%H:%M:%S ") + f"{w}: {t}\n")  # noqa


def st(v, n):
    try: return json.load(open(f"{Q}/{v}/s/{n}.json"))
    except (OSError, ValueError): return {}


say(f"waits for {sys.argv[1]}")
while True:
    left, bad = [], []
    for v, r in dep:
        J = [json.loads(l)["name"] for l in open(f"configs/lf_v14/{v}.jobs") if l.strip()]; J = [n for n in J if re.search(r, n)]; assert J, (v, r)
        for n in J:
            s = st(v, n)
            if s.get("status") != "done": left.append(n)
            if s.get("status") == "failed" and s.get("attempts", 0) >= 3 and not can(v, n): bad.append(n)
    if bad: say(f"STOPPED, failed: {bad}"); raise SystemExit(1)
    if not left: break
    time.sleep(10)
subprocess.run(["bash", "scripts/lf_v14_submit.sh", w], check=True); go = f"{Q}/{w}/go"
if len(sys.argv) > 3: subprocess.run(["touch", "-d", time.strftime("%Y-%m-%d ") + sys.argv[3], go], check=True)
say("submitted")
