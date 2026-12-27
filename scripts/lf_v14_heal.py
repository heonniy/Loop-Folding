"""lf_v14: a job that failed three times on GPU memory gets a larger reservation and goes back to the queue, so one bad estimate cannot stop a chain.   python scripts/lf_v14_heal.py [--once]
Only memory failures are requeued (reservation x1.6, at most 125 GB); any other error stays failed. The command never changes. Log: queue/heal.log"""
import glob, json, os, sys, time
Q = os.environ["LF_RAW"] + "/lf_v14/queue"; TOP = 125


def jobs(w): return [json.loads(l) for l in open(f"configs/lf_v14/{w}.jobs") if l.strip()]
def oom(w, n):
    try: t = open(f"{Q}/{w}/s/{n}.log", errors="replace").read()[-6000:]
    except OSError: return False
    e = [l for l in t.split("\n") if "Error" in l]; return bool(e) and "OutOfMemory" in e[-1]
def can(w, n):
    """True if this failure will be requeued with more memory."""
    try: return oom(w, n) and any(j["name"] == n and j.get("mem", 60) < TOP for j in jobs(w))
    except OSError: return False


def heal(w):
    bad = []
    for j in jobs(w):
        f = f"{Q}/{w}/s/{j['name']}.json"
        try: s = json.load(open(f))
        except (OSError, ValueError): continue
        if s.get("status") == "failed" and s.get("attempts", 0) >= 3 and can(w, j["name"]): bad.append(j["name"])
    if not bad: return
    J = jobs(w); go = f"{Q}/{w}/go"; t = next((os.path.getmtime(p) for p in (go, go + ".fin") if os.path.exists(p)), time.time())
    for j in J:
        if j["name"] in bad: j["mem"] = min(TOP, round(max(j.get("mem", 60), 40) * 1.6))
    s = "".join(json.dumps(j) + "\n" for j in J); p = f"configs/lf_v14/{w}.jobs"; open(p + ".tmp", "w").write(s); os.replace(p + ".tmp", p)
    for n in bad: os.replace(f"{Q}/{w}/s/{n}.json", f"{Q}/{w}/s/{n}.json.old")
    open(go + ".tmp", "w").write(s); os.utime(go + ".tmp", (t, t)); os.replace(go + ".tmp", go)
    open(f"{Q}/heal.log", "a").write(time.strftime("%m-%d %H:%M:%S ") + f"{w}: " + ", ".join(f"{j['name']}->{j['mem']}GB" for j in J if j["name"] in bad) + "\n")


if __name__ == "__main__":
    while True:
        for d in glob.glob(Q + "/*/s"):
            w = d.split("/")[-2]
            if os.path.exists(f"configs/lf_v14/{w}.jobs") and not w.startswith(("smk", "k1")) or w in ("k1b", "k1c"): 
                try: heal(w)
                except OSError as e: print(w, e, flush=True)
        if "--once" in sys.argv: break
        time.sleep(20)
