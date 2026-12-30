# order only, nothing dropped (12-30 09:35): run 1 of the fixed 60 repeats run 0 item by item, so repeats 2-4 move behind B2/B4 on all items (core arms first). --write to apply
import glob, json, os, re, sys
Q = os.environ["LF_RAW"] + "/lf_v15/queue"; go = "--write" in sys.argv; Z = json.load(open(os.path.dirname(os.path.abspath(__file__)) + "/../configs/lf_v15/frozen.json")); new = {}; mv = {}
for f in sorted(glob.glob(Q + "/c9z_c4_*.job")):
    b = os.path.basename(f)[:-4]; s = open(f).read(); m = re.search(r"--model (\S+)", s).group(1); A = re.search(r"--arm (\S+)", s).group(1); B = re.search(r"--B (\d+)", s).group(1); assert "--sample" not in s and B in "24"
    if (m, B) == ("ouro26t", "4") and "gpqa" in b: continue                                    # already queued as c8_c2_ouro26t_gpqa_B4core
    core = {"full", Z["main"][m]} | set(sum(Z["sequential"][m].values(), [])); g = "3" if m == "huginn" else "1" if B == "4" else "2"
    new[f"c8_d{g}_" + b[7:]] = s.replace("--arm " + A, "--arm " + ",".join(x for x in A.split(",") if x in core))
for f in sorted(glob.glob(Q + "/c9_[234]_*.job")): mv[f] = f"{Q}/c9yz_" + os.path.basename(f)[3:]
if go:
    for k, s in new.items(): open(f"{Q}/{k}.tmpw", "w").write(s); os.rename(f"{Q}/{k}.tmpw", f"{Q}/{k}.job")
    for f, t in mv.items():
        try: os.rename(f, t)
        except FileNotFoundError: print("already taken", f)
print(len(new), "core jobs,", len(mv), "repeats moved"); [print(k, re.search(r"--model.*", s).group(0)) for k, s in list(new.items())[::5]]
