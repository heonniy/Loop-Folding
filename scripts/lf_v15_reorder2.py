# order only, nothing dropped (12-30): what the main table and the fixed 60 x 5 repeats need runs first. --write to apply
import glob, os, re, sys
Q = os.environ["LF_RAW"] + "/lf_v15/queue"; go = "--write" in sys.argv; n = {}


def new(b):
    if b.startswith("c8z_"): return ("c8_c2_" if b.endswith("ls12") else "c9y_") + b[4:]      # LoopSpec 1:2 on all items early, its vanilla late
    if re.match(r"c8_c[34]_", b): return "c9x_" + b[3:]                                        # secondary arms at B8 / B16
    return b


for f in sorted(glob.glob(Q + "/c[89]*.job")):
    b = os.path.basename(f)[:-4]; t = new(b)
    if t != b:
        n[t[:6]] = n.get(t[:6], 0) + 1
        if go:
            try: os.rename(f, f"{Q}/{t}.job")
            except FileNotFoundError: print("already taken", b)
src = Q + "/c9z_c4_ouro26t_gpqa_B4.job"; s = open(src).read(); a = "--arm full,p013,w0123,w013,d013a"; assert s.count(a) == 1 and "--sample" not in s      # all items of the one B4 cell whose 60-item accuracy looked off; the later job skips finished arms
s = s.replace(a, "--arm full,p013,w0123")
if go: t = Q + "/c8_c2_ouro26t_gpqa_B4core"; open(t + ".tmpw", "w").write(s); os.rename(t + ".tmpw", t + ".job")
print(n, s[-120:])
