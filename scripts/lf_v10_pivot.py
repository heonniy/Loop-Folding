"""compact view of the S2 / S2b tables: one row per candidate, dNLL x1e-4 (nat sol) for the three models -> analysis/lf_v10/pivot.txt. python scripts/lf_v10_pivot.py P H K W s2b"""
import json,sys
T=sys.argv[1:]
M=["ouro14t","ouro26t","huginn"]
import re
for t in T:
    d={};cl={}
    m=None
    for l in open(f"analysis/lf_v10/{t}.txt"):
        if l.startswith("## "): m=l.split()[1]; continue
        g=re.match(r"(\S+)\s+(\S+)\s+([+-][\d.]+)(\*?)\s*\[[^\]]*\] \| ([+-][\d.]+)(\*?)",l)
        if not g: continue
        k=(g[1],g[2]); d.setdefault(k,{})[m]=f"{float(g[3])*1e4:+5.0f}{g[4] or ' '}{float(g[5])*1e4:+5.0f}{g[6] or ' '}"
        c=re.search(r"\[(\w) (\w)\]",l); cl[k]=c[0] if c else ""
    print("=====",t,"x1e-4  1.4B nat/sol | 2.6B | Huginn")
    for k in sorted(d,key=lambda k:(cl[k],k)):
        print(f"{cl[k]:6}{k[0]:9}{k[1]:6}"+" | ".join(f"{d[k].get(x,'-'):>13}" for x in M))
