# order only, nothing dropped: pending jobs first run Full, the sequential paths and the main candidate (roles fixed in frozen.json); other arms, full-set B2/B4 and further repeats go last
import glob,json,os,re,sys
Q=os.environ["LF_RAW"]+"/lf_v15/queue"; Z=json.load(open(os.path.expanduser("~/lf_c1f/configs/lf_v15/frozen.json"))); go="--write" in sys.argv; log=[]
core=lambda m:{"full",Z["main"][m]}|set(sum(Z["sequential"][m].values(),[]))
def put(name,s):
    if go: t=f"{Q}/{name}.tmpw"; open(t,"w").write(s); os.rename(t,f"{Q}/{name}.job")
def plan(b,s):
    if b.startswith("c1z"): return {"c7z"+b[3:]:s}
    if b.startswith("c5z"): return {"c8z"+b[3:]:s}
    if b.startswith("c5_"): return {b:s} if b.startswith("c5_1_") else {"c9"+b[2:]:s}
    m=re.search(r"--model (\S+)",s).group(1); A=re.search(r"--arm (\S+)",s).group(1); a=A.split(","); k=[x for x in a if x in core(m)]; r=[x for x in a if x not in core(m)]
    arm=lambda L:s.replace("--arm "+A,"--arm "+",".join(L)); B=int(re.search(r"--B (\d+)",s).group(1))
    if b.startswith("c4") and B in (2,4): return {b:arm(k).rstrip("\n")+" --sample 60\n","c9z_"+b:s}
    return dict({b:arm(k)},**({"c8_"+b:arm(r)} if r else {}))
n=0
for f in sorted(glob.glob(Q+"/c[1345]*.job")):
    b=os.path.basename(f)[:-4]; s=open(f).read(); P=plan(b,s)
    if P=={b:s}: continue
    if go:
        try: os.rename(f,f+".edit")
        except FileNotFoundError: print("already taken",b); continue
    for x,y in P.items(): put(x,y)
    if go: os.remove(f+".edit")
    n+=1
    if n%9==1: print(b,"=>",[(x,re.findall(r"--(?:arm|sample) \S+",y)) for x,y in P.items()])
print("changed",n)
