"""Second round (plan S2b). Writes configs/lf_v10/s2b.json BEFORE any of these arms is run: per cell the leading candidate of S2, the largest remaining
error, the ONE term that changes and the observation that would overturn the choice. 48 dev documents per panel. Arm names: P* H* K* at the base width
(J* = new P with H, KV or both), w* = one extra lane (control w0: the same lane, result dropped), z* = extra calls (diagnostic only)."""
import json
from lf_v10_jobs import B, LAY, M, body, refs
R = {
 "ouro14t/P": ("kvs50 (search by the previous token's V bank difference): -0.0026/+0.0021", "both displacement terms must be right together (exact both -0.039/-0.006, one alone ~0); direction, not gain", "the search signal of the memory (kv), then its weight, mask, memory length, agreement gain", "kv arm >= base on both panels, or the shuffled-search weight 0 arm equal to it"),
 "ouro14t/H": ("ab0_.25 -0.0024/+0.0039, ddp12 +0.005/+0.000: no gain", "direction of F3(z)-F3(x): true direction with predicted size -0.031*/-0.004, true size with predicted direction +0.10*/+0.04*", "source of the direction: real (z-x, F(z)-F(x)) pairs of previous tokens (dx=h); at base width only the gain / agreement gate of ab", "pairs not better than w0, or equal to their shuffled control: no transfer between tokens"),
 "ouro14t/K": ("gt0v -0.0044/+0.0007", "B(z)-B(x) itself: exact -0.022*/-0.018*, every cheap approximation ~0; middle layers and V carry most", "exact K, V one token late in the first call (dx=k); at base width gain and gate of the layer group", "dx=k not better than w0"),
 "ouro26t/P": ("kvs50 -0.0021/-0.0010", "panels disagree on step target; exact both terms -0.009*/-0.001", "search signal kv on the frozen one-step target (t=o)", "sign differs between panels at 48 documents"),
 "ouro26t/H": ("ab0_.5 (= frozen) and its mean-z variant +0.0002/-0.0009", "parallel component: a=.25 gives +0.018*/-0.014*, a panel trade-off; exact response -0.012/+0.000", "parallel gain a halved to .125; agreement gate; real pairs (dx=h)", "a=.125 still trades one panel for the other"),
 "ouro26t/K": ("gt1v -0.0042/+0.0037", "exact K, V -0.0175*/+0.0037: only nat can gain; V > K", "middle-layer V gain on top of the frozen dl .25; exact late write (dx=k)", "sol loses as much as nat gains"),
 "huginn/P": ("h1s50 -0.0013/-0.0002, rx8 -0.0006/-0.0007, t8g25", "all within 0.002; exact new inputs -0.017*/-0.003", "h1 search signal on the later windows, on the residual target, and on the frozen one-step target", "difference to base stays inside +-0.001"),
 "huginn/H": ("lap12 (attention sum direction, .125) -0.0018/-0.0068", "exact response at the last lane -0.018*/-0.010; observed pairs explain 1-3 % of d", "size of the attention direction (.06), cosine gate, last lane only; pairs taken at z itself (extra calls)", "sign reversal arm lan06 equally good, or random direction equal"),
 "huginn/K": ("rtid -0.0003/-0.0006, k100v100 +0.0005/-0.0016", "exact K, V at z only -0.0016/-0.0012: the adopted state z, not the response, limits this axis", "gain between .5 and 1, own-token residual on V", "all arms inside +-0.001: axis closed at this z"),
}
t = lambda m, k: "%d-%d" % ((lambda q: (q[k], q[k + 1] - 1))([1 + round(j * (LAY[m] - 1) / 3) for j in range(4)]))  # noqa
out, KV = {}, "f=kv:b=.5"
for m in M:
    A = {"base": body(m), **refs(m)}; a = lambda n, **k: A.__setitem__(n, body(m, **k))  # noqa
    if m[0] == "o":
        T_ = "tr" if m == "ouro14t" else "o"; Q = "tr" if T_ == "o" else "o"; pn = f"m:M=32:g=e:t={T_}:{KV}/d3"
        for n, x in dict(Pkv=pn, PkvQ=f"m:M=32:g=e:t={Q}:{KV}/d3", Pkv0=f"m:M=32:g=e:t={T_}/d3", PkvA=f"m:M=32:g=e:t=tr:{KV}", Pkv75=f"m:M=32:g=e:t={T_}:f=kv:b=.75/d3", PkvM64=f"m:M=64:g=e:t={T_}:{KV}/d3", Pkvn8=f"m:M=32:n=8:g=e:t={T_}:{KV}/d3", Pkvea=f"m:M=32:g=ea:t={T_}:{KV}/d3", Pat=f"m:M=32:g=e:t={T_}:f=at:b=.5/d3", Prp=f"m:M=32:g=e:t=rp:{KV}/d3",
                         zPtx=f"m:M=32:g=e:t=tx/d3", zPd=f"m:M=32:g=e:t={T_}:sw=d/d3", zPm=f"m:M=32:g=e:t={T_}:sw=m/d3", zPb=f"m:M=32:g=e:t={T_}:sw=b/d3").items(): a(n, P=x)
        if m == "ouro14t":
            Hn, Kn = "hx:A=ab:b=.25:ag=1/d3", f"kx:gk=0:gv=0:LG={t(m, 0)}:g2v=.25:g2k=0"
            a("Hab12", H="hx:A=ab:b=.125/d3"); a("Hab25", H="hx:A=ab:b=.25/d3"); a("Hdd6", H="hx:u=dd:gm=.06/d3"); a("Hag", P="m:M=32:g=e:t=tr/d3", H=Hn)
            a("Kt0v25", K=Kn); a("Kt0v50", K=f"kx:gk=0:gv=0:LG={t(m, 0)}:g2v=.5:g2k=0"); a("Kag", P="m:M=32:g=e:t=tr/d3", K="kx:gk=0:gv=.25:ag=1"); a("Kl0V", K="kx:gk=0:gv=0/V")
        else:
            Hn, Kn = "hx:A=ab:a=.125:b=.5/d3", f"kx:gk=.25:gv=.25:LG={t(m, 1)}:g2k=.25:g2v=.5"
            a("Ha12", H=Hn); a("Hb35", H="hx:A=ab:b=.35/d3"); a("Hm", H="hx:A=ab:b=.5:z=hm/d3"); a("Hag", P="m:M=32:g=e:t=o/d3", H="hx:A=ab:b=.5:ag=1/d3")
            a("Kt1v", K=f"kx:gk=0:gv=0:LG={t(m, 1)}:g2v=.5:g2k=0"); a("Kmix", K=Kn); a("Kag", P="m:M=32:g=e:t=o/d3", K="kx:gk=.25:gv=.25:ag=1"); a("Kk25v0", K="kx:gk=.25:gv=0")
        a("JH", P=pn, H=Hn); a("JK", P=pn, K=Kn); a("JHK", P=pn, H=Hn, K=Kn)
        # one extra lane: the previous token's depth 3 at its adopted input. K field empty where the exact write replaces it
        h0 = B[m][1]; rs = "hx:rs=tok:cap=1:M=%d%s/d3"; ab = "hx:A=ab:b=.5:rs=tok:cap=1:M=32/d3"
        a("w0", X="dx=0"); a("wK", K="", X="dx=k"); a("wKp", P=pn, K="", X="dx=k")
        a("wH8", H=rs % (8, ""), X="dx=h"); a("wH32", H=rs % (32, ""), X="dx=h"); a("wH1", H=rs % (32, ":rg=1"), X="dx=h"); a("wHsh", H=rs % (32, ":sh=1"), X="dx=h"); a("wHab", H=ab, X="dx=h")
        a("wHK", H=rs % (32, ""), K="", X="dx=kh"); a("wHKp", P=pn, H=rs % (32, ""), K="", X="dx=kh"); a("wKoff", P="", H="", K="", X="dx=k"); a("wHKoff", P="", H=rs % (32, ""), K="", X="dx=kh")
        if h0: a("wKh0", H="", K="", X="dx=k")
    else:
        h = "f=h1:b=.5"; E = "ex:.25&"; pn = f"m:M=32:g=e:{h}"; Hn, Kn = "hx:u=la:gm=.06", "kx:gk=.75:gv=.75"
        for n, x in dict(Ph1=pn, Ph1L=E + pn, Ph1o=E + "m:t=o:" + h, Ph1rx=f"m:M=32:g=e:t=rx:{h}", Prx8="m:t=rx", Ph1ea=f"m:M=32:g=ea:{h}", Pt8="m:M=8:g=.25", Prp="m:t=rp:M=32:g=e", Pkv=f"m:M=32:g=e:{KV}", PL8=E + "m:M=8", zPtx="m:M=32:g=e:t=tx", zPd="m:M=32:g=e:sw=d", zPm="m:M=32:g=e:sw=m", zPb="m:M=32:g=e:sw=b").items(): a(n, P=x)
        a("Hla6", H=Hn); a("Hla12", H="hx:u=la:gm=.125"); a("Hla12n", H="hx:u=la:gm=-.06"); a("Hrn6", H="hx:u=rn:gm=.06"); a("Hla12l", H="hx:u=la:gm=.125/la"); a("Hlacs", H="hx:u=la:gm=.25:cs=1"); a("Hrt25", H="hx:rs=tok:M=32:cap=.25"); a("zHz", H="hx:rs=tok:M=8:cap=1:src=z")
        a("K75", K=Kn); a("K100", K="kx:gk=1:gv=1"); a("Krcv", K="kx:rs=cur:rk=0"); a("Krtid", P="ex:.25&m:t=o", K="kx:rs=tok:id=1"); a("Kk25v100", K="kx:gk=.25:gv=1")
        a("JH", P=pn, H=Hn); a("JK", P=pn, K=Kn); a("JHK", P=pn, H=Hn, K=Kn); a("w0", X="pb=ext:.5"); a("wHK", H="hx:rs=cur", K="kx:rs=cur", X="pb=ext:.5"); a("wHKp", P=pn, H="hx:rs=cur", K="kx:rs=cur", X="pb=ext:.5")
    out[m] = dict(new=dict(P=pn, H=Hn, K=Kn), arms=A)
if __name__ == "__main__":
    json.dump(dict(rule=__doc__, tie_width=.0005, tie_order="B1 + B8 time, then extra memory", reasons={k: dict(zip(("lead", "remaining_error", "changed_term", "overturned_if"), v)) for k, v in R.items()}, models=out), open("configs/lf_v10/s2b.json", "w"), indent=1)
    print({m: len(v["arms"]) for m, v in out.items()})
