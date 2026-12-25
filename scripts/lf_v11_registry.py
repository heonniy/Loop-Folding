"""python scripts/lf_v11_registry.py -> configs/lf_v11/registry.json: every wave with its question, fixed controls, what would refute it and the decision taken, plus every arm string that was run"""
import glob, json, os
Q = {  # wave: (axis, question, refuted if, decision)
 "aud": ("S0", "A1-A6 of the V10 audit", "-", "findings/lf_v11_v10_audit.md"),
 "p14a": ("P 1.4B", "does a calibrated displacement at full size beat online memory", "worse than off", "size, not direction, is wrong: bound it"),
 "p14b": ("H 1.4B", "calibrated H on B's history", "no gain over B", "small gain without p2; predict p2 first"),
 "p14c": ("P 1.4B", "gain, norm restoration, feature sets", "no arm below B", "gain .25-.5, norm restoration kept"),
 "p2a": ("P all", "step bound cp against scalar gain, with and without memory; Huginn first / later windows", "cp not better than cg", "cp .2 with online memory; Huginn: first window only"),
 "p3a": ("P 2.6B, Huginn", "second round: bounds, memory size, whole-step bound", "no arm improves both panels", "2.6B cp .2, Huginn first window .5"),
 "pon": ("P all, no calibration", "pure online P: n, M, gain, signal, valid-slot shuffle", "shuffle equals the pairing", "fv (1.4B), fr (2.6B), n8raw (Huginn)"),
 "p4a": ("P Ouro", "why p2 prediction hurts without H: online or calibrated part, bounds", "-", "calibrated p2 feeds y3 into the next token's search target"),
 "p4b": ("P Ouro", "bound on the p3 step with p2 predicted", "no recovery of nat", "tp .3; p2 gain .5 (1.4B), online only (2.6B)"),
 "h14a": ("H 1.4B", "chain / intermediate / direct / final-only / e2-only x objectives", "e2 path adds nothing", "direct with e2"), "h26a": ("H 2.6B", "same", "same", "direct with e2; V10's orthogonal term still better"),
 "h14b": ("H 1.4B", "H with the softer p2", "-", "refit on the trace of the softer P"), "h26b": ("H 2.6B", "same", "-", "orthogonal term is required"),
 "h14c": ("H 1.4B", "refit H, identity, attention direction", "refit not better", "refit kept; attention direction harmful"), "h26c": ("H 2.6B", "same", "same", "orthogonal base + residual fit"),
 "h14d": ("H 1.4B", "orthogonal base plus calibrated residual", "residual adds nothing", "adds on nat"), "h26d": ("H 2.6B", "same", "same", "adds nothing beyond the orthogonal term"),
 "hUa": ("H Huginn", "calibrated correction, window-restricted copies", "no gain on nat", "all windows, gain .5"), "hUb": ("H Huginn", "K off, attention direction with the new P", "-", "dl .5 kept; attention direction helps sol"),
 "hUc": ("H Huginn", "size of the attention direction", "-", ".06-.1"), "hUd": ("H Huginn", "calibrated + attention direction", "not better than each alone", "complementary"), "hUe": ("H Huginn", "third round, controls: previous lane update and random direction", "controls equal", "controls lose the sol gain"),
 "e14": ("ext 128", "replication 1.4B", "CI upper > 0", "replicated"), "e26": ("ext 128", "replication 2.6B", "CI upper > 0", "replicated"), "eU": ("ext 128", "replication Huginn", "CI upper > 0", "replicated"),
 "q14": ("S6 2x2x2", "p2 x p3 x H, 1.4B", "no interaction", "findings/lf_v11_joint.md"), "q26": ("S6 2x2x2", "p2 x p3 x H, 2.6B", "no interaction", "findings/lf_v11_joint.md"), "qU": ("S6 2x2x2", "first-window P x later-window P x H, Huginn", "no interaction", "findings/lf_v11_joint.md"),
 "r14": ("S6 refit", "H refitted for every P condition, 1.4B", "refit changes the ordering", "findings/lf_v11_joint.md"), "r26": ("S6 refit", "same, 2.6B", "same", "findings/lf_v11_joint.md"),
 "kvx": ("S6 KV", "base lanes, computed and dropped, delayed write, response memory, both", "-", "separate table"), "lg2048": ("long", "prefix 2048, composites", "-", "report"), "lg512": ("long", "same scored tokens, prefix 512", "-", "report"),
 "rU": ("S6 refit", "same, Huginn", "same", "findings/lf_v11_joint.md"), "dU": ("S6 Huginn", "calibrated step at near / far distances of the first window; K off for the frozen R (after the freeze, not used for selection)", "-", "findings/lf_v11_joint.md"),
 "val": ("validation", "one pass, rule of scripts/lf_v11_select.py", "-", "configs/lf_v11/freeze.json"), "test": ("test", "frozen", "-", "RESULTS_LF_V11.md")}
R = {}
for f in sorted(glob.glob("configs/lf_v11/waves/*.json")):
    w = os.path.basename(f)[:-5]; c = json.load(open(f)); a, q, r, d = Q.get(w, ("?", "?", "?", "?")); R[w] = dict(axis=a, question=q, refuted_if=r, decision=d, role=c["role"], n_docs=c["n_docs"], control="base = V10's B in the same batches", arms={m: (v.get("arms", v)) for m, v in c["models"].items()})
json.dump(R, open("configs/lf_v11/registry.json", "w"), indent=1); print(len(R), "waves", sum(len(a) for w in R.values() for a in w["arms"].values()), "arms", [w for w in R if R[w]["axis"] == "?"])
