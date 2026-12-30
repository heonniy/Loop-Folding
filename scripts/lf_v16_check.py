"""V16 preflight and audit of exported main-run metadata (Python standard library only).

Run from the repository root. --emit prints one JSON array of launch contracts.
--observed checks the corresponding normalized trace summaries, not GPU values.
The runner must collect those independently, never by echoing --emit.
"""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "configs/lf_v16/plan.json"
TASKS = ROOT / "configs/lf_v15/tasks.json"
# Only the ordered list of MATH-500 IDs (no evaluation answers).
IDS = "fc41b7abf549af62910ceb48a07f451031e5dcb1884ad9ea5bf21b036268e78c"
MODELS = {"ouro14t": "ouro", "ouro26t": "ouro", "huginn": "huginn", "dory": "dory"}
METHODS = ["full_depth", "depth_reduction", "naive_parallel", "ours"]
FORBIDDEN = ("pipe", "ver", "rollback", "delay")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def canonical(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False)


def matrix(plan):
    scope = dict(version=16, dataset="math500", n=500, batches=[1, 4],
                 methods=METHODS, models=MODELS, decoding="greedy",
                 precision="bf16", max_new_tokens=8192,
                 **{k: False for k in FORBIDDEN})
    require(canonical({k: v for k, v in plan.items() if k != "profiles"}) == canonical(scope),
            "expected only MATH-500, B1/B4, four checkpoints, four methods, no SD/delay")
    profiles = plan["profiles"]
    require(set(profiles) == set(MODELS.values()), "one shared Ouro profile required")
    tasks = json.loads(TASKS.read_text(encoding="utf8"))["test"]["math500"]
    require(len(tasks) == len(set(tasks)) == 500 and
            hashlib.sha256(canonical(tasks).encode()).hexdigest() == IDS, "MATH-500 IDs changed")
    rows = []
    for model, family in MODELS.items():
        p = profiles[family]
        D, wins = p["depth"], p["windows"]
        require(type(D) is int and D == (32 if family == "huginn" else 4), model)
        require(wins[0] == [1, 1] and 1 < len(wins) < D, "invalid round count")
        if family != "huginn":
            require(wins == [[1, 1], [3, 3]], "D4 must use 1+3")
        require(p["memory"] in (16, 32) and p["topk"] in (4, 8) and p["ridge"] == .01,
                "invalid memory settings")
        expected = {"ouro": ("internal_plus_history", "intermediate"),
                    "huginn": ("first_history_then_carry", "calibrated"),
                    "dory": ("norm_preserving", "damped_response")}
        require((p["predictor"], p["hidden"]) == expected[family] and p["kv"] == "immediate",
                "unexpected P/H/K family")
        require(p["kv_rule"] in {"ouro": {"d2_ridge_d3_damped", "both_ridge", "d2_only"},
                                  "huginn": {"projection"}, "dory": {"calibrated_delta"}}[family],
                "invalid KV rule")
        fields = {"depth", "windows", "memory", "topk", "ridge", "predictor",
                  "hidden", "kv", "kv_rule"}
        extra = {"ouro": {"kv_rank", "d3_gain"},
                 "huginn": {"hidden_rank", "hidden_gain", "kv_gain"}, "dory": set()}
        require(set(p) == fields | extra[family], "missing fields or unexpected profile override")
        for name in extra[family]:
            require(type(p[name]) in (int, float) and 0 < p[name] < float("inf"),
                    f"{family}: disabled/invalid {name}")
        cursor = 0
        for width, stride in wins:
            require(type(width) is type(stride) is int and 1 <= stride <= width <= D - cursor,
                    f"{model}: invalid window at {cursor}")
            cursor += stride
        require(cursor == D, "Ours must cover the original depth")
        for method in METHODS:
            if method == "ours":
                ws = wins
                ops = {k: v for k, v in p.items() if k not in ("depth", "windows")}
            elif method == "naive_parallel":
                ws = [[w, 1] for w, _ in wins]
                ops = dict(predictor="constant", hidden="jacobi", kv="last_write")
            else:
                ws = [[1, 1]] * (D if method == "full_depth" else len(wins))
                ops = dict(predictor="off", hidden="off", kv="native")
            start, calls = 0, []
            for width, stride in ws:
                calls.append(list(range(start, start + width)))
                start += stride
            output_depth = calls[-1][-1] + 1 if method == "naive_parallel" else start
            for batch in plan["batches"]:
                rows.append(dict(dataset="math500", model=model, batch=batch, method=method,
                                 calls=calls, strides=[s for _, s in ws], output_depth=output_depth,
                                 ops=ops, **{k: False for k in FORBIDDEN}))
    require(len(rows) == 32, "expected 32 cells")
    return rows


def check(rows, expected):
    require(isinstance(rows, list) and sorted(map(canonical, rows)) == sorted(map(canonical, expected)),
            "unexpected main trace, flags, profile, repeated or missing cell")


def self_test(rows):
    i = next(i for i, row in enumerate(rows)
             if row["model"] == "ouro26t" and row["method"] == "ours")
    check(rows[::-1], rows)
    wrong = [rows[:-1], rows + [rows[0]]]
    for change in [dict(batch=8), dict(dataset="gpqa"), dict(method="w0123"),
                   dict(calls=[[0, 1, 2, 3, 3]]), dict(calls=[[0], [1, 3]]),
                   *[{k: True} for k in FORBIDDEN],
                   *[dict(ops={**rows[i]["ops"], k: v}) for k, v in
                     [("hidden", "off"), ("kv", "off"), ("predictor", "constant"), ("topk", 8 if rows[i]["ops"]["topk"] == 4 else 4)]]]:
        bad = deepcopy(rows)
        bad[i].update(change)
        wrong.append(bad)
    for bad in wrong:
        try:
            check(bad, rows)
        except ValueError:
            continue
        raise RuntimeError("mutation accepted")
    print(f"PASS: valid matrix, rejected {len(wrong)} mutations")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=PLAN)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--emit", action="store_true")
    mode.add_argument("--observed", type=Path)
    mode.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    expected = matrix(json.loads(args.plan.read_text(encoding="utf8")))
    if args.emit:
        print(json.dumps(expected, indent=2))
    elif args.self_test:
        self_test(expected)
    elif args.observed:
        check(json.loads(args.observed.read_text(encoding="utf8")), expected)
        print("PASS: 32 observed main trace summaries match the plan")
    else:
        print("PASS: MATH-500 IDs and 32 planned cells checked. No GPU execution verified.")
