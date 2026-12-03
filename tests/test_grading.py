"""Hand-checked grading fixtures (CPU). Run: python tests/test_grading.py"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from loopfold.grading import grade  # noqa: E402

I = {"kind": "int", "answer": "83"}
N = {"kind": "num", "answer": "18"}
M = {"kind": "math", "answer": "\\frac{14}{3}"}
Q = {"kind": "mcq", "answer": "C", "options": list("abcdefghij")}
CASES = [
    (I, "so the count is \\boxed{83}.", "stop", "correct"),
    (I, "... \\boxed{83.0}", "stop", "correct"),
    (I, "<think>maybe \\boxed{80}</think> The answer is \\boxed{83}", "stop", "correct"),
    (I, "<think>maybe \\boxed{83} hmm wait", "len", "invalid"),              # truncated, unfinished think
    (I, "I think it is 83 but not sure", "stop", "invalid"),                 # no committed format
    (I, "\\boxed{8,3}", "stop", "invalid_format"),                             # not a thousands separator
    (I, "\\boxed{1,083}", "stop", "incorrect"),
    (I, "\\boxed{x=83}", "stop", "correct"),
    (I, "\\boxed{\\frac{1}{2}}", "stop", "incorrect"),
    (I, "\\boxed{n}", "stop", "invalid_format"),
    (N, "Answer: 18", "stop", "correct"),
    (N, "She makes \\boxed{\\$18}", "stop", "correct"),
    (N, "\\boxed{18.00}", "stop", "correct"),
    (N, "\\boxed{18 dollars}", "stop", "correct"),
    (N, "\\boxed{19}", "stop", "incorrect"),
    (M, "\\boxed{\\dfrac{14}{3}}", "stop", "correct"),
    (M, "\\boxed{14/3}", "stop", "correct"),
    (M, "\\boxed{4\\frac{2}{3}}", "stop", "correct"),
    (M, "\\boxed{\\frac{3}{14}}", "stop", "incorrect"),
    (Q, "Let's think. ... The answer is (C).", "stop", "correct"),
    (Q, "Answer: D", "stop", "incorrect"),
    (Q, "<think>it could be C</think>\nThe answer is (B)", "stop", "incorrect"),
    (Q, "<think>it could be C ...", "len", "invalid"),
    (Q, "\\boxed{C}", "stop", "correct"),
    (Q, "no idea", "stop", "invalid"),
]
fails = 0
for item, text, reason, want in CASES:
    r = grade(item, text, reason)
    ok = r["status"] == want
    fails += not ok
    print(("OK  " if ok else "FAIL"), want, r["status"], r["pred"], r["how"], repr(text[:50]))
print("fails", fails)
sys.exit(1 if fails else 0)
