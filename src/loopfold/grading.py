"""Answer extraction and scoring. Distinguishes correct / incorrect / invalid (no extractable answer) and
truncated (generation hit the output cap or context) so that invalid outputs are never silently counted as
wrong answers of a particular kind."""
from __future__ import annotations

import re
from fractions import Fraction

THINK_CLOSE = ["</think>", "</thinking>"]


def split_reasoning(text: str):
    """Return (final_part, think_closed: bool|None). None = no think tag at all."""
    for tag in THINK_CLOSE:
        if tag in text:
            return text.rsplit(tag, 1)[1], True
    if "<think>" in text:
        return text, False  # opened but never closed (usually truncated)
    return text, None


def last_boxed(text: str):
    """Content of the last \\boxed{...} / \\fbox{...} with balanced braces."""
    idx = max(text.rfind("\\boxed"), text.rfind("\\fbox"))
    if idx < 0:
        return None
    i = text.find("{", idx)
    if i < 0:
        m = re.match(r"\\boxed\s+([^\s$]+)", text[idx:])
        return m.group(1) if m else None
    depth, j = 0, i
    while j < len(text):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i + 1:j]
        j += 1
    return None


_ANS_PATTERNS = [r"[Ff]inal [Aa]nswer\s*(?:is|:)\s*\$?([^\n$]+)", r"[Aa]nswer\s*:\s*\$?([^\n$]+)",
                 r"answer is\s*\$?([^\n$]+)"]


def extract_math(text: str):
    """-> (answer_string or None, method)"""
    final, closed = split_reasoning(text)
    if closed is False:  # reasoning block never closed: no committed final answer
        return None, "unfinished_think"
    b = last_boxed(final)
    if b is not None:
        return b.strip(), "boxed_final"
    for pat in _ANS_PATTERNS:
        ms = re.findall(pat, final)
        if ms:
            return ms[-1].strip().rstrip("."), "answer_phrase"
    if closed:
        b = last_boxed(text)
        if b is not None:
            return b.strip(), "boxed_in_think"
    return None, "none"


def _clean_num(s: str) -> str:
    s = s.strip()
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\(?:mathrm|textbf|mathbf)\{([^}]*)\}", r"\1", s)
    s = s.replace("\\$", "").replace("$", "").replace("\\%", "").replace("%", "").replace("\\!", "")
    s = s.replace("\\,", "").replace("{,}", ",").replace(" ", "")
    if re.fullmatch(r"[+-]?\d{1,3}(,\d{3})+(\.\d+)?", s):  # thousands separators only
        s = s.replace(",", "")
    s = re.sub(r"^[a-zA-Z]\s*=", "", s)
    s = s.rstrip(".")
    s = re.sub(r"(dollars?|units?|cm|m|km|kg|g|hours?|minutes?|years?|°)$", "", s)
    return s


def parse_number(s: str):
    """Exact rational from a simple numeric answer string, else None."""
    if s is None:
        return None
    c = _clean_num(s)
    m = re.fullmatch(r"\\[dt]?frac\{(-?\d+)\}\{(-?\d+)\}", c)
    if m:
        return Fraction(int(m.group(1)), int(m.group(2)))
    m = re.fullmatch(r"(-?\d+)/(\d+)", c)
    if m and int(m.group(2)) != 0:
        return Fraction(int(m.group(1)), int(m.group(2)))
    m = re.fullmatch(r"[+]?(-?\d+(?:\.\d+)?)", c)
    if m:
        return Fraction(m.group(1))
    return None


def grade_int(text: str, gold: str):
    a, how = extract_math(text)
    if a is None:
        return {"status": "invalid", "pred": None, "how": how}
    v = parse_number(a)
    if v is None or v.denominator != 1:
        return {"status": "incorrect" if v is not None else "invalid_format", "pred": a, "how": how}
    return {"status": "correct" if int(v) == int(gold) else "incorrect", "pred": str(int(v)), "how": how}


def grade_num(text: str, gold: str):
    a, how = extract_math(text)
    if a is None:
        return {"status": "invalid", "pred": None, "how": how}
    v, g = parse_number(a), parse_number(str(gold))
    if v is None:
        return {"status": "invalid_format", "pred": a, "how": how}
    return {"status": "correct" if v == g else "incorrect", "pred": a, "how": how}


def grade_math(text: str, gold: str):
    a, how = extract_math(text)
    if a is None:
        return {"status": "invalid", "pred": None, "how": how}
    v, g = parse_number(a), parse_number(gold)
    if v is not None and g is not None:
        return {"status": "correct" if v == g else "incorrect", "pred": a, "how": how + "+num"}
    try:
        from math_verify import parse, verify
        ok = verify(parse("$" + gold + "$"), parse("$" + a + "$"))
    except Exception:
        ok = _norm_tex(a) == _norm_tex(gold)
    return {"status": "correct" if ok else "incorrect", "pred": a, "how": how + "+mv"}


def _norm_tex(s):
    s = s.replace(" ", "").replace("\\left", "").replace("\\right", "").replace("\\!", "")
    s = s.replace("dfrac", "frac").replace("tfrac", "frac").rstrip(".")
    return s


LETTERS = "ABCDEFGHIJ"


def extract_mcq(text: str, n_opt: int):
    """MMLU-Pro official-style extraction (answer is (X) -> Answer: X -> last standalone letter), on the
    post-reasoning part when a think block is present."""
    final, closed = split_reasoning(text)
    L = LETTERS[:n_opt]
    b = last_boxed(final)
    if b is not None:
        m = re.search(rf"\b([{L}])\b", b)
        if m:
            return m.group(1), "boxed"
    m = re.findall(rf"answer is \(?([{L}])\)?", final)
    if m:
        return m[-1], "answer_is"
    m = re.findall(rf"[aA]nswer:\s*\(?([{L}])\)?", final)
    if m:
        return m[-1], "answer_colon"
    if closed is not False:  # never fall back into an unfinished reasoning block
        m = re.search(rf"\b([{L}])\b(?!.*\b[{L}]\b)", final, flags=re.S)
        if m:
            return m.group(1), "last_letter"
    return None, "none"


def grade_mcq(text: str, gold_letter: str, n_opt: int):
    a, how = extract_mcq(text, n_opt)
    if a is None:
        return {"status": "invalid", "pred": None, "how": how}
    return {"status": "correct" if a == gold_letter else "incorrect", "pred": a, "how": how}


def grade(item: dict, text: str, finish_reason: str):
    k = item["kind"]
    if k == "int":
        r = grade_int(text, item["answer"])
    elif k == "num":
        r = grade_num(text, item["answer"])
    elif k == "math":
        r = grade_math(text, item["answer"])
    elif k == "mcq":
        r = grade_mcq(text, item["answer"], len(item["options"]))
    else:
        raise ValueError(k)
    r["truncated"] = finish_reason in ("len", "ctx")
    r["think_closed"] = split_reasoning(text)[1]
    r["correct"] = r["status"] == "correct"
    return r
