"""reference solutions of MATH-500 (field `solution` of the pinned test file), used only for teacher-forced PPL after the freeze"""
import json
from .data import DATA


def solutions():
    return {f"math500/{r['unique_id']}": r["solution"].strip() for r in map(json.loads, open(f"{DATA}/HuggingFaceH4/MATH-500/test.jsonl"))}
