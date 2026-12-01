"""Compare pairs of models on the same 500 sentences (McNemar exact test).

Only sentences where the two models disagree matter. If both models were
equally good, these disagreements would split about 50/50.

Usage: python compare.py   (run after score.py)
"""
import json
from math import comb

PAIRS = [
    ("1gram_100", "2gram_100"),
    ("2gram_10", "3gram_10"),
    ("2gram_100", "3gram_100"),
    ("2gram_10", "2gram_100"),
    ("3gram_10", "3gram_100"),
]


def load(name):
    with open(f"results/{name}.jsonl", encoding="utf-8") as f:
        return {r["utt_id"]: r["correct"] for r in map(json.loads, f)}


def mcnemar_p(b, c):
    """Two-sided exact McNemar p-value."""
    n, k = b + c, min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


print(f"{'model A':>10} {'model B':>10}  only A right  only B right  p-value")
for a, b in PAIRS:
    A, B = load(a), load(b)
    only_a = sum(A[k] and not B[k] for k in A)
    only_b = sum(B[k] and not A[k] for k in A)
    print(f"{a:>10} {b:>10}  {only_a:>12}  {only_b:>12}  {mcnemar_p(only_a, only_b):.3f}")
