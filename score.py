"""Rescore ASR candidates with each KenLM model and compute exact-match accuracy.

For each record: pick the candidate with the lowest perplexity, then compare it
with the reference after normalize() (the same cleaning as the training corpus).

Usage: python score.py
Output: accuracy tables on screen, selections in results/<model>.jsonl
"""
import json
import os
import random

import kenlm

from preprocess import normalize

DATA = "data/ua_asr_hypotheses_500.jsonl"
ORDERS = [1, 2, 3]
SIZES = [10, 50, 100]


def perplexity(model, sent):
    """Perplexity = 10^(-log10 P / N), N = number of words."""
    log10p = model.score(sent, bos=True, eos=True)
    return 10 ** (-log10p / len(sent.split()))


records = [json.loads(line) for line in open(DATA, encoding="utf-8")]
os.makedirs("results", exist_ok=True)
accuracy = {}

for size in SIZES:
    for n in ORDERS:
        name = f"{n}gram_{size}"
        model = kenlm.Model(f"models/{name}.binary")
        rng = random.Random(42)
        correct = 0
        ties = 0

        with open(f"results/{name}.jsonl", "w", encoding="utf-8") as out:
            for r in records:
                hyps = [normalize(h) for h in r["hypotheses"]]
                ref = normalize(r["reference"])
                ppl = [perplexity(model, h) for h in hyps]

                # The reference is always candidate 0, so taking the first minimum
                # would favour it. Break ties between different texts at random.
                best_ppl = min(ppl)
                tied = [i for i, p in enumerate(ppl) if p == best_ppl]
                if len({hyps[i] for i in tied}) > 1:
                    ties += 1
                best = rng.choice(tied)

                is_correct = hyps[best] == ref
                correct += is_correct
                out.write(json.dumps({
                    "utt_id": r["utt_id"],
                    "reference": ref,
                    "selected": hyps[best],
                    "correct": is_correct,
                    "perplexities": [round(p, 2) for p in ppl],
                }, ensure_ascii=False) + "\n")

        accuracy[(n, size)] = correct / len(records)
        print(f"{name}: accuracy {accuracy[(n, size)]:.3f}  ({correct}/{len(records)}), ties {ties}")
        del model

print("\nAccuracy by n-gram order (rows) and corpus size (columns)")
print("order  " + "  ".join(f"{s:>6}%" for s in SIZES))
for n in ORDERS:
    print(f"{n}-gram " + "  ".join(f"{accuracy[(n, s)]:7.3f}" for s in SIZES))
