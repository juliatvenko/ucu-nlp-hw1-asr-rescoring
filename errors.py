"""Error analysis: group wrong selections into simple types and show examples.

Types (selected candidate vs reference, after normalize()):
  split    - same words, but a word with '-' or ' was split into parts
             (for example "дніпро-1" -> "дніпро 1")
  longer   - the selection has more words (an extra or repeated word)
  shorter  - the selection has fewer words (a missing word)
  word     - same number of words, at least one word is different

Usage: python errors.py   (run after score.py)
"""
import json
import os
import re
from collections import Counter

MODELS = ["1gram_100", "2gram_100", "3gram_100"]
DATA = "data/ua_asr_hypotheses_500.jsonl"


def load(name):
    with open(f"results/{name}.jsonl", encoding="utf-8") as f:
        return {r["utt_id"]: r for r in map(json.loads, f)}


def error_type(ref, sel):
    if re.sub(r"[-']", " ", ref).split() == re.sub(r"[-']", " ", sel).split():
        return "split"
    if len(sel.split()) > len(ref.split()):
        return "longer"
    if len(sel.split()) < len(ref.split()):
        return "shorter"
    return "word"


def show(name, r):
    print(f"  {r['utt_id']} [{name}]")
    print(f"    reference: {r['reference']}  (ppl {r['perplexities'][0]})")
    print(f"    selected:  {r['selected']}  (ppl {min(r['perplexities'])})")


results = {name: load(name) for name in MODELS}

print("Error types per model")
for name in MODELS:
    errors = [r for r in results[name].values() if not r["correct"]]
    counts = Counter(error_type(r["reference"], r["selected"]) for r in errors)
    print(f"  {name}: {len(errors)} errors, {dict(counts.most_common())}")

wrong_in_all = [u for u in results[MODELS[0]] if all(not results[m][u]["correct"] for m in MODELS)]
print(f"\nWrong in all three 100% models: {len(wrong_in_all)}")

print("\nExamples of 3gram_100 errors")
errors = [r for r in results["3gram_100"].values() if not r["correct"]]
for t in ["split", "longer", "shorter", "word"]:
    print(f"\n== {t}")
    for r in [r for r in errors if error_type(r["reference"], r["selected"]) == t][:4]:
        show("3gram_100", r)

print("\nExamples where 2gram_100 is right and 1gram_100 is wrong")
fixed = [u for u in results["1gram_100"]
         if not results["1gram_100"][u]["correct"] and results["2gram_100"][u]["correct"]]
print(f"  {len(fixed)} records")
for u in fixed[:5]:
    show("1gram_100", results["1gram_100"][u])
    show("2gram_100", results["2gram_100"][u])

# Bonus: the same error types for the LLMs (results/<llm>.jsonl is written by bonus.py)
for llm in ["qwen", "mamay"]:
    if not os.path.exists(f"results/{llm}.jsonl"):
        continue
    llm_errors = [r for r in load(llm).values() if not r["correct"]]
    counts = Counter(error_type(r["reference"], r["selected"]) for r in llm_errors)
    print(f"\nLLM {llm}: {len(llm_errors)} errors, {dict(counts.most_common())}")
    for t in ["split", "longer", "shorter", "word"]:
        print(f"\n== {llm} {t}")
        for r in [r for r in llm_errors if error_type(r["reference"], r["selected"]) == t][:4]:
            show(llm, r)
