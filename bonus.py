"""Bonus: compare KenLM (3gram_100) with a small LLM on the same rescoring task.

Both models score the same normalized candidates with the same rule:
perplexity = 10^(-log10 P / N), N = number of words; lowest perplexity wins;
ties are broken at random (seed 42).

Usage: python bonus.py   (run alone, so the timings are not disturbed)
"""
import json
import math
import os
import random
import resource
import time

import kenlm
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from preprocess import normalize

DATA = "data/ua_asr_hypotheses_500.jsonl"
KENLM_MODEL = "models/3gram_100.binary"
LLM = "Qwen/Qwen2.5-1.5B"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

records = [json.loads(line) for line in open(DATA, encoding="utf-8")]


def accuracy(log10p, out_path=None):
    """Select the lowest-perplexity candidate per record; return exact-match accuracy.

    Also counts scores that are NaN or inf (a sign of a numeric problem).
    If out_path is given, writes the selections in the same format as score.py.
    """
    rng = random.Random(42)
    correct = 0
    rows = []
    global non_finite
    non_finite = 0
    for r in records:
        hyps = [normalize(h) for h in r["hypotheses"]]
        ref = normalize(r["reference"])
        scores = [log10p(h) for h in hyps]
        non_finite += sum(not math.isfinite(s) for s in scores)
        ppl = [10 ** (-s / len(h.split())) for s, h in zip(scores, hyps)]
        tied = [i for i, p in enumerate(ppl) if p == min(ppl)]
        best = rng.choice(tied)
        correct += hyps[best] == ref
        rows.append({"utt_id": r["utt_id"], "reference": ref, "selected": hyps[best],
                     "correct": hyps[best] == ref, "perplexities": [round(p, 2) for p in ppl]})
    if out_path:
        with open(out_path, "w", encoding="utf-8") as out:
            for row in rows:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
    return correct / len(records)


def peak_rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20  # bytes on macOS


def report(name, load_s, run_s, acc, size_mb):
    n = sum(len(r["hypotheses"]) for r in records)
    print(f"{name}: accuracy {acc:.3f} | load {load_s:.2f} s | scoring {run_s:.3f} s "
          f"({1000 * run_s / n:.2f} ms/sentence) | model {size_mb:.0f} MB | "
          f"process peak RSS {peak_rss_mb():.0f} MB")


# KenLM
t = time.perf_counter()
lm = kenlm.Model(KENLM_MODEL)
load_s = time.perf_counter() - t
t = time.perf_counter()
acc = accuracy(lambda s: lm.score(s, bos=True, eos=True))
run_s = time.perf_counter() - t
report("KenLM 3gram_100", load_s, run_s, acc, os.path.getsize(KENLM_MODEL) / 2**20)

# LLM
t = time.perf_counter()
tok = AutoTokenizer.from_pretrained(LLM)
model = AutoModelForCausalLM.from_pretrained(LLM, dtype=torch.float16).to(DEVICE).eval()
load_s = time.perf_counter() - t
weights_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / 2**20


def llm_log10p(sent):
    """log10 P(sentence), with an end-of-text token on both sides (like bos/eos in KenLM)."""
    ids = [tok.eos_token_id] + tok(sent).input_ids + [tok.eos_token_id]
    ids = torch.tensor([ids], device=DEVICE)
    with torch.no_grad():
        logits = model(ids).logits[0, :-1].float()
    logp = torch.log_softmax(logits, dim=-1).gather(1, ids[0, 1:, None]).sum().item()
    return logp / math.log(10)


t = time.perf_counter()
acc = accuracy(llm_log10p, "results/llm.jsonl")
run_s = time.perf_counter() - t
report(f"LLM {LLM} ({DEVICE}, fp16)", load_s, run_s, acc, weights_mb)
print(f"LLM scores that are NaN or inf: {non_finite} of {sum(len(r['hypotheses']) for r in records)}")
