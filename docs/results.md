# Rescoring results

This file describes how we score the ASR candidates and what accuracy each model gets.
All numbers come from real runs (`results/accuracy.txt`, `results/compare.txt`).

## 1. Method

Dataset: `data/ua_asr_hypotheses_500.jsonl`. It has 500 records. Each record has a reference
and 8 candidates. The reference is always candidate 0.

For each of the 9 models (`score.py`):

1. Clean each candidate with `normalize()` (the same function as for the training corpus, see `docs/corpus.md`).
2. Compute `log10P = model.score(sent, bos=True, eos=True)`.
3. Compute perplexity = 10^(−log10P / N), where N is the number of words.
4. Select the candidate with the lowest perplexity.
5. Exact match: the selection is correct if `normalize(selected) == normalize(reference)`.

### Why we compare normalized text

The language model sees only normalized text. Some candidates differ from the reference
only in spaces around punctuation (for example `$ 2` and `$2`). After normalization they are identical.
This happens in 78 of the 500 records. The model cannot tell these variants apart, so we do not count them as errors.

### Ties

Sometimes different candidates get exactly the same perplexity. This happens mostly when their
misspelled words are all unknown to the model (`<unk>`), so they get the same probability.
The reference is always candidate 0, so taking the first minimum would always select it.
This would add correct answers for free. Instead, we break ties at random (seed 42).

## 2. Accuracy

Exact-match accuracy on 500 records:

| Order | 10% | 50% | 100% |
|---|---|---|---|
| 1-gram | 0.740 | 0.742 | 0.746 |
| 2-gram | 0.864 | 0.882 | 0.884 |
| 3-gram | 0.860 | 0.876 | 0.888 |

Corpus size for each split (from `docs/corpus.md`):

| Split | Sentences | Tokens |
|---|---|---|
| 10% | 525,105 | 8.16M |
| 50% | 2,625,525 | 40.76M |
| 100% | 5,251,050 | 81.47M |

### Ties per model

Number of records where different candidates share the lowest perplexity:

| Order | 10% | 50% | 100% |
|---|---|---|---|
| 1-gram | 17 | 5 | 2 |
| 2-gram | 20 | 8 | 4 |
| 3-gram | 19 | 8 | 3 |

Ties become rare as the corpus grows, because fewer words are unknown.

## 3. Are the differences real?

The test set has only 500 records, so one record is 0.2 points of accuracy.
To compare two models, we use the records where they disagree (McNemar exact test, `compare.py`).
If two models were equally good, these records would split about 50/50.

| Model A | Model B | Only A right | Only B right | p-value |
|---|---|---|---|---|
| 1gram_100 | 2gram_100 | 13 | 82 | < 0.001 |
| 2gram_10 | 3gram_10 | 8 | 6 | 0.791 |
| 2gram_100 | 3gram_100 | 8 | 10 | 0.815 |
| 2gram_10 | 2gram_100 | 15 | 25 | 0.154 |
| 3gram_10 | 3gram_100 | 14 | 28 | 0.044 |

## 4. Main observations

- **1-gram vs 2-gram:** the biggest difference (+12 to +14 points). It is clearly real (82 vs 13 records).
  A 1-gram model only checks if each word is common. A 2-gram model also checks if neighbouring words fit together.
- **2-gram vs 3-gram:** no real difference. The two models disagree on fewer than 20 records, and these split almost evenly.
  Possible reasons: data sparsity (most 3-grams are rare in our corpus) and short sentences (about 9 words on average).
- **Corpus size:** more data helps, but slowly. From 10% to 100% (10× more data), accuracy grows by
  +0.6 points (1-gram), +2.0 points (2-gram) and +2.8 points (3-gram).
  The gain is significant for 3-gram (p = 0.044), but not for 2-gram (p = 0.154).

## 5. How to reproduce

Run from the HW1 folder, in the `asr-lm` env, after `train.sh`:

```bash
python score.py | tee results/accuracy.txt
python compare.py | tee results/compare.txt
```

`score.py` also writes `results/<model>.jsonl`: one line per record, with the reference,
the selected candidate, whether it is correct, and all 8 perplexities.
