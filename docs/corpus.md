# Training corpus, preprocessing and language models

This file describes the data and the n-gram models for HW1 (ASR rescoring).
All numbers come from real runs.

## 1. Environment

- macOS, Apple M4 Pro.
- Homebrew: cmake 4.5.1, boost 1.92.0, eigen 5.0.1, zlib 1.4, bzip2 1.0.8.
- KenLM: built from source (https://github.com/kpu/kenlm) with cmake.
  The binaries `lmplz` and `build_binary` are in `kenlm/build/bin/`.
- Python 3.11.18 in the conda env `asr-lm`, with the `kenlm` module 0.2.0 (built from the same source).

## 2. Corpus

- Source: UberText 2.0 (https://lang.org.ua/en/ubertext/).
- Subcorpus: **news**, layer: **tokenized**.
  In this layer, each line is one sentence and punctuation is split into separate tokens.
- File: `ubertext.news.filter_rus_gcld+short.text_only.txt.bz2` (3.3 GB compressed).
- Full file: **126,172,038 lines**.

Why news: the evaluation dataset consists of news headlines (`ua_title_*`), so news text is the closest domain.

## 3. Sampling

The full file is too big for this task, so we use a 5% random sample.

### Why not the first N lines

The file is not in random order. To check this, we counted year mentions (2000–2023) in two samples:
the first 6M lines, and a 5% random sample of the whole file.

| Period | First 6M lines | Random 5% sample |
|---|---|---|
| 2000–2011 | 75.9% | 26.5% |
| 2014–2023 | 17.9% | 62.7% |
| Most mentioned year | 2009 | 2014 |
| 2022 | 0.3% | 3.3% |

The first lines are mostly news from 2006–2011. The whole corpus is mostly news from 2014–2021.
So the first N lines are a biased sample, and we use a random sample instead.

Note: even in the full corpus, 2023 has only 0.6% of the year mentions. Very recent events are not covered well.

Limitation of this check: the pattern `20[0-2][0-9]` also matches parts of longer numbers. It is a rough signal, but it is enough to compare the two samples.

### Sample

Each line is kept with probability 0.05 (awk, seed 42).
Result: **6,311,229 lines, 98,514,526 tokens** (before cleaning; this includes punctuation, empty lines and `*` separators).

## 4. Preprocessing

Script: `preprocess.py`. The same function `normalize()` is used for the corpus and for the ASR candidates,
so both sides are cleaned in the same way.

Steps:

1. Lowercase.
2. Unify apostrophes: `’`, `ʼ`, `‘` and `` ` `` become `'`.
3. Keep only word tokens. A word is a sequence of letters or digits. `'` and `-` are allowed only inside a word
   (`з'явилося`, `дніпро-1`). All punctuation and symbols are removed.
4. Drop lines that become empty (empty lines and `*` document separators).
5. Shuffle all sentences (seed 42) and write nested splits: the 10% split is part of the 50% split,
   and the 50% split is part of the 100% split.

Why these rules (based on the evaluation dataset, `data/ua_asr_hypotheses_500.jsonl`):

- The dataset writes numbers as digits (`4 країн`, `$2 млрд`), so digits are kept.
- The dataset has Latin words (`Apple`, `EURO`), so Latin letters are kept.
- The dataset uses two apostrophe types (`'` 243 times, `’` 36 times). The corpus uses only `'`. So all apostrophes are unified.
- Some headlines contain website symbols (`{Львів} ⇒ ≺{22.05.2019}≻`). They are removed.
- Some candidates contain the tokenization error `п ' ятирічний` (189 candidates, never in a reference).
  With our rules, it becomes two tokens `п ятирічний`, so the language model sees it as an error.

Example:

| Input | After `normalize()` |
|---|---|
| `Динамо підпише з Родрігешем п'ятирічний контракт` | `динамо підпише з родрігешем п'ятирічний контракт` |
| `Динамо підпише з Родрігешем п ' ятирічний контрокт` | `динамо підпише з родрігешем п ятирічний контрокт` |
| `ОФІЦІЙНО: Дніпро-1 $2 млрд` | `офіційно дніпро-1 2 млрд` |

## 5. Corpus size

| Split | Sentences | Tokens | Vocabulary |
|---|---|---|---|
| 10% | 525,105 | 8,160,086 | 342,255 |
| 50% | 2,625,525 | 40,755,781 | 776,778 |
| 100% | 5,251,050 | 81,470,323 | 1,104,333 |

From 6.31M sampled lines, about 1.06M lines were empty or `*` separators and were dropped.

## 6. Language models

Script: `train.sh`. For each split and each order (1, 2, 3), it runs `lmplz -o N` (default settings:
modified Kneser-Ney smoothing) and then `build_binary` (default probing format). 9 models in total.

### KenLM limitation for 1-gram models

`lmplz` can train a 1-gram model, but KenLM cannot load models with order below 2
(`kenlm/lm/model.cc:100`: "This ngram implementation assumes at least a bigram model").
This affects both `build_binary` and `kenlm.Model` in Python.

Fix: for 1-gram models, `train.sh` adds one unused bigram `</s> <s>` to the ARPA file.
This bigram is never queried, because a sentence never continues after `</s>`.
For every real word, KenLM backs off to the unigram probability, and the unigram backoff weights are 0.
So all scores are pure unigram scores.

Check: KenLM scores and manual sums of unigram log10 probabilities are identical
(for example, −23.0922 for `динамо підпише з родрігешем контракт` with `1gram_10`).

### N-gram counts

| Split | 1-grams | 2-grams | 3-grams |
|---|---|---|---|
| 10% | 342,258 | 3,456,485 | 6,215,479 |
| 50% | 776,781 | 11,832,797 | 26,211,275 |
| 100% | 1,104,336 | 19,649,729 | 47,711,455 |

(1-gram counts include `<unk>`, `<s>` and `</s>`, so they are 3 more than the vocabulary size.)

### Model size (`.binary`)

| Order | 10% | 50% | 100% |
|---|---|---|---|
| 1-gram | 15 MB | 33 MB | 48 MB |
| 2-gram | 74 MB | 236 MB | 385 MB |
| 3-gram | 200 MB | 754 MB | 1.3 GB |

## 7. How to reproduce

Run from the HW1 folder.

```bash
brew install cmake boost eigen zlib bzip2
git clone https://github.com/kpu/kenlm.git
mkdir -p kenlm/build && cd kenlm/build && cmake .. && make -j 8 && cd ../..

conda create -n asr-lm python=3.11 -y
conda activate asr-lm
pip install ./kenlm

mkdir -p data
curl -L -o data/news.txt.bz2 https://lang.org.ua/static/downloads/ubertext2.0/news/tokenized/ubertext.news.filter_rus_gcld+short.text_only.txt.bz2
bzcat data/news.txt.bz2 | awk 'BEGIN{srand(42)} rand() < 0.05' > data/news_sample.txt

python preprocess.py data/news_sample.txt data
bash train.sh
```

Year check (section 3):

```bash
bzcat data/news.txt.bz2 | head -n 6000000 | grep -oE '20[0-2][0-9]' | sort | uniq -c
bzcat data/news.txt.bz2 | awk 'BEGIN{srand(42)} rand() < 0.05' | grep -oE '20[0-2][0-9]' | sort | uniq -c
```
