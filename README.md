# HW1: Rescoring Ukrainian ASR hypotheses with n-gram language models

We train 1-, 2- and 3-gram language models with KenLM on UberText news,
score 8 ASR candidates per sentence with perplexity, and select the candidate with the lowest perplexity.
The report is in `report/report.pdf`.

## Results

Exact-match accuracy on 500 records:

| Order | 10% corpus | 50% corpus | 100% corpus |
|---|---|---|---|
| 1-gram | 0.740 | 0.742 | 0.746 |
| 2-gram | 0.864 | 0.882 | 0.884 |
| 3-gram | 0.860 | 0.876 | 0.888 |

More details: `docs/corpus.md` (data and models), `docs/results.md` (method and results), `results/` (raw outputs).

## Files

| File | What it does |
|---|---|
| `preprocess.py` | Cleans the corpus (`normalize()`) and writes shuffled nested splits 10/50/100% |
| `train.sh` | Trains 9 KenLM models (`lmplz`) and converts them to binary (`build_binary`) |
| `score.py` | Scores the candidates, selects the lowest perplexity, computes exact-match accuracy |
| `compare.py` | Compares pairs of models (McNemar exact test) |
| `errors.py` | Groups errors into types and prints examples |
| `bonus.py` | Compares KenLM with an LLM (Qwen2.5-1.5B or MamayLM-Gemma-3-4B): accuracy, speed, memory |
| `export_errors.py` | Writes the errors of KenLM 3gram_100 and the LLMs to `results/errors.xlsx` |
| `data/ua_asr_hypotheses_500.jsonl` | Evaluation set: 500 records, a reference and 8 candidates each |

Large files (corpus, models) are not in the repository. The steps below recreate them.

## How to reproduce

Tested on macOS (Apple M4 Pro). Run all commands from this folder.

### 1. Build KenLM

```bash
brew install cmake boost eigen zlib bzip2
git clone https://github.com/kpu/kenlm.git
mkdir -p kenlm/build && cd kenlm/build && cmake .. && make -j 8 && cd ../..
```

### 2. Python environment

```bash
conda create -n asr-lm python=3.11 -y
conda activate asr-lm
pip install ./kenlm
pip install torch transformers   # only for bonus.py
pip install openpyxl             # only for export_errors.py
```

### 3. Corpus

Download UberText 2.0 news (tokenized, 3.3 GB) and take a 5% random sample:

```bash
mkdir -p data
curl -L -o data/news.txt.bz2 https://lang.org.ua/static/downloads/ubertext2.0/news/tokenized/ubertext.news.filter_rus_gcld+short.text_only.txt.bz2
bzcat data/news.txt.bz2 | awk 'BEGIN{srand(42)} rand() < 0.05' > data/news_sample.txt
python preprocess.py data/news_sample.txt data
```

### 4. Train the models

```bash
bash train.sh
```

### 5. Evaluate

```bash
python score.py | tee results/accuracy.txt
python compare.py | tee results/compare.txt
python errors.py | tee results/errors.txt
python bonus.py qwen | tee results/bonus.txt
python bonus.py mamay | tee results/bonus_mamay.txt
python export_errors.py
```

### 6. Build the report

```bash
cd report && tectonic report.tex
```

## Notes

- KenLM cannot load models with order below 2. `train.sh` adds one unused bigram to each 1-gram model,
  so KenLM can load it. The scores stay pure unigram scores (see `docs/corpus.md`).
- A selection is correct if it equals the reference after `normalize()`.
  Ties between different candidates are broken at random (seed 42), because the reference is always candidate 0.
