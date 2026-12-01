"""Clean the UberText sample and make nested 10/50/100% training splits.

Usage: python preprocess.py data/news_sample.txt data
"""
import random
import re
import sys

APOSTROPHES = str.maketrans({"’": "'", "ʼ": "'", "‘": "'", "`": "'"})
# A word is letters/digits; ' and - are allowed only inside it (з'явилося, дніпро-1).
WORD = re.compile(r"\w+(?:['\-]\w+)*")


def normalize(text):
    """Lowercase, unify apostrophes, keep only word tokens (punctuation is dropped)."""
    text = text.lower().translate(APOSTROPHES)
    return " ".join(WORD.findall(text))


def main():
    src, out_dir = sys.argv[1], sys.argv[2]

    sentences = []
    with open(src, encoding="utf-8") as f:
        for line in f:
            sent = normalize(line)
            if sent:  # empty lines and "*" separators become empty and are skipped
                sentences.append(sent)

    random.seed(42)
    random.shuffle(sentences)

    for pct in (10, 50, 100):
        part = sentences[: len(sentences) * pct // 100]
        with open(f"{out_dir}/corpus_{pct}.txt", "w", encoding="utf-8") as f:
            f.write("\n".join(part) + "\n")
        tokens = sum(len(s.split()) for s in part)
        vocab = len({w for s in part for w in s.split()})
        print(f"{pct}%: {len(part)} sentences, {tokens} tokens, {vocab} vocab")


if __name__ == "__main__":
    main()
