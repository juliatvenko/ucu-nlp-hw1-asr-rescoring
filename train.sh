#!/bin/bash
# Train 1/2/3-gram KenLM models on each corpus split (10/50/100%).
# Usage: bash train.sh   (run from the HW1 folder)
set -e
mkdir -p models

for pct in 10 50 100; do
  for n in 1 2 3; do
    arpa=models/${n}gram_$pct.arpa
    kenlm/build/bin/lmplz -o $n < data/corpus_$pct.txt > $arpa

    # KenLM cannot load models with order < 2 (lm/model.cc:100).
    # Add one unused bigram "</s> <s>" so the 1-gram model loads.
    # It is never queried, so all scores stay pure unigram scores.
    if [ $n -eq 1 ]; then
      awk '/^ngram 1=/ { print; print "ngram 2=1"; next }
           /^\\end\\/  { print "\\2-grams:"; print "-99\t</s> <s>"; print "" }
           { print }' $arpa > $arpa.tmp
      mv $arpa.tmp $arpa
    fi

    kenlm/build/bin/build_binary $arpa models/${n}gram_$pct.binary
  done
done

ls -lh models/
