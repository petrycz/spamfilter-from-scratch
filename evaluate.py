"""
evaluate.py — your capstone demo: train on the training split, grade on the test split,
then run the experiments. No test runs this file; you run it: python evaluate.py

Follow GUIDE.md:
  Stage 5  ->  main(): train, print the report card, explain a missed spam
  Stage 6  ->  the experiments: where the scores land, the threshold vs the doubling, ablations
"""
from data import load_split
from spamfilter.bayes import SpamFilter
from spamfilter.metrics import confusion, rates, rate_sd, zero_error_bound


def main():
    raise NotImplementedError("Stage 5: write me")


if __name__ == "__main__":
    main()
