"""
evaluate.py — train on the training split, grade on the held-out test split (Stage 5),
and run the experiments (Stage 6). Provided: you don't write this; you run it.

    python evaluate.py                 # the report card
    python evaluate.py --experiments   # plus Stage 6: scores.png, tradeoff.png and the table
"""
import math
import re
import statistics
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data import load_split
from spamfilter.bayes import SpamFilter
from spamfilter.metrics import confusion, rates


def grade(f, X, y):
    cm = confusion(y, [f.predict(x) for x in X])
    return cm, rates(cm)


def line(name, cm, r):
    nham = cm["fp"] + cm["tn"]
    return f"{name:22s} catch {100*r['catch_rate']:5.1f}%   false positives {cm['fp']:2d}/{nham} ({100*r['fp_rate']:.2f}%)"


def stage5(f, Xte, yte):
    cm, r = grade(f, Xte, yte)
    print(f"test set: {cm['tp'] + cm['fn']} spam, {cm['fp'] + cm['tn']} ham")
    print(cm)
    print(f"catch rate {100*r['catch_rate']:.1f}%   false-positive rate {100*r['fp_rate']:.2f}%")
    listed = lambda xs: sum(bool(re.search(r"^list-id:", x, re.I | re.M)) for x in xs) / len(xs)
    print(f"sent through a mailing list (List-Id header): {100*listed([x for x, y in zip(Xte, yte) if not y]):.0f}% of ham, "
          f"{100*listed([x for x, y in zip(Xte, yte) if y]):.0f}% of spam")
    missed = [x for x, y in zip(Xte, yte) if y and not f.predict(x)]
    if missed:
        print(f"missed spams sent through a mailing list: {round(listed(missed) * len(missed))} of {len(missed)}")
        print(f"\na missed spam (score {f.score(missed[0]):.4f}) — its 15 most interesting tokens:")
        for tok, p in f.explain(missed[0]):
            print(f"   {tok:24s} {p:.3f}")


def stage6(Xtr, ytr, Xte, yte, f):
    # (a) how sure is plain naive Bayes? (double=1: no deliberate push toward ham)
    plain = SpamFilter(double=1).fit(Xtr, ytr)
    def log10_odds(text):
        return sum(math.log10(p / (1 - p)) for _, p in plain.explain(text))
    L = [log10_odds(x) for x in Xte]
    print(f"\nplain naive Bayes (double=1): half the test messages get odds beyond 10^{statistics.median(abs(l) for l in L):.0f} : 1")
    sure = [(l, x, y) for l, x, y in zip(L, Xte, yte) if l < -10]
    print(f"odds of spam below 1 in 10^10: {len(sure)} messages, {sum(y for _, _, y in sure)} of them spam")
    for l, x, y in sure:
        if y:
            print(f"   log10 odds {l:6.1f}:", "  ".join(f"{t} {p:.2f}" for t, p in plain.explain(x)))
    plt.figure(figsize=(6.4, 3.6))
    plt.hist([l for l, y in zip(L, yte) if not y], bins=60, range=(-32, 32), color="#4c8bd6", label="ham")
    plt.hist([l for l, y in zip(L, yte) if y], bins=60, range=(-32, 32), color="#d65f4c", alpha=0.75, label="spam")
    plt.yscale("log"); plt.xlabel("log10 odds of spam (plain naive Bayes, 15 tokens)"); plt.ylabel("messages (log scale)")
    plt.legend(); plt.tight_layout(); plt.savefig("scores.png", dpi=110); plt.close()

    # (b) the threshold barely matters; the doubling is the real knob
    scores = [f.score(x) for x in Xte]
    print(f"\nGraham's filter: scores between 0.01 and 0.99: {sum(0.01 <= s <= 0.99 for s in scores)} of {len(scores)}")
    for t in (0.5, 0.9, 0.99):
        print(line(f"threshold {t}", *grade(SpamFilter(threshold=t).fit(Xtr, ytr), Xte, yte)))
    nham = sum(1 for y in yte if not y)
    pts = []
    for d in (1, 1.5, 2, 3, 4):
        cm, r = grade(SpamFilter(double=d).fit(Xtr, ytr), Xte, yte)
        print(line(f"double {d}", cm, r))
        pts.append((d, r["fp_rate"], r["catch_rate"]))
    plt.figure(figsize=(6.4, 3.6))
    plt.plot([p[0] for p in pts], [100*p[2] for p in pts], "o-", color="#d65f4c")
    for d, fp, c in pts:
        plt.annotate(f"{round(fp*nham)} FP", (d, 100*c), textcoords="offset points", xytext=(6, 4), fontsize=9)
    plt.xlim(0.7, 4.5); plt.ylim(70, 97); plt.xlabel("ham counts multiplied by (Graham: 2)"); plt.ylabel("catch rate (%)")
    plt.title("Weighting ham more trades caught spam for fewer false positives", fontsize=10)
    plt.tight_layout(); plt.savefig("tradeoff.png", dpi=110); plt.close()


def main():
    Xtr, ytr, Xte, yte = load_split()
    f = SpamFilter().fit(Xtr, ytr)
    print(f"trained on {len(Xtr)} messages; {len(f.table)} tokens have a probability\n")
    stage5(f, Xte, yte)
    if "--experiments" in sys.argv:
        stage6(Xtr, ytr, Xte, yte, f)
    else:
        print("\n(run `python evaluate.py --experiments` for the Stage 6 experiments)")


if __name__ == "__main__":
    main()
