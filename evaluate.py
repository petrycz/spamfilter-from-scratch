"""
evaluate.py — train on the training split, grade on the held-out test split (Stage 5),
and run the experiments (Stage 6). Provided: you don't write this; you run it.

    python evaluate.py                 # the report card
    python evaluate.py --experiments   # plus Stage 6: scores.png, tradeoff.png and the tables
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data import load_split
from spamfilter.bayes import SpamFilter
from spamfilter.metrics import confusion, rates, rate_sd, zero_error_bound


def grade(f, X, y):
    cm = confusion(y, [f.predict(x) for x in X])
    return cm, rates(cm)


def line(name, cm, r):
    nspam, nham = cm["tp"] + cm["fn"], cm["fp"] + cm["tn"]
    return (f"{name:22s} catch {100*r['catch_rate']:5.1f}% ± {100*rate_sd(r['catch_rate'], nspam):.1f}"
            f"   false positives {cm['fp']:2d}/{nham} ({100*r['fp_rate']:.2f}%)")


def stage5(f, Xte, yte):
    cm, r = grade(f, Xte, yte)
    nspam, nham = cm["tp"] + cm["fn"], cm["fp"] + cm["tn"]
    print(f"test set: {nspam} spam, {nham} ham")
    print(cm)
    print(f"catch rate {100*r['catch_rate']:.1f}%  (± {100*rate_sd(r['catch_rate'], nspam):.1f} points, 1 SD)")
    print(f"false-positive rate {100*r['fp_rate']:.2f}%   precision {100*r['precision']:.2f}%")
    if cm["fp"] == 0:
        print(f"0 false positives in {nham}: the true rate could still be up to "
              f"{100*zero_error_bound(nham):.2f}%  (rule of three: {100*3/nham:.2f}%)")
    missed = [x for x, y in zip(Xte, yte) if y and not f.predict(x)]
    print(f"\na missed spam (score {f.score(missed[0]):.4f}) — its 15 most interesting tokens:")
    for tok, p in f.explain(missed[0]):
        print(f"   {tok:24s} {p:.3f}")


def stage6(Xtr, ytr, Xte, yte, f):
    # (a) where do the scores land?
    scores = [f.score(x) for x in Xte]
    middle = sum(0.01 <= s <= 0.99 for s in scores)
    print(f"\nscores between 0.01 and 0.99: {middle} of {len(scores)}")
    low = [y for s, y in zip(scores, yte) if s < 0.01]
    print(f"scores below 0.01: {len(low)} messages, {sum(low)} of them spam ({100*sum(low)/len(low):.1f}%)")
    plt.figure(figsize=(6.4, 3.6))
    plt.hist([s for s, y in zip(scores, yte) if not y], bins=50, range=(0, 1), color="#4c8bd6", label="ham")
    plt.hist([s for s, y in zip(scores, yte) if y], bins=50, range=(0, 1), color="#d65f4c", alpha=0.75, label="spam")
    plt.axvline(0.9, color="k", ls="--", lw=1)
    plt.yscale("log"); plt.xlabel("score = P(spam | message)"); plt.ylabel("messages (log scale)")
    plt.legend(); plt.tight_layout(); plt.savefig("scores.png", dpi=110); plt.close()

    # (b) the threshold barely matters; the doubling is the real knob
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

    # (c) take each fudge away and see what it was doing
    for name, f2 in [("Graham (all on)", SpamFilter()),
                     ("no clamps", SpamFilter(lo=1e-6, hi=1 - 1e-6)),
                     ("min_count 1", SpamFilter(min_count=1)),
                     ("unknown 0.5", SpamFilter(unknown=0.5)),
                     ("5 tokens", SpamFilter(n_interesting=5)),
                     ("all tokens", SpamFilter(n_interesting=10**9)),
                     ("all, double 1, unk 0.5", SpamFilter(n_interesting=10**9, double=1, unknown=0.5)),
                     ("top 15, double 1, unk 0.5", SpamFilter(double=1, unknown=0.5))]:
        print(line(name, *grade(f2.fit(Xtr, ytr), Xte, yte)))
    Xtr_b, _, Xte_b, _ = load_split(headers=False)
    print(line("body only", *grade(SpamFilter().fit(Xtr_b, ytr), Xte_b, yte)))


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
