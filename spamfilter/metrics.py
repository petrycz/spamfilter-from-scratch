"""
metrics.py — grading the filter on mail it has never seen. Provided: you don't write this.

The math behind each function is in GUIDE.md, Stage 5:
  confusion, rates   the 2x2 table of right and wrong calls, and the rates read off it
  rate_sd            the typical error of a measured rate (Module 3, beat 14)
  zero_error_bound   what "0 false positives" still allows: the rule of three
"""
import math


def confusion(labels, predictions):
    """Counts {'tp', 'fp', 'tn', 'fn'}. Positive = predicted spam.
    tp: spam flagged, fp: ham flagged, tn: ham passed, fn: spam passed."""
    cm = {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
    for y, yhat in zip(labels, predictions):
        cm[("t" if bool(yhat) == bool(y) else "f") + ("p" if yhat else "n")] += 1
    return cm


def rates(cm):
    """catch rate tp/(tp+fn), false-positive rate fp/(fp+tn), precision tp/(tp+fp)."""
    div = lambda a, b: a / b if b else float("nan")
    return {
        "catch_rate": div(cm["tp"], cm["tp"] + cm["fn"]),
        "fp_rate": div(cm["fp"], cm["fp"] + cm["tn"]),
        "precision": div(cm["tp"], cm["tp"] + cm["fp"]),
    }


def rate_sd(p, n):
    """Standard deviation of a rate measured on n messages when the true rate is p:
    sqrt(p(1-p)/n). In practice p is the measured rate, plugged in for the unknown one."""
    return math.sqrt(p * (1 - p) / n)


def zero_error_bound(n, alpha=0.05):
    """The largest true error rate r for which 0 errors in n messages still has probability
    at least alpha: solve (1 - r)**n = alpha. About 3/n for alpha = 0.05."""
    return 1 - alpha ** (1 / n)
