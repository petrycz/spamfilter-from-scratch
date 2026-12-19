"""
metrics.py — grading the filter on mail it has never seen.

Follow GUIDE.md:
  Stage 5  ->  confusion, rates, rate_sd, zero_error_bound

Tests in tests/test_filter.py go green when they're done.
"""


def confusion(labels, predictions):
    """Counts {'tp', 'fp', 'tn', 'fn'}. Positive = predicted spam.
    tp: spam flagged, fp: ham flagged, tn: ham passed, fn: spam passed."""
    raise NotImplementedError("Stage 5")


def rates(cm):
    """{'catch_rate': tp/(tp+fn), 'fp_rate': fp/(fp+tn), 'precision': tp/(tp+fp)}
    (float('nan') when a denominator is 0)."""
    raise NotImplementedError("Stage 5")


def rate_sd(p, n):
    """Standard deviation of a rate measured on n messages when the true rate is p."""
    raise NotImplementedError("Stage 5")


def zero_error_bound(n, alpha=0.05):
    """The largest true error rate r for which 0 errors in n messages still has
    probability at least alpha: the r that solves (1 - r)**n = alpha."""
    raise NotImplementedError("Stage 5")
