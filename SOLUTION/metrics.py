"""Reference metrics: confusion counts, error rates, and what zero errors can tell you."""
import math


def confusion(labels, predictions):
    tp = fp = tn = fn = 0
    for y, yhat in zip(labels, predictions):
        if yhat and y:
            tp += 1
        elif yhat and not y:
            fp += 1
        elif not yhat and not y:
            tn += 1
        else:
            fn += 1
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn}


def rates(cm):
    spam, ham, flagged = cm["tp"] + cm["fn"], cm["fp"] + cm["tn"], cm["tp"] + cm["fp"]
    return {
        "catch_rate": cm["tp"] / spam if spam else float("nan"),
        "fp_rate": cm["fp"] / ham if ham else float("nan"),
        "precision": cm["tp"] / flagged if flagged else float("nan"),
    }


def rate_sd(p, n):
    """Standard deviation of a measured rate: (number of hits)/n, hits ~ Binomial(n, p)."""
    return math.sqrt(p * (1 - p) / n)


def zero_error_bound(n, alpha=0.05):
    """Largest true error rate r that still gives 0 errors in n tries with probability >= alpha:
    solve (1 - r)^n = alpha."""
    return 1 - alpha ** (1 / n)
