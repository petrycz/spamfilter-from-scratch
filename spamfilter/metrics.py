"""
metrics.py — grading the filter on mail it has never seen. Provided: you don't write this.
See GUIDE.md, Stage 5.
"""


def confusion(labels, predictions):
    """Counts {'tp', 'fp', 'tn', 'fn'}. Positive = predicted spam.
    tp: spam flagged, fp: ham flagged, tn: ham passed, fn: spam passed."""
    cm = {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
    for y, yhat in zip(labels, predictions):
        cm[("t" if bool(yhat) == bool(y) else "f") + ("p" if yhat else "n")] += 1
    return cm


def rates(cm):
    """catch rate tp/(tp+fn): share of spam caught; fp rate fp/(fp+tn): share of real mail lost."""
    div = lambda a, b: a / b if b else float("nan")
    return {"catch_rate": div(cm["tp"], cm["tp"] + cm["fn"]),
            "fp_rate": div(cm["fp"], cm["fp"] + cm["tn"])}
