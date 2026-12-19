"""Stage 5 — the filter and its report card."""
import random
import pytest
from spamfilter.bayes import SpamFilter
from spamfilter.metrics import confusion, rates, rate_sd, zero_error_bound

SPAMMY = "free money winner viagra cash offer click unsubscribe guaranteed $$$".split()
HAMMY = "meeting lunch patch commit review thanks agenda kernel draft notes".split()
COMMON = "the and to of you for this".split()


def toy_corpus(n, seed):
    rnd = random.Random(seed)
    texts, labels = [], []
    for i in range(n):
        spam = i % 2 == 0
        words = rnd.choices(SPAMMY if spam else HAMMY, k=6) + rnd.choices(COMMON, k=6)
        texts.append(" ".join(words))
        labels.append(int(spam))
    return texts, labels


def test_filter_learns_the_toy_corpus():
    texts, labels = toy_corpus(200, seed=0)
    f = SpamFilter().fit(texts, labels)
    assert f.table["viagra"] == pytest.approx(0.99) and f.table["kernel"] == pytest.approx(0.01)
    new_texts, new_labels = toy_corpus(100, seed=1)
    assert all(f.predict(t) == bool(y) for t, y in zip(new_texts, new_labels))
    assert f.score("") == pytest.approx(0.5)


def test_explain_shows_the_tokens_used():
    texts, labels = toy_corpus(200, seed=0)
    f = SpamFilter(n_interesting=3).fit(texts, labels)
    ex = f.explain("free money meeting the")
    assert len(ex) == 3 and {t for t, _ in ex} == {"free", "money", "meeting"}
    assert f.score("free money meeting the") == pytest.approx(0.99 * 0.99 * 0.01 / (0.99 * 0.99 * 0.01 + 0.01 * 0.01 * 0.99))


def test_knobs_reach_token_prob():
    texts, labels = toy_corpus(200, seed=0)
    assert SpamFilter(double=1).fit(texts, labels).table["the"] > SpamFilter().fit(texts, labels).table["the"]


def test_confusion_and_rates():
    cm = confusion([1, 1, 0, 0, 1], [True, False, False, True, True])
    assert cm == {"tp": 2, "fp": 1, "tn": 1, "fn": 1}
    r = rates(cm)
    assert r["catch_rate"] == pytest.approx(2 / 3)
    assert r["fp_rate"] == pytest.approx(1 / 2)
    assert r["precision"] == pytest.approx(2 / 3)


def test_rate_sd():
    assert rate_sd(0.5, 100) == pytest.approx(0.05)
    assert rate_sd(0.9, 400) == pytest.approx(0.015)


def test_zero_error_bound():
    r = zero_error_bound(1000)
    assert (1 - r) ** 1000 == pytest.approx(0.05), "at this rate, 0 errors in 1000 happens 5% of the time"
    assert r == pytest.approx(3 / 1000, rel=0.01), "the rule of three: about 3/n"


def test_real_corpus():
    data = pytest.importorskip("data")
    if not data.have_corpus():
        pytest.skip("run `python data.py` first to download the corpus")
    Xtr, ytr, Xte, yte = data.load_split()
    f = SpamFilter().fit(Xtr, ytr)
    r = rates(confusion(yte, [f.predict(x) for x in Xte]))
    assert r["catch_rate"] >= 0.80, f"catch rate {r['catch_rate']:.3f}"
    assert r["fp_rate"] <= 0.005, f"false-positive rate {r['fp_rate']:.4f}"
