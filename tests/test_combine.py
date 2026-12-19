"""Stage 4 — combining tokens: naive Bayes in odds form, computed in log-odds."""
import math
import pytest
from spamfilter.bayes import combine, most_interesting


def test_grahams_example():
    # "sex" .97 and "sexy" .99: prod p / (prod p + prod (1-p))
    assert combine([0.97, 0.99]) == pytest.approx(0.97 * 0.99 / (0.97 * 0.99 + 0.03 * 0.01))


def test_neutral_cases():
    assert combine([]) == pytest.approx(0.5), "no evidence: even odds"
    assert combine([0.9]) == pytest.approx(0.9), "one token: its own probability"
    assert combine([0.8, 0.2]) == pytest.approx(0.5), "opposite evidence cancels"


def test_matches_the_product_formula():
    ps = [0.99, 0.2, 0.7, 0.45, 0.93, 0.01, 0.6]
    num = math.prod(ps)
    assert combine(ps) == pytest.approx(num / (num + math.prod(1 - p for p in ps)))


def test_no_underflow():
    # 0.99**400 * 0.01**400 is far below the smallest float: a direct product gives 0/0.
    # In log-odds the 400 + and 400 - steps cancel exactly.
    assert combine([0.99] * 400 + [0.01] * 400) == pytest.approx(0.5)
    assert combine([0.99] * 400) == pytest.approx(1.0)
    assert combine([0.01] * 400) == pytest.approx(0.0, abs=1e-300)


def test_most_interesting_ranks_by_distance_from_half():
    table = {"a": 0.99, "b": 0.02, "c": 0.4, "d": 0.45}
    tokens = ["d", "a", "b", "c", "e", "a"]       # 'e' is unknown -> 0.4; 'a' counts once
    assert most_interesting(tokens, table, n=2) == [("a", 0.99), ("b", 0.02)]
    # c and e tie at 0.4: ties go alphabetically, so the result is the same on every run
    assert most_interesting(tokens, table, n=5) == [("a", 0.99), ("b", 0.02), ("c", 0.4), ("e", 0.4), ("d", 0.45)]
