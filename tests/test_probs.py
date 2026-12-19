"""Stage 3 — one token's spam probability (Bayes with equal priors + Graham's biases)."""
import pytest
from spamfilter.bayes import token_prob, build_table


def test_bayes_equal_priors():
    # 'free' in 300 of 1000 spams and 20 of 4000 hams (doubled: 40) -> 0.3 / (0.3 + 0.01)
    p = token_prob("free", {"free": 20}, {"free": 300}, 4000, 1000)
    assert p == pytest.approx(0.3 / 0.31)


def test_doubling_pulls_toward_ham():
    # equally common in both: Bayes alone says 1/2, doubled ham counts say 1/3
    good, bad = {"the": 50}, {"the": 50}
    assert token_prob("the", good, bad, 100, 100, double=1) == pytest.approx(0.5)
    assert token_prob("the", good, bad, 100, 100) == pytest.approx(1 / 3)


def test_rare_tokens_get_no_probability():
    # 2*1 + 2 = 4 < 5  -> None (treated as unknown later);  2*1 + 3 = 5 -> a probability
    assert token_prob("x", {"x": 1}, {"x": 2}, 100, 100) is None
    assert token_prob("x", {"x": 1}, {"x": 3}, 100, 100) is not None
    assert token_prob("never-seen", {}, {}, 100, 100) is None


def test_ratios_are_capped_at_one():
    # 3000 occurrences in 1000 spams: b/nbad = 3, capped to 1 -> 1 / (1 + 0.02)
    p = token_prob("buy", {"buy": 10}, {"buy": 3000}, 1000, 1000)
    assert p == pytest.approx(1 / 1.02)


def test_clamped_to_01_99():
    assert token_prob("viagra", {}, {"viagra": 50}, 1000, 1000) == pytest.approx(0.99)
    assert token_prob("mailman", {"mailman": 50}, {}, 1000, 1000) == pytest.approx(0.01)


def test_build_table_keeps_only_tokens_with_a_probability():
    good = {"meeting": 30, "rare": 1}
    bad = {"free": 40, "rare": 1, "meeting": 2}
    table = build_table(good, bad, 100, 100)
    assert set(table) == {"meeting", "free"}
    assert table["free"] == pytest.approx(0.99)
    assert table["meeting"] == pytest.approx(0.02 / (0.6 + 0.02))
