"""Stage 2 — training is counting."""
from spamfilter.bayes import count_tokens

TEXTS = ["free money free", "meeting at noon", "free lunch meeting"]
LABELS = [1, 0, 0]                 # 1 = spam, 0 = ham


def test_message_counts():
    good, bad, ngood, nbad = count_tokens(TEXTS, LABELS)
    assert (ngood, nbad) == (2, 1), "ngood / nbad count MESSAGES, not tokens"


def test_occurrence_counts():
    good, bad, ngood, nbad = count_tokens(TEXTS, LABELS)
    assert bad["free"] == 2, "every occurrence counts: 'free' appears twice in the one spam"
    assert good["free"] == 1
    assert good["meeting"] == 2
    assert bad["money"] == 1 and good.get("money", 0) == 0


def test_counts_use_the_tokenizer():
    good, bad, _, _ = count_tokens(["FREE $5 gift!!", "ok 100"], [1, 0])
    assert bad["free"] == 1 and bad["$5"] == 1
    assert "100" not in good, "all-digit tokens never reach the counts"
