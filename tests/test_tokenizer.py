"""Stage 1 — tokens (Graham 2002's rules)."""
from spamfilter.tokenizer import tokenize


def test_lowercase_and_separators():
    assert tokenize("Click HERE, now!") == ["click", "here", "now"]


def test_constituents_dash_apostrophe_dollar():
    # dashes, apostrophes and dollar signs are part of a token; everything else splits
    assert tokenize("Don't re-send the $50 gift") == ["don't", "re-send", "the", "$50", "gift"]


def test_all_digit_tokens_are_dropped():
    # "1,000,000" splits at the commas into "1", "000", "000": all digits, all dropped.
    # "$1" and "1-800" keep a non-digit character, so they stay.
    assert tokenize("Win $1,000,000 call 1-800 555 1234") == ["win", "$1", "call", "1-800"]


def test_html_tags_are_scanned():
    # Graham found "ff0000" (html red) to be one of the strongest spam tokens
    assert tokenize('<font color="#FF0000">FREE</font>') == ["font", "color", "ff0000", "free", "font"]


def test_html_comments_vanish_without_splitting():
    # spammers hide words from filters with comments: the comment must not act as a separator
    assert tokenize("fr<!-- hidden -->ee mon<!--\nx\n-->ey") == ["free", "money"]


def test_empty():
    assert tokenize("") == []
    assert tokenize("!!! ... 42") == []
