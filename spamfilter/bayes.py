"""
bayes.py — the filter: counts, one token's spam probability, combining, and SpamFilter.

Follow GUIDE.md:
  Stage 2  ->  count_tokens
  Stage 3  ->  token_prob, build_table
  Stage 4  ->  combine, most_interesting
  Stage 5  ->  SpamFilter

Tests in tests/test_counts.py, test_probs.py, test_combine.py, test_filter.py go green
stage by stage.
"""
from .tokenizer import tokenize

UNKNOWN = 0.4          # probability for a token the filter has never seen (or seen too rarely)
THRESHOLD = 0.9        # spam if P(spam | message) > 0.9


def count_tokens(texts, labels):
    """Stage 2. labels: 1 = spam, 0 = ham.
    Returns (good, bad, ngood, nbad): good/bad map token -> number of occurrences in ham/spam
    (collections.Counter is ideal); ngood/nbad are the numbers of ham/spam MESSAGES."""
    raise NotImplementedError("Stage 2")


def token_prob(word, good, bad, ngood, nbad, *, double=2, min_count=5, lo=0.01, hi=0.99):
    """Stage 3. P(spam | word) the way Graham computes it, or None if the word was seen
    too rarely (double*good + bad < min_count). Missing words count as 0."""
    raise NotImplementedError("Stage 3")


def build_table(good, bad, ngood, nbad, **knobs):
    """Stage 3. {word: token_prob(...)} for every word in good or bad that gets a probability.
    **knobs (double, min_count, lo, hi) are passed straight through to token_prob."""
    raise NotImplementedError("Stage 3")


def combine(probs):
    """Stage 4. P(spam | all these tokens) = prod p / (prod p + prod (1 - p)),
    computed as a sum of log-odds so it never underflows. combine([]) == 0.5."""
    raise NotImplementedError("Stage 4")


def most_interesting(tokens, table, n=15, unknown=UNKNOWN):
    """Stage 4. The n distinct tokens whose probability is farthest from 0.5, as a list of
    (token, p) pairs, farthest first; ties broken alphabetically by token. A token missing
    from the table gets `unknown`. (n=10**9 means "every token".)"""
    raise NotImplementedError("Stage 4")


class SpamFilter:
    """Stage 5. Ties the pieces together.

        f = SpamFilter().fit(train_texts, train_labels)
        f.table          -> {token: p}, built by fit (the tests read it)
        f.score(text)    -> P(spam | text)
        f.predict(text)  -> True if score > threshold
        f.explain(text)  -> the (token, p) pairs the score was built from

    __init__ stores n_interesting, threshold and unknown, and keeps **knobs
    (double, min_count, lo, hi) to pass to build_table in fit.
    """

    def __init__(self, n_interesting=15, threshold=THRESHOLD, unknown=UNKNOWN, **knobs):
        raise NotImplementedError("Stage 5")

    def fit(self, texts, labels):
        """Count, build self.table, return self (so SpamFilter().fit(...) works)."""
        raise NotImplementedError("Stage 5")

    def explain(self, text):
        raise NotImplementedError("Stage 5")

    def score(self, text):
        raise NotImplementedError("Stage 5")

    def predict(self, text):
        raise NotImplementedError("Stage 5")
