"""Reference implementation of the filter: counts, token probabilities, combining, SpamFilter."""
import math
from collections import Counter

from .tokenizer import tokenize

UNKNOWN = 0.4          # probability for a token the filter has never seen (or seen too rarely)
THRESHOLD = 0.9        # spam if P(spam | message) > 0.9


def count_tokens(texts, labels):
    good, bad = Counter(), Counter()
    ngood = nbad = 0
    for text, is_spam in zip(texts, labels):
        if is_spam:
            bad.update(tokenize(text))
            nbad += 1
        else:
            good.update(tokenize(text))
            ngood += 1
    return good, bad, ngood, nbad


def token_prob(word, good, bad, ngood, nbad, *, double=2, min_count=5, lo=0.01, hi=0.99):
    g = double * good.get(word, 0)
    b = bad.get(word, 0)
    if g + b < min_count:
        return None
    rb = min(1.0, b / nbad)                  # stands in for P(word | spam)
    rg = min(1.0, g / ngood)                 # stands in for P(word | ham), doubled
    return max(lo, min(hi, rb / (rg + rb)))


def build_table(good, bad, ngood, nbad, **knobs):
    table = {}
    for word in set(good) | set(bad):
        p = token_prob(word, good, bad, ngood, nbad, **knobs)
        if p is not None:
            table[word] = p
    return table


def combine(probs):
    """P(spam | all tokens) = prod p / (prod p + prod (1-p)), computed as a sum of log-odds."""
    L = sum(math.log(p) - math.log(1.0 - p) for p in probs)
    if L >= 0:
        return 1.0 / (1.0 + math.exp(-L))
    e = math.exp(L)
    return e / (1.0 + e)


def most_interesting(tokens, table, n=15, unknown=UNKNOWN):
    probs = {t: table.get(t, unknown) for t in set(tokens)}
    ranked = sorted(probs.items(), key=lambda tp: (-abs(tp[1] - 0.5), tp[0]))
    return ranked[:n]


class SpamFilter:
    def __init__(self, n_interesting=15, threshold=THRESHOLD, unknown=UNKNOWN, **knobs):
        self.n_interesting = n_interesting
        self.threshold = threshold
        self.unknown = unknown
        self.knobs = knobs                    # double, min_count, lo, hi -> token_prob
        self.table = {}

    def fit(self, texts, labels):
        good, bad, ngood, nbad = count_tokens(texts, labels)
        self.table = build_table(good, bad, ngood, nbad, **self.knobs)
        return self

    def explain(self, text):
        return most_interesting(tokenize(text), self.table, self.n_interesting, self.unknown)

    def score(self, text):
        return combine([p for _, p in self.explain(text)])

    def predict(self, text):
        return self.score(text) > self.threshold
