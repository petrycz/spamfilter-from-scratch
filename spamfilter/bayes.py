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
    ngood = 0
    nbad = 0
    good = {}
    bad = {}
    print("labels, texts:", labels, texts)
    for label, text in zip(labels, texts):
        for tok in tokenize(text):
            if label:
                if tok in bad:
                    bad[tok]+=1
                else:
                    bad[tok] = 1

            else:
                if tok in good:
                    good[tok]+=1
                else:
                    good[tok]=1
            #if token in the dicts then add one, else init at 1
            #increase the relevant label count
    nbad = len([l for l in labels if l==1])
    ngood = len([l for l in labels if l==0])
    print("good, bad, ngood, nbad:", good, bad, ngood, nbad)
    return good, bad, ngood, nbad

def token_prob(word, good, bad, ngood, nbad, *, double=2, min_count=5, lo=0.01, hi=0.99):
    """Stage 3. P(spam | word) the way Graham computes it, or None if the word was seen
    too rarely (double*good + bad < min_count). Missing words count as 0."""
    newgood = good.get(word, 0)*double
    if newgood+bad.get(word, 0)<min_count:
        return None

    b  = min(1, bad.get(word, 0)/nbad)
    g = min(1, newgood/ngood)
    p = max(min(hi, b/(b+g)), lo)
    return p

def build_table(good, bad, ngood, nbad, **knobs):
    """Stage 3. {word: token_prob(...)} for every word in good or bad that gets a probability.
    **knobs (double, min_count, lo, hi) are passed straight through to token_prob."""
    probs = {}
    goodkeys = list(good.keys())
    badkeys = list(bad.keys())
    print("good and bad keys:", goodkeys, badkeys, good, bad)
    allkeys = goodkeys+badkeys
    for w in allkeys:
        prob = token_prob(w, good, bad, ngood, nbad, **knobs)
        if prob:
            probs[w] = prob

    return probs


def combine(probs):
    """Stage 4. P(spam | all these tokens) = prod p / (prod p + prod (1 - p)),
    computed as a sum of log-odds so it never underflows. combine([]) == 0.5."""
    import math
    likelihood_ratios = [p/(1-p) for p in probs]
    #since LR is same as odds for the 1/2 prior case
    logodds = [math.log(ratio) for ratio in likelihood_ratios]
    allevidence = sum(logodds)
    if allevidence >= 0:
        return 1 / (1 + math.exp(-allevidence))   # e^(-L) ≤ 1, can't overflow

    e = math.exp(allevidence)                      # L < 0, so e^L < 1, can't overflow
    return e / (1 + e)


def most_interesting(tokens, table, n=15, unknown=UNKNOWN):
    """Stage 4. The n distinct tokens whose probability is farthest from 0.5, as a list of
    (token, p) pairs, farthest first; ties broken alphabetically by token. A token missing
    from the table gets `unknown`. (n=10**9 means "every token".)"""
    print("tokens and table:", tokens, table)
    newtable = {}
    for t in tokens:
        if not t in table:
            newtable[t] = 0.4
        else:
            newtable[t] = table[t]

    sorted_by_val = dict(sorted(newtable.items(), key=lambda item: abs(item[1]-0.5), reverse = True))
    print("sorted by val:", sorted_by_val)
    res = list(sorted_by_val.items())[:n]
    print('res:', res)
    return res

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

