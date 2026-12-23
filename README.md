# spamfilter-from-scratch

A **Bayesian spam filter** rebuilt from Paul Graham's
[A Plan for Spam](https://www.paulgraham.com/spam.html) (2002). It tokenizes each email,
gives every token a spam probability from Bayes' theorem, and combines the 15 most telling
tokens as independent evidence (naive Bayes, computed in log-odds). It's trained and graded
on the [SpamAssassin public corpus](https://spamassassin.apache.org/old/publiccorpus/readme.html):
about 6,000 real emails from 2002.

![each token adds its evidence](docs/evidence.png)

*Every bar is one token's evidence, the log of its likelihood ratio. The filter adds them up.*

## Results (held-out 30% of the corpus)

| | |
|---|---|
| spam caught | **86.4%** (465 of 538) |
| real mail flagged as spam | **0 of 1,296** |
| training | ~1 s on 4,212 messages, ~26,600 tokens with a probability |

What the doubling of ham counts does (same test set):

| variant | spam caught | false positives |
|---|---|---|
| Graham's filter | 86.4% | 0 |
| ham counts not doubled | 94.6% | 3 |

## Quickstart

```bash
git clone <your-repo-url> && cd spamfilter-from-scratch
python3 -m venv .venv && source .venv/bin/activate  # Windows: py -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt

python data.py        # download the corpus (~8 MB) into data/
pytest -q             # unit tests per stage + a test on the real corpus
python evaluate.py    # train and grade (add --experiments for the Stage 6 experiments)
```

## What's inside

| path | what it is |
|------|------------|
| `spamfilter/tokenizer.py` | Graham's 2002 tokenizer |
| `spamfilter/bayes.py` | counts → token probabilities → log-odds combining → `SpamFilter` |
| `spamfilter/metrics.py` | confusion counts, catch and false-positive rates (provided) |
| `data.py` | download, MIME-decode and split the SpamAssassin corpus (provided) |
| `evaluate.py` | the report card and the experiments (provided) |
| `tests/` | pytest suite, grouped by build stage (provided) |
| `GUIDE.md` | **the step-by-step build guide — start here** |
| `SOLUTION/` | reference implementation (peek only if stuck) |

## The point

A "Bayesian filter" is the odds form of Bayes' theorem run thousands of times. Graham fixes
the prior at 50/50, so each token's probability p is its likelihood ratio p/(1 − p) in
disguise. If the tokens are conditionally independent given spam/ham, their likelihood
ratios multiply, so their logs add: **the filter's verdict is a sum of evidence**. The
assumption is false (eight German words are one fact, "this is in German", counted eight
times), so the scores come out wildly overconfident: plain naive Bayes puts 1,279 test
messages below a 1-in-10¹⁰ chance of spam, and 7 of them are spam. That's why the 0.9
threshold barely matters, and why Graham's real control knob is the doubling of ham counts,
which halves every token's likelihood ratio.

## Credits

Algorithm: Paul Graham, *A Plan for Spam* (2002) and *Better Bayesian Filtering* (2003).
Data: the SpamAssassin public corpus (Justin Mason, 2002). Built as the Bayes capstone (Module 2) of a
self-study [probability course](https://petrycz.github.io/Probability/), with a test suite and a
guided build.

## License

MIT — see [LICENSE](LICENSE).
