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
| spam caught | **86.4%** ± 1.5 (465 of 538) |
| real mail flagged as spam | **0 of 1,296**: any true rate above ≈ 0.23% would rarely (< 5%) give zero (rule of three) |
| training | ~1 s on 4,212 messages, ~26,600 tokens with a probability |

What the hand-tuned parts do (same test set):

| variant | spam caught | false positives |
|---|---|---|
| Graham's filter | 86.4% | 0 |
| ham counts not doubled | 94.6% | 3 |
| rare tokens not skipped | 90.3% | 2 |
| every token, not the top 15 | 73.4% | 0 |
| every token, without the doubling or the 0.4 | 96.7% | 11 |
| body only, no headers | 81.6% | 0 |

## Quickstart

```bash
git clone <your-repo-url> && cd spamfilter-from-scratch
python3 -m venv .venv && source .venv/bin/activate  # Windows: py -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt

python data.py        # download the corpus (~8 MB) into data/
pytest -q             # unit tests per stage + a test on the real corpus
python evaluate.py    # train, grade, and run the experiments
```

## What's inside

| path | what it is |
|------|------------|
| `spamfilter/tokenizer.py` | Graham's 2002 tokenizer |
| `spamfilter/bayes.py` | counts → token probabilities → log-odds combining → `SpamFilter` |
| `spamfilter/metrics.py` | confusion counts, catch / false-positive rates, their error bars |
| `data.py` | download, MIME-decode and split the SpamAssassin corpus |
| `evaluate.py` | the report card and the experiments |
| `tests/` | pytest suite, grouped by build stage |
| `GUIDE.md` | **the step-by-step build guide — start here** |
| `SOLUTION/` | reference implementation (peek only if stuck) |

## The point

A "Bayesian filter" is the odds form of Bayes' theorem run thousands of times. Each token's
probability p is its likelihood ratio p/(1 − p) in disguise. If the tokens are conditionally
independent given spam/ham, their likelihood ratios multiply, so their logs add:
**the filter's verdict is a sum of evidence**. The assumption is false (scam words travel in
packs), so the scores come out wildly overconfident: 98.6% of test messages score below
0.01 or above 0.99. That's why the 0.9 threshold barely matters, and why Graham's real
control knob is the doubling of ham counts, which halves every token's likelihood ratio.

## Credits

Algorithm: Paul Graham, *A Plan for Spam* (2002) and *Better Bayesian Filtering* (2003).
Data: the SpamAssassin public corpus (Justin Mason, 2002). Built as the Module 3 capstone of a
self-study [probability course](https://petrycz.github.io/Probability/), with a test suite and a
guided build.

## License

MIT — see [LICENSE](LICENSE).
