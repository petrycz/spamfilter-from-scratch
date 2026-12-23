# Build a Bayesian Spam Filter — guided capstone

**What you'll build:** the filter from Paul Graham's
[A Plan for Spam](https://www.paulgraham.com/spam.html) (2002), the essay that made Bayesian
spam filtering mainstream. You'll train it on about 6,000 real, hand-labelled emails from the
[SpamAssassin public corpus](https://spamassassin.apache.org/old/publiccorpus/readme.html)
and grade it on mail it has never seen. The filter you write is about 60 lines of Python,
using only the standard library; everything around it is provided.

**Read first:** *A Plan for Spam* (short). Focus on how each token's spam probability is
estimated, and how the 15 "most interesting" tokens are combined. Save the follow-up,
[Better Bayesian Filtering](https://paulgraham.com/better.html) (2003), for the stretch goals.

**Prerequisites:** Module 2 of the probability course (Conditioning, Independence & Bayes),
cited again where each piece is used: total probability (beat 4), Bayes' theorem (beat 5),
updating on several pieces of evidence (beat 6), the odds form and the likelihood ratio
(beat 7), log-odds (beat 8), conditional independence (beat 11). Plus the log laws
(Calculus, Module 1). Nothing later in the course is needed.

**What's genuinely new:** almost nothing in the math. A spam filter is Module 2's
repeated-test calculation, run with thousands of "tests" (words) whose probabilities come
from counting words in real mail. The one twist: the independence assumption is *wrong*
for words, and Stage 6 shows what that does to the scores.

**How the stages are graded (read once):**
- **You write the filter itself:** `spamfilter/tokenizer.py` and `spamfilter/bayes.py` are
  stubs you fill in, checked by `pytest`. The suite starts all-red; turn it green stage by
  stage.
- **Everything around it is provided**, so no time goes on plumbing:
  - `data.py`: download, parsing and the train/test split;
  - `spamfilter/metrics.py`: the catch rate and false-positive rate;
  - `evaluate.py`: the report card, the plots and the Stage 6 experiments;
  - `tests/`.

  You read and run these; you never write them.

**How to work each stage:** do the **try it first** problems, then read the **concept**,
attempt **your task**, expand the collapsible **reference implementation** to check
yourself, and run the **checkpoint**. Write your own version first. `SOLUTION/` has the full
reference.

---

## Stage 0 — Setup and the data

```bash
python3 -m venv .venv && source .venv/bin/activate  # Windows: py -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt
python data.py                                       # downloads ~8 MB into data/, prints counts
pytest -q                                            # fails — your to-do list
```

If `python data.py` fails with an SSL-certificate error on macOS, run the
`Install Certificates.command` that came with your Python, or download the five tarballs
named in `data.py` by hand into `data/` and run it again.

**The corpus.** In 2002 Justin Mason of SpamAssassin published a public test corpus so that
filter writers could compare results. He assembled it from his own mail collections, keeping
only messages that were already public (mailing lists, newsletters) or whose senders agreed.
It has five folders:

| folder | messages | label |
|---|---|---|
| `easy_ham` | 2500 | ham (legitimate), mostly mailing lists |
| `easy_ham_2` | 1400 | ham, collected later |
| `hard_ham` | 250 | ham that *looks* like spam: HTML, newsletters, offers |
| `spam` | 500 | spam |
| `spam_2` | 1396 | spam, collected later (the readme says 1,397, so expect a message's difference) |

`data.py` gives you three things:
- `email_text(raw)`: the text a filter reads. That's the header lines, then the body with
  quoted-printable and base64 decoded back into plain characters. HTML is kept as-is.
- `split(...)`: a 70/30 train/test split. It's decided by a hash of each message's file name,
  so it's identical on every machine. You get about 4,200 training messages and about 1,800
  test messages.
- `load_split()`, which returns `train_texts, train_labels, test_texts, test_labels`, with
  labels 1 = spam, 0 = ham.

The filter learns from the 70% training mail and is graded on the 30% it never saw, so the
numbers say how it does on new mail.

---

## Stage 1 — Tokens: the pieces of evidence

**Try it first.** In Module 2, beats 6–8, a patient's evidence was a list of test results,
and each result moved the odds by its own likelihood ratio. An email has no test results.
What could play their role? Write down your guess, then read on.

**Concept.** Graham's answer: **every word is a test.** Split the message into *tokens*,
and treat the presence of each token as one piece of evidence. Stage 3 turns each token
into a likelihood ratio, and Stage 4 combines them. This stage only decides what counts as
a token. Graham's 2002 rules:

1. Lowercase everything.
2. **Letters, digits, dashes, apostrophes and dollar signs** are token characters. Every
   other character separates tokens.
3. **Drop tokens that are all digits**: phone numbers, dates and counters rarely repeat from
   one message to the next, so they teach the filter nothing.
4. **Delete HTML comments `<!-- … -->` without letting them separate anything.** Spammers
   wrote `fr<!-- x -->ee` so that a filter splitting at `<` would see `fr` and `ee`. Delete
   the comment first and the word comes back whole: `free`.

The whole message is scanned: headers, HTML tags and all. Graham found that `ff0000`,
the HTML code for bright red, was one of his strongest spam tokens.

Worked example:

```
text:    Win $1,000,000!!  <font color="#FF0000">fr<!-- -->ee</font> 1-800 555-1234
lower:   win $1,000,000!!  <font color="#ff0000">fr<!-- -->ee</font> 1-800 555-1234
delete comments:           <font color="#ff0000">free</font>
split:   win  $1  000  000  font  color  ff0000  free  font  1-800  555-1234
drop all-digit:  000, 000 go (555-1234 stays: the dash is a token character)
tokens:  ['win', '$1', 'font', 'color', 'ff0000', 'free', 'font', '1-800', '555-1234']
```

**Your task.** Implement `tokenize(text)` in `spamfilter/tokenizer.py`. Two regular
expressions do it: one finds comments (`<!--.*?-->`, with `re.DOTALL` so it spans lines),
and one finds runs of token characters. Keep repeats; Stage 2 counts them.

<details>
<summary>Reference implementation — try the task first, then expand</summary>

```python
import re

_HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_TOKEN = re.compile(r"[a-z0-9'$-]+")          # letters, digits, apostrophes, dollar signs, dashes

def tokenize(text):
    text = _HTML_COMMENT.sub("", text.lower())   # delete comments outright: "fr<!-- -->ee" -> "free"
    return [t for t in _TOKEN.findall(text) if not t.isdigit()]
```

</details>

**Checkpoint.**

```bash
pytest -q tests/test_tokenizer.py
```

---

## Stage 2 — Training is counting

**Try it first.** Three training messages:

```
spam:  "free money free"
ham:   "meeting at noon"
ham:   "free lunch meeting"
```

How many times does `free` occur in spam? In ham? How many spam and ham *messages* are
there?

<details><summary>Answer</summary>

`free`: 2 in spam, 1 in ham. Messages: 1 spam, 2 ham.

</details>

**Concept.** Training builds two tables and two numbers:

- `bad[w]`: how many times token `w` occurs across all spam (`good[w]`: across all ham);
- `nbad`, `ngood`: how many spam and ham **messages** there are.

**What the ratio stands for.** Stage 3 needs P(w | spam), the chance that a spam message
contains `w`, and the natural stand-in is the fraction of training spam that contains it.
Graham's `bad[w] / nbad` is close to that. It counts every occurrence, so it equals the
fraction when no message repeats the word, and runs higher when messages do: a spam saying
"free" three times adds 3. It can even pass 1, which is why Stage 3 caps it at 1. (Stretch
goal 2 counts each word once per message instead.)

**Your task.** Implement `count_tokens(texts, labels)` in `spamfilter/bayes.py`, returning
`(good, bad, ngood, nbad)`. `collections.Counter` and its `.update(tokens)` do the counting.

<details>
<summary>Reference implementation — try the task first, then expand</summary>

```python
from collections import Counter
from .tokenizer import tokenize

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
```

</details>

**Checkpoint.**

```bash
pytest -q tests/test_counts.py
```

---

## Stage 3 — One token's spam probability

**Try it first.** Module 2, beat 5 had 40% of email spam, with "free" in 25% of spam and 2%
of legitimate mail. Bayes gave P(spam | free) = 0.4 × 0.25 / 0.112 ≈ 0.89.

1. Redo it with spam and ham **equally likely**: P(spam) = P(ham) = ½.
2. Where did the ½'s go? Write your answer to 1 using only P(free | spam) and
   P(free | ham).
3. Back to 40% spam: can you drop P(spam) and P(ham) there too?

<details><summary>Answers</summary>

1. P(free) = ½·0.25 + ½·0.02 = 0.135 (total probability, beat 4), so
   P(spam | free) = ½·0.25 / 0.135 = 0.125 / 0.135 ≈ **0.926**.
2. Both priors are the same number, ½, so ½ is a common factor of the top and of both
   terms on the bottom, and it cancels: P(spam | free) = 0.25 / (0.25 + 0.02).
3. **No.** Divide top and bottom by P(spam) = 0.4:
   0.4·0.25 / (0.4·0.25 + 0.6·0.02) = 0.25 / (0.25 + (0.6/0.4)·0.02) = 0.25 / 0.28 ≈ 0.89,
   not 0.926. The prior survives as the ratio P(ham)/P(spam) = 1.5, the inverse of the prior
   odds (beat 7). It disappears only when that ratio is 1, that is, when the priors are equal.

</details>

**Concept — Graham's token formula is Bayes with equal priors.** For any token `w`:

```
                     P(w | spam) · P(spam)                         (Bayes, beat 5, with
P(spam | w) = ───────────────────────────────────────────           total probability in
              P(w | spam) · P(spam) + P(w | ham) · P(ham)            the denominator, beat 4)

only when P(spam) = P(ham) (both ½) do the priors cancel, as in Try it first, 2–3:

                    P(w | spam)                      rb
P(spam | w) = ─────────────────────────  ≈  ──────────────    rb = bad[w]/nbad,  rg = good[w]/ngood
              P(w | spam) + P(w | ham)          rb + rg
```

**Why equal priors?** Setting P(spam) = P(ham) = ½ is Graham's *choice*, not a law, and
it changes the numbers (0.926 instead of 0.89 above). The spam share of his mail swung so
much from day to day that it "seemed worthless as a predictor" (*Better Bayesian
Filtering*, footnote 1). So he set the prior to 50/50, and the filter reports what the
*evidence alone* says.

Notice what the 50/50 prior makes `p` in Module 2's language. Posterior odds = prior odds ×
LR (beat 7), and with prior odds ½ : ½ = 1, posterior odds = LR exactly. So the LR *is* the
posterior odds, and `p` is that same number moved from the odds scale to the probability
scale (with any other prior it wouldn't be):

```
p = LR / (1 + LR)     and back:     LR = p / (1 − p)          (beat 7, Step 1: P = O/(1+O))
check with "free":  LR = 0.25 / 0.02 = 12.5,   p = 12.5 / 13.5 = 0.926,   0.926 / 0.074 = 12.5 ✓
```

Stage 4 is built on LR = p/(1 − p).

**Concept — Graham's five departures from plain Bayes.** Each one buys safety against a
specific failure.

1. **Double the ham counts: `g = 2·good[w]`.** A false positive means a real email lost in the
   spam folder. That's far worse than one more spam in the inbox, so every word is pushed
   toward "ham". A word equally common in both gets 1/(2 + 1) = **1/3** instead of ½. With
   "free" above: 0.25 / (0.25 + 2·0.02) = **0.862** instead of 0.926. In odds, the doubling
   halves every token's likelihood ratio (before the caps and clamps below):
   ```
   p = rb / (2·rg + rb),   1 − p = 2·rg / (2·rg + rb),   so   p/(1 − p) = rb / (2·rg) = ½ · (rb/rg)
   ```
   and rb/rg is the token's likelihood ratio without the doubling. Stage 6 shows this is the
   filter's real control knob.
2. **Skip rare tokens: if `g + b < 5`, no probability.** A word seen once in spam and never
   in ham would get p = 0.99, the strongest evidence the filter allows (the clamp, item 4), from a single
   sighting. That's thin evidence: a slightly different batch of training mail might not
   have contained the word at all. So Graham treats tokens with fewer than 5 (doubled)
   sightings as unknown; he gives no reason for 5. Since `g` is doubled, a ham word
   qualifies after 3 sightings and a spam word only after 5. That's the same bias again.
3. **Cap each ratio at 1: `min(1, b/nbad)`, `min(1, g/ngood)`.** Occurrence counts can
   exceed the number of messages. A word used 3 times in every spam has b/nbad = 3, but a
   probability can't be 3.
4. **Clamp to [0.01, 0.99].** No token is ever certain. A word never seen in ham has
   rg = 0 and would get p = 1, an infinite likelihood ratio that no other evidence could
   outvote. Finite training mail never *proves* a word can't appear in ham. After the clamp,
   one token's LR is at most 0.99/0.01 = 99.
5. **Unknown tokens get 0.4.** A word the filter has never seen (or seen too rarely) is
   probably fairly innocent: it's more likely a real person's vocabulary than spam's
   recycled phrases.

So, with `g` the doubled ham count and `b` the spam count:

```
if g + b < 5:  no probability (the word will count as unknown, 0.4)
else:          p = clamp( min(1, b/nbad) / (min(1, g/ngood) + min(1, b/nbad)),  0.01, 0.99 )
```

**Your task.** Implement `token_prob(...)` (with the knobs `double`, `min_count`, `lo`, `hi`
as keyword arguments, defaulting to Graham's values; Stage 6 turns them) and
`build_table(...)`, the dictionary `{word: p}` for every word that gets a probability.

<details>
<summary>Reference implementation — try the task first, then expand</summary>

```python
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
```

</details>

**Checkpoint.**

```bash
pytest -q tests/test_probs.py::test_bayes_equal_priors             # 0.3 / (0.3 + 0.01)
pytest -q tests/test_probs.py::test_doubling_pulls_toward_ham      # 1/2 becomes 1/3
pytest -q tests/test_probs.py                                      # caps, clamps, rare tokens, table
```

---

## Stage 4 — Combining tokens: naive Bayes in odds form

**Try it first.** Graham's example: an email contains "sex" (p = 0.97) and "sexy"
(p = 0.99), and nothing else is known.

1. Convert each p to a likelihood ratio, LR = p/(1 − p).
2. In Module 2, beat 7, a patient with two positive tests had their odds multiplied by both
   tests' LRs. What made that legitimate? (Beat 11 named it.)
3. Assume the same holds here. Starting from even odds, what's P(spam)?

<details><summary>Answers</summary>

1. 0.97/0.03 ≈ 32.3 and 0.99/0.01 = 99.
2. The tests were **conditionally independent given the disease**. Among the sick, the
   first result says nothing about the second, and the same among the healthy. That's what
   lets the two LRs multiply.
3. Odds = 1 × 32.3 × 99 ≈ 3201, so P = 3201/3202 ≈ **0.99969**.

</details>

**Concept — the combining formula, derived.** Assume tokens are **conditionally independent
given the class**: within spam, seeing one token doesn't change the chance of another, and
the same within ham (Module 2, beat 11). Then the probability of seeing all of them is a
product, in each class:

```
P(w₁,…,wₙ | spam) = P(w₁|spam) ⋯ P(wₙ|spam),    and the same for ham.
```

So the likelihood ratio of all the tokens together is the product of their separate LRs.
With even prior odds, the odds form of Bayes (beat 7) gives:

```
posterior odds  O = LR₁ · LR₂ ⋯ LRₙ  =  ∏ pᵢ/(1 − pᵢ)              (Stage 3: LRᵢ = pᵢ/(1 − pᵢ))

P(spam) = O / (1 + O)                                              (beat 7, Step 1)
        = ∏pᵢ / (∏(1 − pᵢ) + ∏pᵢ)       ← multiply top and bottom by ∏(1 − pᵢ)
```

That last line is exactly Graham's combining formula. Algorithms that make this
independence assumption are called *naive Bayes*. The assumption is false for words
("nigeria" and "beneficiary" travel together), and Stage 6 measures what that costs.

**Concept — compute it in log-odds, so it never breaks.** With 15 tokens the
products are at least 0.01¹⁵ = 10⁻³⁰, which is fine. But a filter that used *every* token of
a long message would multiply hundreds. There 0.01²⁰⁰ = 10⁻⁴⁰⁰ is below the smallest positive
float (about 5×10⁻³²⁴), so Python gives `0.0`. A message with 200 strong ham tokens and 200
strong spam tokens then computes 0/(0 + 0) and crashes. The fix is Module 2, beat 8: take
logs, and the product of LRs becomes a *sum* of evidence (the log of a product is the sum
of the logs; Calculus, Module 1):

```
L = Σ ln( pᵢ / (1 − pᵢ) )                 the total evidence: the log of the posterior odds
O = e^L,  so  P = O/(1+O) = 1/(1 + e^(−L))   ← divide top and bottom by O
```

Each token adds its own term to L, the way each test added log₁₀ LR in beat 8. Any base
works as long as you undo the log with the same base: natural log with `math.exp`, or log₁₀
with `10**`. Undoing the log needs one more care: for a very large L (strong spam evidence)
`math.exp(L)` overflows, and for a very negative L `math.exp(-L)` does. So use
1/(1 + e^(−L)) when L ≥ 0 and the equivalent e^L/(1 + e^L) when L < 0. Each form only ever
takes `exp` of a number ≤ 0, and both are P = O/(1 + O).

![Each token adds its evidence; the sum decides](docs/evidence.png)

*Two test emails from the corpus, scored by the finished filter. Each bar is one of the
message's 15 most interesting tokens. Its length is log₁₀ LR, so red bars push toward spam
and blue bars toward ham. The scam pulls in both directions but adds up to +2.7 (odds about
500 : 1). The ham contains "dealer", "suv" and HTML colour codes, but its list-discussion
words outweigh them: −4.7.*

**Concept — only the 15 most interesting tokens.** Graham doesn't sum over every token. He
takes the 15 **distinct** tokens whose p is farthest from 0.5. Those are also the strongest
pieces of evidence, the ones with the largest |ln LR|:
- ln(p/(1 − p)) grows as p grows (the top of the fraction rises and the bottom falls), and
  it is 0 at p = ½;
- swapping p for 1 − p flips its sign: ln((1 − p)/p) = −ln(p/(1 − p)).

So p and 1 − p, which are equally far from ½, carry equally strong evidence in opposite
directions, and moving p further from ½ either way makes |ln LR| larger.

Unknown tokens get 0.4 and compete like any other. Break ties alphabetically so results are
the same on every run. Graham doesn't say why he chose 15. One reason a cap helps: words
that travel together get counted as independent evidence (Stage 6), and a long message
has more of them.

**Your task.** Implement `combine(probs)` (in log-odds) and
`most_interesting(tokens, table, n=15, unknown=UNKNOWN)`, which returns `(token, p)` pairs,
farthest from 0.5 first. `UNKNOWN = 0.4` and `THRESHOLD = 0.9` are already defined at the
top of `bayes.py`.

<details>
<summary>Reference implementation — try the task first, then expand</summary>

```python
import math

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
```

</details>

**Checkpoint.**

```bash
pytest -q tests/test_combine.py::test_grahams_example     # 0.97 & 0.99 -> 0.99969
pytest -q tests/test_combine.py::test_no_underflow        # 800 tokens: a direct product gives 0/0
pytest -q tests/test_combine.py
```

---

## Stage 5 — The filter, and its report card

**Concept — the filter.** `SpamFilter` ties the stages together. `fit` counts (Stage 2) and
builds the table (Stage 3). `explain` tokenizes a message and picks its 15 most interesting
tokens (Stage 4). `score` combines them. `predict` says spam when the score is above 0.9,
Graham's threshold. Store the knobs (`double`, `min_count`, `lo`, `hi`) in `__init__` and
pass them to `build_table`. Stage 6 needs them.

**Concept — grading.** Compare predictions with the true labels on the test set:

| | predicted spam | predicted ham |
|---|---|---|
| **really spam** | tp (caught) | fn (missed) |
| **really ham**  | fp (**false positive**) | tn |

From the table come two rates, each a conditional probability (Module 2, beat 2) counted on
the test mail:
- **catch rate** tp/(tp + fn), the share of spam caught: P(flagged | spam);
- **false-positive rate** fp/(fp + tn), the share of real mail lost: P(flagged | ham).

Report the catch rate and the false-positive rate separately. A single "accuracy" number,
(tp + tn)/(all test mail), would let a lost real email be bought back by one more caught
spam, and Graham's whole design says those aren't worth the same.

**Your task.** Implement the `SpamFilter` methods in `bayes.py`. The two rates are already
in `spamfilter/metrics.py`, and `evaluate.py` prints the report card.

<details>
<summary>Reference implementation — try the task first, then expand</summary>

```python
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
```

</details>

**Checkpoint.**

```bash
pytest -q tests/test_filter.py          # toy corpus, rates, and — once data.py has run —
                                        # the real corpus: catch >= 80%, false positives <= 0.5%
python evaluate.py                      # the report card for your filter
```

You should see roughly this (the exact numbers can shift slightly with the corpus download),
followed by one spam the filter missed and its 15 most interesting tokens:

```
trained on 4212 messages; 26589 tokens have a probability

test set: 538 spam, 1296 ham
{'tp': 465, 'fp': 0, 'tn': 1296, 'fn': 73}
catch rate 86.4%   false-positive rate 0.00%
sent through a mailing list (List-Id header): 68% of ham, 11% of spam
missed spams sent through a mailing list: 36 of 73
```

**Read the missed spam.** Among its most interesting tokens are header names like
`x-mailscanner` (0.01) and `errors-to` (0.11), next to spam words like `guaranteed` and
`removal`. Those headers come from the route the mail took: this spam was relayed by a list
service (its Errors-To address is at `boing.topica.com`), like most of the ham. The report
counts it: 68% of the test ham came through a mailing list (it has a `List-Id` header),
against 11% of the spam, and so did 36 of the 73 missed spams. The filter learned
"mailing-list headers ⇒ ham", and spam *sent through* a mailing list slips past. That's
the price of learning from data: the filter learns whatever separates the training mail,
including accidents of how it was collected.

---

## Stage 6 — Two experiments: the independence assumption, and the real knob

`python evaluate.py --experiments` runs both with your filter and saves two plots,
`scores.png` and `tradeoff.png`. Before each result, predict what you'll see.

**(a) How sure is plain naive Bayes?** Graham's doubling deliberately tilts every score
toward ham, so this experiment switches it off (`double=1`). What's left is the formula of
Stages 3–4 as derived: Bayes with equal priors and conditionally independent tokens. The
script works in log₁₀ odds (Stage 4's L, in base 10). `scores.png` is a histogram of each
test message's log₁₀ odds, and the script counts the messages whose odds of spam it puts
below 1 in 10¹⁰, then lists the spams among them with their 15 tokens.

Predict first. Each of the 15 tokens moves the log₁₀ odds by at most log₁₀ 99 ≈ 2 (the
clamp). How far out will a typical message land? And the filter gives some messages less
than a 1-in-10¹⁰ chance of being spam: what share of them would you guess really is spam?

<details><summary>What you should see</summary>

![histogram of log-odds](docs/target_scores.png)

Half the test messages get odds of **10²⁸ : 1** or stronger, toward spam or toward ham,
close to the most 15 tokens can give
(15 × 2 = 30). About 1,280 messages get odds of spam below 1 in 10¹⁰, that is, less than a
1-in-10,000,000,000 chance each. **7** of them are spam: about 1 in 180. (Using the test
mail's real prior odds, 538 : 1,296, instead of 1 : 1 would only lower those odds further;
beat 7.)

</details>

**Why: the independence assumption (Module 2, beat 11).** Read the 7 spams' tokens. The
first is German spam: `aus`, `bitte`, `hier`, `sie`, `und`, `wieder`, `zu`, `zum`, each
0.01, because these words turned up in training ham and (almost) never in training spam.
They are eight signs of *one* fact, "this message is in German". Within spam, `bitte` is
rare, but in a spam that contains `und`, `bitte` is nearly certain. Beat 11's assumption says
that within a class, seeing one token doesn't change the chance of another; here it changes
it from rare to nearly certain. The formula multiplies their likelihood ratios anyway, so one
fact is counted eight times: 8 × log₁₀(0.01/0.99) ≈ −16. Two of the others do the same with
mailing-list headers (`list-post`, `list-help`, `list-subscribe`, …, which list software adds
together), and the rest with the words of one topic or language. (Lines 2 and 3 are the same
message, received twice.) Graham's filter makes the same
mistake, with its deliberate tilt toward ham on top.

**(b) The threshold barely matters; the doubling is the real knob.** The script re-grades with
threshold 0.5, 0.9 and 0.99, then holds the threshold at 0.9 and refits with `double` =
1, 1.5, 2, 3, 4. Which do you expect to matter more? Predict, then open the answer.

<details><summary>What you should see</summary>

| | catch rate | false positives |
|---|---|---|
| threshold 0.5 | 87.4% | 0 / 1296 |
| threshold 0.9 | 86.4% | 0 / 1296 |
| threshold 0.99 | 84.8% | 0 / 1296 |
| double 1 | 94.6% | **3** / 1296 |
| double 1.5 | 91.3% | 0 / 1296 |
| double 2 (Graham) | 86.4% | 0 / 1296 |
| double 3 | 78.4% | 0 / 1296 |
| double 4 | 72.5% | 0 / 1296 |

![catch rate against the doubling factor](docs/target_tradeoff.png)

</details>

*Why the difference is so large.* Graham's scores are piled at the extremes too: only 25 of
1,834 fall between 0.01 and 0.99 (the script prints this). So nudging the line in the middle
catches almost nobody, while the doubling moves the evidence itself. In log₁₀ odds:
- Raising the threshold from 0.9 to 0.99 raises the bar from odds 9 to odds 99. That's
  log₁₀ 99 − log₁₀ 9 ≈ 1.04 more evidence needed.
- Doubling the ham counts halves **each** token's LR (Stage 3: p/(1 − p) = rb/(2·rg)), which
  subtracts log₁₀ 2 ≈ 0.30 per token. Over the same 15 tokens that's 15 × 0.30 ≈ **4.5**,
  a factor of 2¹⁵ ≈ 33,000 in odds. (That's exact only if the 15 tokens stay the same and
  none is capped, clamped or unknown. In practice clamped and unknown tokens don't move,
  while a ham word seen 3 or 4 times now passes the `min_count` cutoff and turns from
  unknown (0.4) into ham evidence, so the winning 15 change.)

On this test set 1.5 looks better than Graham's 2, catching more spam with still no false
positives. But both lost 0 of 1,296 real emails, so this test set can't show which loses
fewer, and that's the side the doubling protects.

---

## Stage 7 — Ship it

```bash
git init && git add . && git commit -m "Bayesian spam filter after Graham's A Plan for Spam: tokenizer, naive Bayes in log-odds, evaluation"
git remote add origin git@github.com:<you>/spamfilter-from-scratch.git
git branch -M main && git push -u origin main
```

Put your own report card and the Stage 6 table in the README.

## Stretch goals (your own work)

1. **Better Bayesian Filtering's tokenizer.** Graham's 2003 rules:
   - case is preserved;
   - `!` is a token character;
   - periods and commas count when between digits;
   - tokens from the To, From, Subject and Return-Path lines and from URLs are marked
     (`Subject*free`);
   - a token never seen exactly falls back to less specific versions of itself.

   Implement them and measure.
2. **Presence, not occurrences.** Count each token once per message. Then `b/nbad` is exactly
   the fraction of spam containing the word (Stage 2), and the cap at 1 is never needed.
   Does it change the results?
3. **Smoothing instead of fudges (after Module 12, Estimation).** Gary Robinson's fix
   replaces the `min_count` cutoff and the 0.4 with a prior that a word's probability
   shrinks toward when it has few sightings.
4. **Your own mailbox.** Export your mail (e.g. Google Takeout's mbox), label a few hundred
   messages, train a personal filter, and add a CLI:
   `python -m spamfilter classify message.eml`.
5. **Same machine, different text.** Naive Bayes doesn't care that the text is email.
   Label financial-news headlines by the next day's move (up/down) and train the same
   filter.

## How the code maps to the math

| code | math | from the course |
|---|---|---|
| `bad[w] / nbad` | stand-in for P(w \| spam) | ≈ the fraction of spam containing `w` (Stage 2; exact in stretch goal 2) |
| `rb / (rg + rb)` | P(spam \| w) with equal priors | Bayes + total probability (Module 2, beats 4–5) |
| `p / (1 − p)` | the token's likelihood ratio | odds ↔ probability (Module 2, beat 7) |
| `g = 2·good[w]` | every LR halved | bias against false positives |
| `∏p / (∏p + ∏(1−p))` | posterior with conditionally independent tokens | odds form + conditional independence (Module 2, beats 7, 11) |
| `Σ ln(p/(1−p))` | total evidence L = log posterior odds | log-odds add (Module 2, beat 8) |
| `1/(1 + e^(−L))` | back from log-odds to a probability | P = O/(1+O) (Module 2, beat 7) |
