# Build a Bayesian Spam Filter — guided capstone

**What you'll build:** the filter from Paul Graham's
[A Plan for Spam](https://www.paulgraham.com/spam.html) (2002), the essay that made Bayesian
spam filtering mainstream. You'll train it on about 6,000 real, hand-labelled emails from the
[SpamAssassin public corpus](https://spamassassin.apache.org/old/publiccorpus/readme.html)
and grade it on mail it has never seen. You'll also measure what each of Graham's
hand-tuned choices actually does. The whole filter is about 90 lines of Python, using
only the standard library.

**Read first:** *A Plan for Spam* (short). Focus on how each token's spam probability is
estimated, and how the 15 "most interesting" tokens are combined. Save the follow-up,
[Better Bayesian Filtering](https://paulgraham.com/better.html) (2003), for the stretch goals.

**Prerequisites:** these probability-course modules. Each one is cited again where it's used.
- **Module 2 (Conditioning, Independence & Bayes):**
  - total probability (beat 4)
  - Bayes' theorem (beat 5)
  - updating on several pieces of evidence (beat 6)
  - the odds form and the likelihood ratio (beat 7)
  - log-odds (beat 8)
  - "at least one" and P(none) = (1 − p)ⁿ (beat 10)
  - conditional independence (beat 11)
- **Module 3 (Discrete Random Variables):**
  - E[aX + b] = a·E[X] + b (beat 4)
  - Var(aX) = a²·Var X (beat 5)
  - the √n law (beat 9)
  - binomial mean and variance (beat 10)
  - how precise an estimated rate is: E[F] = q, SD(F) = √(q(1 − q)/n), and about 1/√(nq)
    of the rate for a rare event (beat 14)
- **Module 1, beat 12:** the birthday problem's 1 − x ≈ e⁻ˣ.
- **Calculus, Module 1:** the log laws.

**What's genuinely new:** almost nothing in the math. A spam filter is Module 2's
repeated-test calculation, run with thousands of "tests" (words) learned from data. Two
things are new. First, the probabilities are *estimated by counting*, and estimates from
few counts are unreliable (Stage 3). Second, the independence assumption is *wrong* for
words, and you'll see exactly how that shows up (Stage 6).

**How the stages are graded (read once):**
- **You write the filter itself:** `spamfilter/tokenizer.py` and `spamfilter/bayes.py` are
  stubs you fill in, checked by `pytest`. The suite starts all-red; turn it green stage by
  stage.
- **Everything around it is provided**, so no time goes on plumbing:
  - `data.py`: download, parsing and the train/test split;
  - `spamfilter/metrics.py`: the error rates and their error bars;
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

**Why hold mail out.** The filter learns its numbers from the training mail. Graded on the
same mail, it gets credit for memorizing rather than generalizing (the micrograd capstone's
held-out batch made the same point). Every number you report comes from the 30% it never
saw.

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

**What should the ratio estimate?** The evidence a message gives is whether it *contains*
`w`: Stage 4 scores each distinct token once. So the probability Bayes needs is
**P(w | spam)**, the chance that a spam message contains `w`. Its natural estimate is the
**fraction of spam messages containing `w`**.

Graham's ratio is not quite that. He counts *occurrences* (every repeat counts) but divides
by *messages*, so `bad[w] / nbad` is "occurrences of `w` per spam message." The two agree
when no message uses `w` twice. Otherwise Graham's ratio runs high: a spam that says "free"
three times adds 3 to the count, but it is still one message containing "free." The ratio
can even pass 1, which is why Stage 3 caps it at 1.

**Why a fraction estimates a probability** (Module 3, beat 14). Suppose each spam contains
`w` independently with probability q. The fraction F of the nbad training spams that contain
it is the average of nbad indicators (1 if that spam contains `w`, 0 if not), so:
- E[F] = q for every nbad: F is centred on the true value;
- SD(F) = √(q(1 − q)/nbad). This is the estimate's **typical error**: how far F typically
  lands from q across the training sets you could have drawn. It measures distance from q
  only because E[F] = q;
- for a rare word, SD(F)/q ≈ 1/√(nbad·q): one over the root of the *expected* number of
  spams containing it.

For example, "free" in a quarter of spam (q = 0.25) with nbad = 1,358 gives
SD = √(0.25 · 0.75 / 1358) ≈ 0.012, so the measured fraction typically lands within about
0.012 of 0.25. All of this needs the estimate to be centred on q, and the next paragraph
shows Graham's ratio isn't.

**What Graham's ratio estimates instead.** Let Cⱼ be the number of times `w` occurs in spam
j, so b = C₁ + ⋯ + Cₙ. By linearity (Module 3, beat 6), E[b/nbad] = E[C], the mean number
of occurrences per spam. Every spam that contains `w` has at least one occurrence, so
Cⱼ ≥ Iⱼ (the indicator that spam j contains `w`), and E[C] ≥ E[I] = q. So Graham's ratio
estimates something at least as large as P(w | spam), and equal to it only when nobody
repeats the word.

How much that matters here: on this corpus, 105 tokens occur more than once per spam on
average. The HTML tag `font` appears about 23 times per spam and 2.7 times per ham. Both
ratios are capped at 1, so its probability comes out 0.5, no evidence at all. Yet 52% of
spam contains it against 5% of ham, which by message counts gives p ≈ 0.85. Stretch goal 2
measures what this does to the whole filter.

Stage 3 uses that SD to decide when a count is too small to trust.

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
*evidence alone* says. The base rate comes back in Stage 5, when you ask what share of
flagged mail really is spam.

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
2. **Skip rare tokens: if `g + b < 5`, no probability.** How far off is the estimate for
   a rare word? Module 3, beat 14: relative to the rate itself, the typical error is
   ```
   SD / q = √((1 − q)/(n·q)) ≈ 1/√k        k = n·q, the expected number of sightings
   ```
   Take a word that turns up in about 1 of the 1,358 training spams, so k ≈ 1: the
   estimate is typically off by 100% of its own value, and the same word could just as
   easily have shown up 0 or 2 times. Five sightings: 1/√5 ≈ 45%. Yet the formula would give a word seen
   once in spam p = 0.99. Graham's cutoff of 5 (he
   gives no reason for 5) treats anything rarer as unknown instead. Since `g` is
   doubled, a ham word qualifies after 3 sightings and a spam word only after 5. That's the
   same bias again.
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

So, with `g` and `b` as the (doubled) counts:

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

**Concept — compute it in log-odds, or it breaks on long messages.** With 15 tokens the
products are at least 0.01¹⁵ = 10⁻³⁰, which is fine. But Stage 6 also scores messages on
*every* token, hundreds of them. There 0.01²⁰⁰ = 10⁻⁴⁰⁰ is below the smallest positive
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
with `10**`. For very negative L, `math.exp(-L)` overflows. In that case use the equivalent
form e^L/(1 + e^L).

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
the same on every run. Graham doesn't say why he chose 15. Stage 6 shows what happens
without the cap: small per-token biases and correlated tokens pile up.

**Your task.** Implement `combine(probs)` (in log-odds) and
`most_interesting(tokens, table, n=15, unknown=0.4)`, which returns `(token, p)` pairs,
farthest from 0.5 first.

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

**Try it first.** Suppose a filter catches 86% of spam and wrongly flags 0.23% of ham.
1. In a mailbox that is 30% spam, what share of flagged messages is really spam?
2. What about a mailbox that is 1% spam?

<details><summary>Answers</summary>

This is Bayes again (beat 5): "flagged" is the positive test, "spam" is the disease.
1. 0.86·0.30 / (0.86·0.30 + 0.0023·0.70) = 0.258 / 0.2596 ≈ **0.994**.
2. 0.86·0.01 / (0.86·0.01 + 0.0023·0.99) = 0.0086 / 0.01088 ≈ **0.79**. One flag in five is
   a real email. The same filter looks very different with a different base rate.

</details>

**Concept — grading.** Compare predictions with the true labels on the test set:

| | predicted spam | predicted ham |
|---|---|---|
| **really spam** | tp (caught) | fn (missed) |
| **really ham**  | fp (**false positive**) | tn |

From the table come three rates:
- **catch rate** tp/(tp + fn), the share of spam caught;
- **false-positive rate** fp/(fp + tn), the share of real mail lost;
- **precision** tp/(tp + fp), the share of flagged mail that really is spam.

Report the catch rate and the false-positive rate separately. A single "accuracy" number
would let a lost real email be bought back by one more caught spam, and Graham's whole
design says those aren't worth the same.

**Concept — how sure is a rate?** A rate measured on the test set is itself an estimate:
on a different 538 spams it would come out a little different. Its SD, the typical error
from Stage 2, says by how much.

*A measured rate.* If each of n test spams is caught independently with probability c, the
catch rate tp/n is an estimated rate like Stage 2's F, so its **SD is √(c(1 − c)/n)**
(Module 3, beat 14). You don't know c, so plug in the measured rate, as beat 14 does. With
c ≈ 0.86 on n ≈ 540 test spams that's about **±1.5 points**.

How far off can a measurement land? Module 6 will prove Chebyshev's inequality: a quantity
lands k or more SDs from its mean at most 1/k² of the time. So a gap of 2 SDs (3 points) is
unremarkable, since that much happens up to 25% of the time by chance. A gap of 9 SDs
happens at most 1/81 ≈ 1.2% of the time. Treat this as a rough yardstick, not a test. Two
filter variants are graded on the *same* messages, so their errors are linked. Module 14
does the comparison properly.

*Zero errors.* You'll likely see **0 false positives**. That doesn't mean the rate is 0.
Ask: how large could the true rate r be, and still give 0 false positives in n hams fairly
often (at least 5% of the time)? Each ham is flagged independently with probability r, so

```
P(0 false positives) = (1 − r)ⁿ                               (P(none), Module 2, beat 10)
set it equal to 0.05:   (1 − r)ⁿ = 0.05   ⇒   r = 1 − 0.05^(1/n)        ← exact

for small r,  ln(1 − r) ≈ −r       (take ln of 1 − x ≈ e⁻ˣ, the birthday step, Module 1 beat 12)
so  n·(−r) ≈ ln 0.05   ⇒   r ≈ ln(20)/n ≈ 3.0/n                     ← the "rule of three"
```

Graham's "zero false positives out of about 4,000 legitimate emails" (*Better Bayesian
Filtering*, footnote 4) allows a true rate up to about 0.075%. On
this test set's roughly 1,300 ham, it's about 0.23%. (Module 14 will call this a 95% upper
confidence bound.)

**Your task.** Implement the `SpamFilter` methods in `bayes.py`. The grading formulas above
are already in `spamfilter/metrics.py` (a line or two each; skim it to see them as code),
and `evaluate.py` prints the report card.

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
pytest -q tests/test_filter.py          # toy corpus, metrics, and — once data.py has run —
                                        # the real corpus: catch >= 80%, false positives <= 0.5%
python evaluate.py                      # the report card for your filter
```

You should see roughly this (the exact numbers can shift slightly with the corpus download):

```
test set: 538 spam, 1296 ham
{'tp': 465, 'fp': 0, 'tn': 1296, 'fn': 73}
catch rate 86.4%  (± 1.5 points, 1 SD)
false-positive rate 0.00%   precision 100.00%
0 false positives in 1296: the true rate could still be up to 0.23%  (rule of three: 0.23%)
```

**Read the missed spam.** Among its most interesting tokens are header names like
`x-mailscanner` (0.01) and `errors-to` (0.11), next to spam words like `guaranteed` and
`removal`. About two thirds of this corpus's ham arrived through mailing lists (it has a `List-Id`
header), against about one spam in eight, so the filter learned
"mailing-list headers ⇒ ham", and spam *sent through* a mailing list slips past. That's
the price of learning from data: the filter learns whatever separates the training mail,
including accidents of how it was collected. Graham reported missing under 5 spams in
1,000 on his own mail; the essay doesn't say how he tested. This corpus, with its
list-delivered spam, gives about 86%.

---

## Stage 6 — Experiments: what the independence assumption costs, and what the knobs do

This is the actual lesson. `python evaluate.py --experiments` runs all three experiments
on your filter and saves two plots, `scores.png` and `tradeoff.png`. Before each result,
predict what you'll see.

**(a) Where do the scores land?** `scores.png` is a histogram of `f.score(x)` over the test
set, ham and spam in different colours, on a log-scale y axis. The script also counts how
many scores fall between 0.01 and 0.99.

![score histogram](docs/target_scores.png)

*About 25 of 1,834.* Almost every message scores within 0.01 of 0 or 1. That alone
proves nothing, since a perfect filter would pile up there too. So test whether the scores
are *honest*.

**Try it.** About 1,350 test messages score below 0.01. If those scores were honest
probabilities, at most 1% of them, about 13, would be spam. How many do you expect? The
script prints the count.

<details><summary>Answer</summary>

About **57**, or 4.2%: four times what the scores claim. (Above 0.99 the scores hold up:
about 456 messages, none of them ham.)

</details>

The filter is **overconfident**, and the independence assumption is why. In the scam above,
`nigeria`, `beneficiary`, `transaction` and `modalities` are four views of *one* fact (this
is a Nigerian-money scam). The formula multiplies them as four independent pieces of
evidence, so the same evidence is counted four times. The score is a good *ranking* but not
an honest probability.

**(b) The threshold barely matters; the doubling is the real knob.** The script re-grades with
threshold 0.5, 0.9 and 0.99, then holds the threshold at 0.9 and refits with `double` =
1, 1.5, 2, 3, 4. Which do you expect to matter more? You should see roughly:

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

*Why the difference is so large*, in log₁₀-odds:
- Raising the threshold from 0.9 to 0.99 raises the bar from odds 9 to odds 99. That's
  log₁₀ 99 − log₁₀ 9 ≈ 1.04 more evidence needed.
- Doubling the ham counts halves **each** token's LR (Stage 3: p/(1 − p) = rb/(2·rg)), which
  subtracts log₁₀ 2 ≈ 0.30 per token. Over the same 15 tokens that's 15 × 0.30 ≈ **4.5**,
  a factor of 2¹⁵ ≈ 33,000 in odds.

Because the scores are piled at the extremes, nudging the line in the middle catches almost
nobody. The doubling moves the evidence itself. The 4.5 is exact only for a message whose
15 tokens stay the same and aren't capped or clamped. In practice the doubling does even
more: a ham word seen 3 or 4 times now passes the `min_count` cutoff and turns from unknown
(0.4) into strong ham evidence, and the winning 15 change. On this test set, 1.5 looks
better than Graham's 2: more spam caught, still no false positives. But 0 in 1,296 only
bounds the rate at about 0.23% (Stage 5), so tuning against so few errors is guesswork.

**(c) Take each fudge away.** The script refits with one change at a time:

| variant | catch rate | false positives | what it shows |
|---|---|---|---|
| Graham (all on) | 86.4% | 0 | the baseline |
| no clamps (`lo=1e-6, hi=1-1e-6`) | 86.8% | 0 | within the ±1.5-point typical error |
| `min_count=1` | 90.3% | 2 | rare words' estimates are unreliable (Stage 3): more caught, but real mail lost |
| `unknown=0.5` | 86.4% | 0 | unknowns (distance 0.1) rarely make the top 15 |
| `n_interesting=5` | 89.2% | 2 | fewer clues, each more decisive |
| all tokens (`n_interesting=10**9`) | 73.4% | 0 | small biases pile up (below) |
| all tokens, `double=1, unknown=0.5` | 96.7% | **11** | double counting, both ways |
| top 15, `double=1, unknown=0.5` | 94.6% | 3 | the fair comparison for the row above |
| body only (`load_split(headers=False)`) | 81.6% | 0 | the headers carry real evidence |

*Why "all tokens" collapses with Graham's settings.* Each word equally common in both
classes gets p = 1/3 after the doubling, which adds log₁₀(½) ≈ −0.30. Each unknown word
gets 0.4, which adds log₁₀(0.4/0.6) ≈ −0.18. With the cap, such words rarely count: they
sit too close to 0.5 to make the top 15. Without it, they're summed over the hundreds of
mostly neutral tokens in a long message, and they bury the spam evidence. Remove both biases and every-token scoring catches more spam, but loses 11 real
emails instead of 3. Summing hundreds of correlated tokens makes verdicts more extreme in
both directions. That's one good reason for the cap at 15.

Use `rate_sd` to judge each difference. It's ±1.5 points on the catch rate, so "no clamps"
(+0.4) is indistinguishable from the baseline. "All tokens" is 13 points worse. Treat its
73.4% as exact for a moment: the baseline would then have to be off by 13/1.5 ≈ 9 of its own
SDs, which Chebyshev's bound (Stage 5) allows at most 1/81 ≈ 1.2% of the time. That ignores
the second rate's own typical error; Module 14 handles both at once.

---

## Stage 7 — Ship it

```bash
git init && git add . && git commit -m "Bayesian spam filter after Graham's A Plan for Spam: tokenizer, naive Bayes in log-odds, evaluation"
git remote add origin git@github.com:<you>/spamfilter-from-scratch.git
git branch -M main && git push -u origin main
```

Put your own report card and the Stage 6 tables in the README.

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
3. **A time-honest split.** Train on the 2002 folders (`easy_ham`, `hard_ham`, `spam`) and
   test on the later ones (`easy_ham_2`, `spam_2`). Spam changes over time, and a random
   split hides that.
4. **Smoothing instead of fudges.** Gary Robinson's fix replaces the `min_count` cutoff and
   the 0.4 with a prior that a word's probability shrinks toward when it has few sightings.
   It's a Beta prior with conjugate updating: build it after Module 12 (Estimation).
5. **Your own mailbox.** Export your mail (e.g. Google Takeout's mbox), label a few hundred
   messages, train a personal filter, and add a CLI:
   `python -m spamfilter classify message.eml`.
6. **Same machine, different text.** Naive Bayes doesn't care that the text is email.
   Label financial-news headlines by the next day's move (up/down) and train the same
   filter. The Stage 5 statistics will tell you whether its edge is skill or luck (Module 3,
   beat 10's question about a strategy's win record).

## How the code maps to the math

| code | math | from the course |
|---|---|---|
| `bad[w] / nbad` | estimate of P(w \| spam); SD √(q(1−q)/n) | the precision of an estimated rate (Module 3, beat 14) |
| `rb / (rg + rb)` | P(spam \| w) with equal priors | Bayes + total probability (Module 2, beats 4–5) |
| `p / (1 − p)` | the token's likelihood ratio | odds ↔ probability (Module 2, beat 7) |
| `g = 2·good[w]` | every LR halved | bias against false positives |
| `∏p / (∏p + ∏(1−p))` | posterior with conditionally independent tokens | odds form + conditional independence (Module 2, beats 7, 11) |
| `Σ ln(p/(1−p))` | total evidence L = log posterior odds | log-odds add (Module 2, beat 8) |
| `1/(1 + e^(−L))` | back from log-odds to a probability | P = O/(1+O) (Module 2, beat 7) |
| `tp/(tp+fp)` | P(spam \| flagged) | Bayes with a base rate (Module 2, beat 5) |
| `√(c(1−c)/n)` | SD of a measured rate | Module 3, beat 14, with the measured rate plugged in |
| `1 − α^(1/n) ≈ 3/n` | largest rate consistent with 0 errors | P(none) = (1−r)ⁿ (Module 2, beat 10), 1−x ≈ e⁻ˣ (Module 1, beat 12) |
