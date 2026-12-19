"""
tokenizer.py — turn an email's text into tokens, the filter's pieces of evidence.

Follow GUIDE.md:
  Stage 1  ->  tokenize(text)

Tests in tests/test_tokenizer.py go green when it's done.
"""


def tokenize(text):
    """Graham's 2002 rules:
      - lowercase the text;
      - token characters are the ASCII letters a-z, the digits 0-9, dashes, apostrophes and
        dollar signs; every other character separates tokens (so use [a-z0-9'$-], not \\w,
        which would also admit accented letters and underscores);
      - drop tokens that are all digits;
      - delete HTML comments <!-- ... --> (even multi-line) without letting them separate anything.
    Returns the tokens in order, repeats included."""
    raise NotImplementedError("Stage 1")
