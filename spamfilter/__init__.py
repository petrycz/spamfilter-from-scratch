"""A Bayesian spam filter, after Paul Graham's "A Plan for Spam" (2002)."""
from .tokenizer import tokenize
from .bayes import SpamFilter
