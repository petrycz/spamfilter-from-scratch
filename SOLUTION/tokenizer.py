"""Reference tokenizer — Graham, "A Plan for Spam" (2002)."""
import re

_HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_TOKEN = re.compile(r"[a-z0-9'$-]+")          # letters, digits, apostrophes, dollar signs, dashes


def tokenize(text):
    text = _HTML_COMMENT.sub("", text.lower())   # delete comments outright: "fr<!-- -->ee" -> "free"
    return [t for t in _TOKEN.findall(text) if not t.isdigit()]
