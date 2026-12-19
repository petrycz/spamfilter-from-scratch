"""
data.py — the SpamAssassin public mail corpus: download, parse, split.
Already written; you never edit it.

    python data.py        # downloads ~8 MB into data/ (once) and prints the counts

If the download fails with an SSL-certificate error on macOS, run the "Install
Certificates.command" that came with your Python (in /Applications/Python 3.x/), or
download the five tarballs listed in TARBALLS from BASE by hand into data/ and run it again.

The corpus (https://spamassassin.apache.org/old/publiccorpus/) is about 6,046 real emails
from 2002, hand-labelled: 4,150 ham (legitimate mail) and about 1,896 spam.
"""
import email
import hashlib
import os
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from collections import Counter, namedtuple
from email import policy

BASE = "https://spamassassin.apache.org/old/publiccorpus/"
TARBALLS = [                                  # (tarball, folder it unpacks to, label)
    ("20030228_easy_ham.tar.bz2",   "easy_ham",   0),
    ("20030228_easy_ham_2.tar.bz2", "easy_ham_2", 0),
    ("20030228_hard_ham.tar.bz2",   "hard_ham",   0),
    ("20030228_spam.tar.bz2",       "spam",       1),
    ("20030228_spam_2.tar.bz2",     "spam_2",     1),
]
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

Email = namedtuple("Email", "id group label raw")     # label: 1 = spam, 0 = ham; raw: bytes


def download(data_dir=DATA_DIR):
    """Fetch and unpack the five tarballs into data_dir (skips any folder already there).
    Downloads go to a .part file and unpack into a temporary folder, so an interrupted run
    never leaves a half-finished tarball or folder behind that a later run would trust."""
    os.makedirs(data_dir, exist_ok=True)
    for tarball, folder, _ in TARBALLS:
        if os.path.isdir(os.path.join(data_dir, folder)):
            continue
        path = os.path.join(data_dir, tarball)
        if not os.path.exists(path):         # a tarball you downloaded by hand is used as-is
            print(f"downloading {tarball} ...")
            urllib.request.urlretrieve(BASE + tarball, path + ".part")
            os.replace(path + ".part", path)
        tmp = tempfile.mkdtemp(dir=data_dir)
        try:
            with tarfile.open(path, "r:bz2") as tar:
                if sys.version_info >= (3, 12):
                    tar.extractall(tmp, filter="data")
                else:
                    tar.extractall(tmp)
            os.replace(os.path.join(tmp, folder), os.path.join(data_dir, folder))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        os.remove(path)


def have_corpus(data_dir=DATA_DIR):
    return all(os.path.isdir(os.path.join(data_dir, f)) for _, f, _ in TARBALLS)


def load_corpus(data_dir=DATA_DIR):
    """Every message as an Email(id, group, label, raw bytes). Skips each folder's 'cmds' file."""
    out = []
    for _, folder, label in TARBALLS:
        d = os.path.join(data_dir, folder)
        for name in sorted(os.listdir(d)):
            if name == "cmds" or name.startswith("."):
                continue
            with open(os.path.join(d, name), "rb") as f:
                out.append(Email(f"{folder}/{name}", folder, label, f.read()))
    return out


def _decode(payload, charset):
    try:
        return payload.decode(charset or "latin-1", errors="replace")
    except LookupError:                      # an unknown charset name in the header
        return payload.decode("latin-1", errors="replace")


def email_text(raw, headers=True):
    """The text a filter reads: the header lines (if headers=True), then every text/* part
    of the body, decoded from quoted-printable / base64 into plain characters.
    Attachments and images are skipped. HTML is kept as-is (tags, comments and all)."""
    msg = email.message_from_bytes(raw, policy=policy.compat32)
    parts = []
    if headers:
        parts.append("\n".join(f"{k}: {v}" for k, v in msg.items()))
    for part in msg.walk():
        if part.get_content_maintype() != "text":
            continue
        payload = part.get_payload(decode=True)
        if payload:
            parts.append(_decode(payload, part.get_content_charset()))
    return "\n".join(parts)


def split(emails, test_frac=0.3):
    """Deterministic train/test split: a message goes to test when a hash of its id says so,
    so the split is the same on every machine and every run."""
    train, test = [], []
    for e in emails:
        h = int(hashlib.md5(e.id.encode()).hexdigest(), 16) % 1000
        (test if h < 1000 * test_frac else train).append(e)
    return train, test


def load_split(headers=True, test_frac=0.3, data_dir=DATA_DIR):
    """(train_texts, train_labels, test_texts, test_labels), ready for SpamFilter.fit."""
    if not have_corpus(data_dir):
        download(data_dir)
    train, test = split(load_corpus(data_dir), test_frac)
    tx = lambda es: [email_text(e.raw, headers) for e in es]
    return tx(train), [e.label for e in train], tx(test), [e.label for e in test]


if __name__ == "__main__":
    download()
    corpus = load_corpus()
    train, test = split(corpus)
    print("messages per folder:", dict(Counter(e.group for e in corpus)))
    for name, part in (("train", train), ("test", test)):
        c = Counter(e.label for e in part)
        print(f"{name:5s}: {len(part):5d} messages  ({c[1]} spam, {c[0]} ham)")
