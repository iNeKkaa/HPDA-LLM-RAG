"""SQuAD-style EM / F1 and retrieval metrics."""
import re
import string
from collections import Counter


def _norm(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def exact_match(pred, golds):
    return float(any(_norm(pred) == _norm(g) for g in golds))


def f1(pred, golds):
    best = 0.0
    p = _norm(pred).split()
    for g in golds:
        g = _norm(g).split()
        common = sum((Counter(p) & Counter(g)).values())
        if common:
            prec, rec = common / len(p), common / len(g)
            best = max(best, 2 * prec * rec / (prec + rec))
    return best


def recall_at_k(retrieved, gold, k):
    return float(gold in retrieved[:k])


def reciprocal_rank(retrieved, gold):
    return 1.0 / (retrieved.index(gold) + 1) if gold in retrieved else 0.0
