"""Quality metrics.

Answers:   Exact Match and F1, same normalisation as the official SQuAD script.
Retrieval: Recall@k and reciprocal rank (averaged into MRR).
"""
import re
import string
from collections import Counter


def normalize(text):
    """Lowercase, remove punctuation, articles and extra spaces."""
    text = text.lower()
    text = "".join(ch for ch in text if ch not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def exact_match(pred, golds):
    """1.0 if the prediction equals one of the gold answers after normalisation."""
    return float(any(normalize(pred) == normalize(g) for g in golds))


def f1(pred, golds):
    """Token overlap F1, best score over the gold answers."""
    pred_tokens = normalize(pred).split()
    best = 0.0
    for gold in golds:
        gold_tokens = normalize(gold).split()
        common = sum((Counter(pred_tokens) & Counter(gold_tokens)).values())
        if common == 0:
            continue
        precision = common / len(pred_tokens)
        recall = common / len(gold_tokens)
        best = max(best, 2 * precision * recall / (precision + recall))
    return best


def recall_at_k(retrieved_ids, gold_id, k):
    """1.0 if the gold passage is in the first k results."""
    return float(gold_id in retrieved_ids[:k])


def reciprocal_rank(retrieved_ids, gold_id):
    """1/rank of the gold passage, 0 if it was not retrieved."""
    if gold_id not in retrieved_ids:
        return 0.0
    return 1.0 / (retrieved_ids.index(gold_id) + 1)
