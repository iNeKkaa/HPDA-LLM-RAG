"""Métriques de qualité.

Réponses :  Exact Match et F1, même normalisation que le script officiel SQuAD.
Recherche : Recall@k et rang réciproque (moyenné en MRR).
"""
import re
import string
from collections import Counter


def normalize(text):
    """Met en minuscules, retire la ponctuation, les articles et les espaces superflus."""
    text = text.lower()
    text = "".join(ch for ch in text if ch not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def exact_match(pred, golds):
    """1.0 si la prédiction est égale à l'une des réponses de référence après normalisation."""
    return float(any(normalize(pred) == normalize(g) for g in golds))


def f1(pred, golds):
    """F1 de recouvrement des tokens, meilleur score parmi les réponses de référence."""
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
    """1.0 si le passage de référence est dans les k premiers résultats."""
    return float(gold_id in retrieved_ids[:k])


def reciprocal_rank(retrieved_ids, gold_id):
    """1/rang du passage de référence, 0 s'il n'a pas été retrouvé."""
    if gold_id not in retrieved_ids:
        return 0.0
    return 1.0 / (retrieved_ids.index(gold_id) + 1)
