"""Données d'évaluation de tout le projet, construites à partir de SQuAD v1.1.

Pourquoi SQuAD : chaque question est fournie avec le paragraphe qui contient sa
réponse, et la réponse elle-même. On obtient ainsi, sur un seul jeu fixe :
  - une vérité terrain pour la recherche (le paragraphe de référence est-il dans le top-k ?)
  - une vérité terrain pour la réponse (EM / F1 de la réponse générée)

Corpus  = tous les paragraphes uniques du split de validation
          (+ paragraphes de train en option, uniquement pour agrandir l'index)
Requêtes = un échantillon aléatoire fixe de questions de validation
"""
from datasets import load_dataset


def load_squad_rag(n_questions=1000, n_distractors=0, seed=0):
    """Renvoie (passages, queries).

    passages : liste de chaînes, l'indice d'un passage est son id
    queries :  liste de dicts {question, answers, gold_pid}
    """
    val = load_dataset("rajpurkar/squad", split="validation")

    passages = []
    pid_of = {}  # texte du paragraphe -> id du passage (SQuAD répète chaque paragraphe)

    def add_passage(text):
        if text not in pid_of:
            pid_of[text] = len(passages)
            passages.append(text)
        return pid_of[text]

    # Échantillon fixe de questions (même graine => même jeu pour chaque expérience)
    queries = []
    for ex in val.shuffle(seed=seed).select(range(min(n_questions, len(val)))):
        queries.append({
            "question": ex["question"],
            "answers": ex["answers"]["text"],
            "gold_pid": add_passage(ex["context"]),
        })

    # L'ensemble complet des paragraphes de validation reste toujours dans le corpus
    for ex in val:
        add_passage(ex["context"])

    # Distracteurs optionnels issus du split train, pour tester un index plus grand
    if n_distractors:
        train = load_dataset("rajpurkar/squad", split="train")
        for text in train.unique("context")[:n_distractors]:
            add_passage(text)

    return passages, queries
