"""Evaluation data for the whole project, built from SQuAD v1.1.

Why SQuAD: every question comes with the paragraph that contains its answer
and the answer itself. That gives us, on one fixed set:
  - a retrieval ground truth (is the gold paragraph in the top-k?)
  - an answer ground truth (EM / F1 of the generated answer)

Corpus  = all unique paragraphs of the validation split
          (+ optional train paragraphs, only to make the index bigger)
Queries = a fixed random sample of validation questions
"""
from datasets import load_dataset


def load_squad_rag(n_questions=1000, n_distractors=0, seed=0):
    """Return (passages, queries).

    passages: list of strings, the index of a passage is its id
    queries:  list of dicts {question, answers, gold_pid}
    """
    val = load_dataset("rajpurkar/squad", split="validation")

    passages = []
    pid_of = {}  # paragraph text -> passage id (SQuAD repeats each paragraph)

    def add_passage(text):
        if text not in pid_of:
            pid_of[text] = len(passages)
            passages.append(text)
        return pid_of[text]

    # Fixed sample of questions (same seed => same set for every experiment)
    queries = []
    for ex in val.shuffle(seed=seed).select(range(min(n_questions, len(val)))):
        queries.append({
            "question": ex["question"],
            "answers": ex["answers"]["text"],
            "gold_pid": add_passage(ex["context"]),
        })

    # The full validation paragraph set always stays in the corpus
    for ex in val:
        add_passage(ex["context"])

    # Optional distractors from the train split, to test a larger index
    if n_distractors:
        train = load_dataset("rajpurkar/squad", split="train")
        for text in train.unique("context")[:n_distractors]:
            add_passage(text)

    return passages, queries
