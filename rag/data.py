"""Evaluation corpus built from SQuAD v1.1.

Corpus  = unique contexts of the validation split (+ optional train contexts
          as distractors to grow the index).
Queries = validation questions, each with its gold passage id and gold answers.
This gives both retrieval ground truth (Recall@k, MRR) and answer ground
truth (EM / F1) on a fixed set shared by every variant.
"""
from datasets import load_dataset


def load_squad_rag(n_questions=1000, distractor_train_contexts=0, seed=0):
    val = load_dataset("rajpurkar/squad", split="validation")
    passages, pid_of = [], {}

    def add(ctx):
        if ctx not in pid_of:
            pid_of[ctx] = len(passages)
            passages.append(ctx)
        return pid_of[ctx]

    queries = []
    for ex in val.shuffle(seed=seed).select(range(min(n_questions, len(val)))):
        queries.append({
            "question": ex["question"],
            "answers": ex["answers"]["text"],
            "gold_pid": add(ex["context"]),
        })
    for ex in val:  # whole validation context set stays in the corpus
        add(ex["context"])
    if distractor_train_contexts:
        train = load_dataset("rajpurkar/squad", split="train")
        for ctx in train.unique("context")[:distractor_train_contexts]:
            add(ctx)
    return passages, queries
