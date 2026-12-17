"""Texte de calibration pour llama-imatrix (quantification maison).

llama-imatrix fait passer ce texte dans le modèle BF16 et mesure, pour chaque poids, à quel
point il compte sur des entrées représentatives. llama-quantize s'en sert ensuite pour
garder plus de précision sur les poids importants (matrice d'importance, « imatrix »).

On calibre sur NOTRE tâche : des prompts RAG au même format que le pipeline (consigne,
passages numérotés, question), tirés du split train de SQuAD. Le split validation sert à
l'évaluation : on ne le touche pas, sinon la calibration verrait les questions du test.

Utilisation : python -m rag.calib --out calib.txt --n 400
"""
import argparse
import random

from datasets import load_dataset

from rag.prompt import SYSTEM


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=400, help="nombre de prompts")
    p.add_argument("--k", type=int, default=3, help="passages par prompt (comme le pipeline)")
    args = p.parse_args()

    train = load_dataset("rajpurkar/squad", split="train")
    contexts = sorted(set(train["context"]))
    rng = random.Random(0)
    rows = rng.sample(range(len(train)), args.n)

    with open(args.out, "w", encoding="utf-8") as f:
        for i in rows:
            ex = train[i]
            # Le bon passage parmi k-1 passages au hasard, à une place au hasard, comme
            # après une recherche FAISS.
            passages = rng.sample(contexts, args.k - 1)
            passages.insert(rng.randrange(args.k), ex["context"])
            ctx = "\n\n".join(f"[{j + 1}] {c}" for j, c in enumerate(passages))
            f.write(f"{SYSTEM}\n\nContext:\n{ctx}\n\nQuestion: {ex['question']}\n"
                    f"Answer: {ex['answers']['text'][0]}\n\n")
    print(f"{args.n} prompts écrits dans {args.out}")


if __name__ == "__main__":
    main()
