"""Requêtes envoyées pendant le profilage d'un serveur (slurm/profile_vllm.slurm).

Une vraie requête RAG (question SQuAD + 3 passages, ~560 tokens de prompt), en deux phases
profilées séparément :
  prefill  max_tokens=1   : presque tout le temps est dans le calcul du prompt
  decode   128 tokens     : presque tout le temps est dans la génération token par token
Chaque phase envoie la requête plusieurs fois, l'une après l'autre (1 utilisateur).
"""
import argparse

from openai import OpenAI

from rag.data import load_squad_rag
from rag.prompt import build_messages


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--api-url", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--phase", choices=["prefill", "decode"], required=True)
    p.add_argument("--repeat", type=int, default=5)
    args = p.parse_args()

    passages, queries = load_squad_rag(n_questions=args.repeat)
    client = OpenAI(base_url=args.api_url, api_key="none")
    max_tokens = 1 if args.phase == "prefill" else 128

    for q in queries:
        # Passage de référence + les deux suivants : un prompt de RAG réaliste
        gold = q["gold_pid"]
        contexts = [passages[(gold + i) % len(passages)] for i in range(3)]
        r = client.chat.completions.create(
            model=args.model, messages=build_messages(q["question"], contexts),
            max_tokens=max_tokens, temperature=0,
            # ignore_eos : la génération va jusqu'à max_tokens (même longueur à chaque fois)
            extra_body={"ignore_eos": True,
                        "chat_template_kwargs": {"enable_thinking": False}})
        print(args.phase, "prompt", r.usage.prompt_tokens, "tokens générés", r.usage.completion_tokens)


if __name__ == "__main__":
    main()
