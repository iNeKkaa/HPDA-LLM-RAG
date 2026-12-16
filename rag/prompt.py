"""Prompt commun à tous les générateurs, pour que toutes les variantes reçoivent exactement la même entrée."""

SYSTEM = ("Answer the question using only the context. "
          "Reply with a short answer, no explanation.")


def build_messages(question, contexts):
    """Messages de chat avec les passages retrouvés, numérotés, comme contexte."""
    context = "\n\n".join(f"[{i + 1}] {c}" for i, c in enumerate(contexts))
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
    ]
