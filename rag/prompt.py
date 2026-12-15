"""Prompt shared by every generator, so all variants get exactly the same input."""

SYSTEM = ("Answer the question using only the context. "
          "Reply with a short answer, no explanation.")


def build_messages(question, contexts):
    """Chat messages with the retrieved passages numbered as context."""
    context = "\n\n".join(f"[{i + 1}] {c}" for i, c in enumerate(contexts))
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
    ]
