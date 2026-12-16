"""Reranker : reclasse les passages trouvés par FAISS avec un modèle cross-encoder.

FAISS compare deux vecteurs calculés séparément (question, passage) : rapide mais
approximatif. Le cross-encoder lit la question ET le passage ensemble : plus juste,
mais il faut un passage du modèle par candidat. D'où le schéma classique : FAISS
ramène N candidats (p. ex. 20), le reranker garde les k meilleurs (p. ex. 3).
"""
import torch
from sentence_transformers import CrossEncoder


class Reranker:
    def __init__(self, model_name="cross-encoder/ms-marco-MiniLM-L6-v2"):
        # FP16, comme le modèle d'embedding
        self.model = CrossEncoder(model_name, device="cuda",
                                  model_kwargs={"torch_dtype": torch.float16})

    def rerank(self, question, passages, ids, k):
        """Renvoie les k ids (parmi `ids`) les mieux notés pour la question."""
        scores = self.model.predict([(question, passages[j]) for j in ids], batch_size=len(ids))
        order = sorted(range(len(ids)), key=lambda i: -scores[i])
        return [ids[i] for i in order[:k]]
