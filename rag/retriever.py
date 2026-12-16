"""Partie recherche du RAG : modèle d'embedding + index vectoriel FAISS.

Les embeddings sont normalisés L2, donc le produit scalaire utilisé par FAISS
est la similarité cosinus.
"""
import faiss
import numpy as np
import torch
from sentence_transformers import SentenceTransformer


class Retriever:
    def __init__(self, model_name="BAAI/bge-small-en-v1.5", fp16=True,
                 index_type="flat", gpu_index=False):
        """
        model_name : modèle d'embedding du hub Hugging Face
        fp16 :       exécute le modèle d'embedding en demi-précision sur le GPU
        index_type : "flat" (recherche exacte) ou "ivfpq" (approchée, compressée)
        gpu_index :  place l'index FAISS sur le GPU (nécessite faiss-gpu)
        """
        self.model = SentenceTransformer(model_name, device="cuda")
        if fp16:
            self.model.half()
        self.index_type = index_type
        self.gpu_index = gpu_index
        self.index = None

        # Les modèles bge v1.5 sont entraînés avec cette instruction devant les requêtes
        # (pas devant les passages)
        self.query_prefix = ""
        if "bge" in model_name and "v1.5" in model_name:
            self.query_prefix = "Represent this sentence for searching relevant passages: "

    def embed(self, texts, is_query=False, batch_size=128):
        """Renvoie un tableau numpy float32 de forme (len(texts), dim)."""
        if is_query:
            texts = [self.query_prefix + t for t in texts]
        with torch.inference_mode():
            emb = self.model.encode(texts, batch_size=batch_size,
                                    normalize_embeddings=True, convert_to_numpy=True)
        return emb.astype(np.float32)  # FAISS n'accepte que du float32

    def build(self, passages, n_random=0):
        """Calcule l'embedding de tous les passages et construit l'index.

        n_random : ajoute autant de vecteurs unitaires aléatoires après les vrais
        passages, uniquement pour étudier l'évolution de la vitesse de recherche
        avec la taille de l'index (SQuAD a ~20k paragraphes au plus). Les vrais
        passages gardent leurs ids 0..N-1, donc les métriques de recherche restent valides.
        """
        x = self.embed(passages)
        dim = x.shape[1]
        if n_random:
            rng = np.random.default_rng(0)
            noise = rng.standard_normal((n_random, dim)).astype(np.float32)
            noise /= np.linalg.norm(noise, axis=1, keepdims=True)
            x = np.concatenate([x, noise])

        if self.index_type == "flat":
            # Recherche exacte : compare la requête à chaque vecteur
            index = faiss.IndexFlatIP(dim)
        else:
            # IVF-PQ : les vecteurs sont regroupés en clusters (IVF) et compressés (PQ).
            # Seuls `nprobe` clusters sont parcourus => plus rapide, moins exact.
            nlist = 4 * int(np.sqrt(len(x)))
            index = faiss.index_factory(dim, f"IVF{nlist},PQ{dim // 8}",
                                        faiss.METRIC_INNER_PRODUCT)

        # Passage sur le GPU *avant* l'entraînement, pour que l'entraînement IVF-PQ
        # (k-means) tourne aussi sur le GPU (sur CPU il prenait ~30 min à 1M vecteurs).
        if self.gpu_index:
            index = faiss.index_cpu_to_gpu(faiss.StandardGpuResources(), 0, index)

        if self.index_type != "flat":
            index.train(x)
            space = faiss.GpuParameterSpace() if self.gpu_index else faiss.ParameterSpace()
            space.set_index_parameter(index, "nprobe", 16)

        index.add(x)
        self.index = index

    def search(self, query_emb, k=5):
        """Renvoie les ids des k passages les plus proches pour chaque requête."""
        _, ids = self.index.search(query_emb, k)
        return ids
