"""Retrieval part of the RAG: embedding model + FAISS vector index.

Embeddings are L2-normalised, so the inner product used by FAISS is the
cosine similarity.
"""
import faiss
import numpy as np
import torch
from sentence_transformers import SentenceTransformer


class Retriever:
    def __init__(self, model_name="BAAI/bge-small-en-v1.5", fp16=True,
                 index_type="flat", gpu_index=False):
        """
        model_name: embedding model from the Hugging Face hub
        fp16:       run the embedding model in half precision on the GPU
        index_type: "flat" (exact search) or "ivfpq" (approximate, compressed)
        gpu_index:  move the FAISS index to the GPU (needs faiss-gpu)
        """
        self.model = SentenceTransformer(model_name, device="cuda")
        if fp16:
            self.model.half()
        self.index_type = index_type
        self.gpu_index = gpu_index
        self.index = None

        # bge v1.5 models are trained with this instruction in front of queries
        # (not in front of passages)
        self.query_prefix = ""
        if "bge" in model_name and "v1.5" in model_name:
            self.query_prefix = "Represent this sentence for searching relevant passages: "

    def embed(self, texts, is_query=False, batch_size=128):
        """Return a float32 numpy array of shape (len(texts), dim)."""
        if is_query:
            texts = [self.query_prefix + t for t in texts]
        with torch.inference_mode():
            emb = self.model.encode(texts, batch_size=batch_size,
                                    normalize_embeddings=True, convert_to_numpy=True)
        return emb.astype(np.float32)  # FAISS only takes float32

    def build(self, passages, n_random=0):
        """Embed all passages and build the index.

        n_random: add that many random unit vectors after the real passages,
        only to study how search speed scales with the index size (SQuAD has
        ~20k paragraphs at most). Real passages keep their ids 0..N-1, so the
        retrieval metrics stay valid.
        """
        x = self.embed(passages)
        dim = x.shape[1]
        if n_random:
            rng = np.random.default_rng(0)
            noise = rng.standard_normal((n_random, dim)).astype(np.float32)
            noise /= np.linalg.norm(noise, axis=1, keepdims=True)
            x = np.concatenate([x, noise])

        if self.index_type == "flat":
            # Exact search: compares the query with every vector
            index = faiss.IndexFlatIP(dim)
        else:
            # IVF-PQ: vectors are clustered (IVF) and compressed (PQ).
            # Only `nprobe` clusters are searched => faster, less exact.
            nlist = 4 * int(np.sqrt(len(x)))
            index = faiss.index_factory(dim, f"IVF{nlist},PQ{dim // 8}",
                                        faiss.METRIC_INNER_PRODUCT)

        # Move to the GPU *before* training, so IVF-PQ training (k-means) also
        # runs on the GPU (training on CPU took ~30 min at 1M vectors).
        if self.gpu_index:
            index = faiss.index_cpu_to_gpu(faiss.StandardGpuResources(), 0, index)

        if self.index_type != "flat":
            index.train(x)
            space = faiss.GpuParameterSpace() if self.gpu_index else faiss.ParameterSpace()
            space.set_index_parameter(index, "nprobe", 16)

        index.add(x)
        self.index = index

    def search(self, query_emb, k=5):
        """Return the ids of the k closest passages for each query."""
        _, ids = self.index.search(query_emb, k)
        return ids
