"""Embedding model + FAISS index (CPU or GPU)."""
import faiss
import numpy as np
import torch
from sentence_transformers import SentenceTransformer


class Retriever:
    def __init__(self, model_name="BAAI/bge-small-en-v1.5", device="cuda",
                 fp16=True, index_type="flat", use_gpu_index=False):
        self.model = SentenceTransformer(model_name, device=device)
        if fp16 and device == "cuda":
            self.model.half()
        self.index_type = index_type
        self.use_gpu_index = use_gpu_index
        self.index = None
        # bge models expect this prefix on queries only
        self.query_prefix = "Represent this sentence for searching relevant passages: " \
            if "bge" in model_name and "-v1.5" in model_name else ""

    def embed(self, texts, batch_size=128, is_query=False):
        if is_query and self.query_prefix:
            texts = [self.query_prefix + t for t in texts]
        with torch.inference_mode():
            e = self.model.encode(texts, batch_size=batch_size,
                                  normalize_embeddings=True, convert_to_numpy=True)
        return e.astype(np.float32)

    def build(self, passages, batch_size=128):
        x = self.embed(passages, batch_size=batch_size)
        d = x.shape[1]
        if self.index_type == "flat":
            index = faiss.IndexFlatIP(d)
        elif self.index_type.startswith("ivfpq"):
            nlist = int(np.sqrt(len(x))) * 4
            index = faiss.index_factory(d, f"IVF{nlist},PQ{d // 8}", faiss.METRIC_INNER_PRODUCT)
            index.train(x)
            index.nprobe = 16
        else:
            raise ValueError(self.index_type)
        if self.use_gpu_index:
            index = faiss.index_cpu_to_gpu(faiss.StandardGpuResources(), 0, index)
        index.add(x)
        self.index = index
        return x

    def search(self, query_emb, k=5):
        scores, ids = self.index.search(query_emb, k)
        return scores, ids
