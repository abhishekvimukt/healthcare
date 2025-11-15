# retriever.py
"""
Deterministic in-memory retriever using a hash-based pseudo-embedding.
Exposes: retrieve_similar_docs(query: str, k: int) -> list[{"doc_id","score","doc"}]
"""

import hashlib
import numpy as np
from typing import List, Dict, Any
from knowledge_base import get_all_doctors

EMBED_DIM = 128


def deterministic_embedding(text: str, dim: int = EMBED_DIM) -> np.ndarray:
    """
    Deterministic pseudo-embedding using SHA256 digest.
    Same input -> same vector, reproducible for demos / tests.
    """
    if text is None:
        text = ""
    h = hashlib.sha256(text.encode("utf-8")).digest()
    arr = np.frombuffer(h, dtype=np.uint8).astype(np.float32)
    if arr.size < dim:
        repeats = int(np.ceil(dim / arr.size))
        arr = np.tile(arr, repeats)[:dim]
    else:
        arr = arr[:dim]
    v = arr - arr.mean()
    norm = np.linalg.norm(v)
    if norm == 0:
        return v
    return v / norm


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity in [-1, 1]"""
    # Defensive: if zero norm, return -1
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0 or nb == 0:
        return -1.0
    return float(np.dot(a, b) / (na * nb))


def retrieve_similar_docs(query: str, k: int = 10) -> List[Dict[str, Any]]:
    """
    Search the in-memory knowledge base for documents most similar to the query.
    Returns top-k items with structure: {"doc_id", "score", "doc"}.
    Score is cosine similarity between deterministic embeddings.
    """
    docs = get_all_doctors()
    qv = deterministic_embedding(query)
    results = []
    for d in docs:
        key_text = f"{d.get('name','')}. {d.get('specialization','')}. {d.get('location','')}. {d.get('description','')}"
        dv = deterministic_embedding(key_text)
        sim = cosine_similarity(qv, dv)
        results.append({"doc_id": d["doc_id"], "score": sim, "doc": d})
    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:k]
