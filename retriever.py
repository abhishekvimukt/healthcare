# retriever.py
"""
FAISS-powered retriever for efficient similarity search.
Exposes: retrieve_similar_docs(query: str, k: int) -> list[{"doc_id","score","doc"}]
"""

import hashlib
import numpy as np
import faiss
from typing import List, Dict, Any
from knowledge_base import get_all_doctors

EMBED_DIM = 128

# --- Embedding Function (remains the same) ---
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

# --- FAISS Index Setup ---
class FaissRetriever:
    def __init__(self):
        self.docs = get_all_doctors()
        self.index = None
        self._build_index()

    def _build_index(self):
        """Builds the FAISS index from the knowledge base."""
        embeddings = []
        for doc in self.docs:
            key_text = f"{doc.get('name','')}. {doc.get('specialization','')}. {doc.get('location','')}. {doc.get('description','')}"
            embeddings.append(deterministic_embedding(key_text))
        
        doc_vectors = np.array(embeddings).astype('float32')
        
        # Normalize vectors for cosine similarity search with IndexFlatIP
        faiss.normalize_L2(doc_vectors)
        
        self.index = faiss.IndexFlatIP(EMBED_DIM)
        self.index.add(doc_vectors)

    def search(self, query: str, k: int = 10) -> List[Dict[str, Any]]:
        """
        Searches the FAISS index for the top-k most similar documents.
        """
        query_vector = deterministic_embedding(query).reshape(1, -1).astype('float32')
        faiss.normalize_L2(query_vector)
        
        distances, indices = self.index.search(query_vector, k)
        
        results = []
        for i in range(len(indices[0])):
            doc_index = indices[0][i]
            sim_score = float(distances[0][i])
            results.append({
                "doc_id": self.docs[doc_index]["doc_id"],
                "score": sim_score,
                "doc": self.docs[doc_index]
            })
        return results

# --- Global Retriever Instance ---
# This creates a single retriever instance that builds its index on startup.
_retriever_instance = FaissRetriever()

def retrieve_similar_docs(query: str, k: int = 10) -> List[Dict[str, Any]]:
    """
    Search the in-memory knowledge base for documents most similar to the query.
    Returns top-k items with structure: {"doc_id", "score", "doc"}.
    """
    return _retriever_instance.search(query, k)
