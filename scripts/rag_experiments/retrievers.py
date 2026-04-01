import sys
from pathlib import Path
from typing import List, Optional, Dict, Any
import json

import faiss
import numpy as np
import torch
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from scripts.rag_experiments.schema import Chunk, SearchResult

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from inspiration.models import SPLADEEncoder


def simple_tokenize(text: str) -> List[str]:
    return [t for t in text.lower().split() if t]


def load_cached_embeddings(chunks_file: str, embedding_type: str = "dense") -> Optional[Dict[str, List[float]]]:
    """Load pre-computed embeddings from chunks.jsonl.
    
    Args:
        chunks_file: Path to chunks.jsonl with embedding columns
        embedding_type: "dense" or "splade"
        
    Returns:
        Dict mapping doc_id -> embedding (list for dense, sparse dict for splade), or None if not found
    """
    embeddings = {}
    embedding_key = f"embedding_{embedding_type}"
    
    try:
        with open(chunks_file, 'r', encoding='utf-8') as f:
            for line in f:
                chunk = json.loads(line)
                if embedding_key in chunk:
                    embeddings[chunk['doc_id']] = chunk[embedding_key]
        if embeddings:
            return embeddings
    except Exception as e:
        print(f"Warning: Could not load cached {embedding_type} embeddings: {e}")
    
    return None


class BM25Retriever:
    def __init__(self, chunks: List[Chunk]) -> None:
        self.chunks = chunks
        self.doc_tokens = [simple_tokenize(c.text) for c in chunks]
        self.model = BM25Okapi(self.doc_tokens)

    def search(self, query_text: str, top_k: int) -> List[SearchResult]:
        scores = self.model.get_scores(simple_tokenize(query_text))
        idx = np.argsort(scores)[::-1][:top_k]
        return [(self.chunks[i].doc_id, float(scores[i]), self.chunks[i].text) for i in idx]


class DenseRetriever:
    def __init__(
        self,
        chunks: List[Chunk],
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str = "cpu",
        cached_embeddings: Optional[Dict[str, List[float]]] = None,
        chunks_file: Optional[str] = None
    ) -> None:
        """Initialize Dense Retriever with optional cached embeddings.
        
        Args:
            chunks: List of Chunk objects
            model_name: SentenceTransformer model
            device: "cpu" or "cuda"
            cached_embeddings: Pre-computed embeddings dict (doc_id -> embedding list)
            chunks_file: Path to chunks.jsonl; will attempt to load embeddings if None provided
        """
        self.chunks = chunks
        self.model = SentenceTransformer(model_name, device=device)
        
        # Try to load cached embeddings
        if cached_embeddings is not None:
            self.doc_embeddings = np.array([cached_embeddings[c.doc_id] for c in chunks], dtype=np.float32)
            print(f"Loaded {len(self.doc_embeddings)} cached Dense embeddings")
        elif chunks_file is not None:
            cached = load_cached_embeddings(chunks_file, "dense")
            if cached is not None:
                self.doc_embeddings = np.array([cached[c.doc_id] for c in chunks], dtype=np.float32)
                print(f"Loaded {len(self.doc_embeddings)} cached Dense embeddings from {chunks_file}")
            else:
                # Fallback: compute embeddings
                corpus = [c.text for c in chunks]
                embeddings = self.model.encode(corpus, normalize_embeddings=True, batch_size=32, show_progress_bar=True)
                self.doc_embeddings = np.asarray(embeddings, dtype=np.float32)
        else:
            # Fallback: compute embeddings
            corpus = [c.text for c in chunks]
            embeddings = self.model.encode(corpus, normalize_embeddings=True, batch_size=32, show_progress_bar=True)
            self.doc_embeddings = np.asarray(embeddings, dtype=np.float32)
        
        dim = self.doc_embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(self.doc_embeddings)

    def encode(self, text: str) -> np.ndarray:
        vec = self.model.encode([text], normalize_embeddings=True)
        return np.asarray(vec, dtype=np.float32)

    def search_vec(self, query_vec: np.ndarray, top_k: int) -> List[SearchResult]:
        scores, idx = self.index.search(query_vec, top_k)
        out = []
        for i, s in zip(idx[0], scores[0]):
            out.append((self.chunks[i].doc_id, float(s), self.chunks[i].text))
        return out

    def search(self, query_text: str, top_k: int) -> List[SearchResult]:
        return self.search_vec(self.encode(query_text), top_k)


class SpladeRetriever:
    def __init__(
        self,
        chunks: List[Chunk],
        model_name: str = "naver/splade-cocondenser-ensembledistil",
        device: str = "cpu",
        cached_embeddings: Optional[Dict[str, Dict[str, float]]] = None,
        chunks_file: Optional[str] = None
    ) -> None:
        """Initialize SPLADE Retriever with optional cached embeddings.
        
        Args:
            chunks: List of Chunk objects
            model_name: SPLADE model name
            device: "cpu" or "cuda"
            cached_embeddings: Pre-computed sparse embeddings dict (doc_id -> sparse dict)
            chunks_file: Path to chunks.jsonl; will attempt to load embeddings if None provided
        """
        self.chunks = chunks
        self.device = device
        self.encoder = SPLADEEncoder(model_name=model_name).to(device)
        self.encoder.eval()
        
        # Try to load cached embeddings
        if cached_embeddings is not None:
            self.doc_reps = self._dict_to_sparse_tensor([cached_embeddings[c.doc_id] for c in chunks])
            print(f"Loaded {len(chunks)} cached SPLADE embeddings")
        elif chunks_file is not None:
            cached = load_cached_embeddings(chunks_file, "splade")
            if cached is not None:
                self.doc_reps = self._dict_to_sparse_tensor([cached[c.doc_id] for c in chunks])
                print(f"Loaded {len(chunks)} cached SPLADE embeddings from {chunks_file}")
            else:
                # Fallback: compute embeddings
                self._compute_embeddings(chunks)
        else:
            # Fallback: compute embeddings
            self._compute_embeddings(chunks)
    
    def _compute_embeddings(self, chunks: List[Chunk]) -> None:
        """Compute SPLADE embeddings for chunks."""
        reps: List[torch.Tensor] = []
        texts = [c.text[:512] for c in chunks]
        batch_size = 8
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch = texts[i : i + batch_size]
                rep = self.encoder.encode(batch).cpu()
                reps.append(rep)
        self.doc_reps = torch.cat(reps, dim=0)
    
    def _dict_to_sparse_tensor(self, sparse_dicts: List[Dict[str, float]]) -> torch.Tensor:
        """Convert list of sparse dicts to dense tensor for fast retrieval."""
        # Find max token ID to determine tensor size
        max_id = 0
        for sparse_dict in sparse_dicts:
            for token_id_str in sparse_dict.keys():
                max_id = max(max_id, int(token_id_str))
        
        # Create dense tensor
        dense = torch.zeros((len(sparse_dicts), max_id + 1), dtype=torch.float32)
        for i, sparse_dict in enumerate(sparse_dicts):
            for token_id_str, weight in sparse_dict.items():
                dense[i, int(token_id_str)] = weight
        
        return dense

    def encode(self, text: str) -> torch.Tensor:
        with torch.no_grad():
            rep = self.encoder.encode([text[:512]]).cpu()
        return rep

    def search_vec(self, query_rep: torch.Tensor, top_k: int) -> List[SearchResult]:
        scores = torch.matmul(query_rep, self.doc_reps.T).squeeze(0)
        top_idx = torch.topk(scores, k=min(top_k, scores.shape[0])).indices
        out = []
        for i in top_idx:
            idx = int(i.item())
            out.append((self.chunks[idx].doc_id, float(scores[idx].item()), self.chunks[idx].text))
        return out

    def search(self, query_text: str, top_k: int) -> List[SearchResult]:
        return self.search_vec(self.encode(query_text), top_k)
