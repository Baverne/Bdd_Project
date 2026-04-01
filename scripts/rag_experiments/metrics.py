"""
Retrieval metrics for RAG evaluation.

NOTE: This module computes ONLY retrieval-level metrics (MRR, Recall, nDCG).
Answer quality evaluation is handled separately in llm_judge.py using LLM-as-Judge + ROUGE.
"""

from typing import Dict, List
import numpy as np
from sklearn.metrics import ndcg_score


def retrieval_metrics(pred_doc_ids: List[str], relevant_doc_ids: List[str]) -> Dict[str, float]:
    """Compute retrieval metrics using multi-reference ground truth.
    
    Args:
        pred_doc_ids: List of retrieved document IDs (ranked)
        relevant_doc_ids: List of relevant document IDs (can be multiple)
        
    Returns:
        Dict with retrieval metrics: mrr, ndcg
    """
    if not relevant_doc_ids:
        return {"mrr": 0.0, "ndcg": 0.0}
    
    mrr = 0.0
    ndcg_val = 0.0
    
    # MRR: reciprocal of first relevant doc
    for rank, doc_id in enumerate(pred_doc_ids, start=1):
        if doc_id in relevant_doc_ids:
            mrr = 1.0 / rank
            break
    
    # nDCG: multi-relevance aware
    y_true = np.array([[1.0 if d in relevant_doc_ids else 0.0 for d in pred_doc_ids]], dtype=np.float32)
    y_score = np.array([list(reversed(range(1, len(pred_doc_ids) + 1)))], dtype=np.float32)
    
    try:
        ndcg_val = float(ndcg_score(y_true, y_score, k=len(pred_doc_ids)))
    except Exception:
        ndcg_val = 0.0
    
    return {"mrr": mrr, "ndcg": ndcg_val}

