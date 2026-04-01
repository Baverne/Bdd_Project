"""
Embedding caching and pre-computation module.

Adds embedding columns to chunks.jsonl for Dense and SPLADE models.
Embeddings are computed once and reused across pipeline runs.
"""

import json
import sys
from pathlib import Path
from typing import List, Dict, Any
import numpy as np
import torch
from tqdm import tqdm
from sentence_transformers import SentenceTransformer

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from inspiration.models import SPLADEEncoder


def add_embeddings_to_chunks(
    chunks_file: str,
    output_file: str = None,
    dense_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    splade_model: str = "naver/splade-cocondenser-ensembledistil",
    batch_size: int = 32,
    skip_splade: bool = False,
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
):
    """Add Dense and SPLADE embeddings to chunks.
    
    Args:
        chunks_file: Path to chunks.jsonl
        output_file: Path to save enhanced chunks.jsonl (default: overwrite input)
        dense_model: Dense model name
        splade_model: SPLADE model name
        batch_size: Batch size for encoding
        skip_splade: Skip SPLADE embedding (slower)
        device: "cpu" or "cuda"
    """
    
    if output_file is None:
        output_file = chunks_file
    
    # Load original chunks
    chunks = []
    with open(chunks_file, 'r', encoding='utf-8') as f:
        for line in f:
            chunks.append(json.loads(line))
    
    print(f"Loaded {len(chunks)} chunks")
    
    # Extract texts
    texts = [chunk['text'] for chunk in chunks]
    
    # Compute Dense embeddings
    print(f"\n[1/2] Computing Dense ({dense_model}) embeddings...")
    dense_model_obj = SentenceTransformer(dense_model, device=device)
    dense_embeddings = []
    
    for i in tqdm(range(0, len(texts), batch_size), desc="Dense"):
        batch_texts = texts[i:i+batch_size]
        batch_embeddings = dense_model_obj.encode(batch_texts, convert_to_numpy=True, normalize_embeddings=True)
        dense_embeddings.extend(batch_embeddings)
    
    # Compute SPLADE embeddings (optional, slower)
    splade_embeddings = None
    if not skip_splade:
        print(f"\n[2/2] Computing SPLADE ({splade_model}) embeddings...")
        splade_encoder = SPLADEEncoder(model_name=splade_model).to(device)
        splade_encoder.eval()
        splade_embeddings = []
        
        with torch.no_grad():
            for i in tqdm(range(0, len(texts), batch_size), desc="SPLADE"):
                batch_texts = [t[:512] for t in texts[i:i+batch_size]]
                batch_reps = splade_encoder.encode(batch_texts)
                # batch_reps is list of dicts; store as {"token_id": weight, ...}
                for rep in batch_reps:
                    sparse_dict = {str(tid): float(weight) for tid, weight in rep.items()}
                    splade_embeddings.append(sparse_dict)
    
    # Add embeddings to chunks
    print("\nAdding embeddings to chunks...")
    for i, chunk in enumerate(chunks):
        # Dense: store as list (numpy -> list for JSON)
        chunk['embedding_dense'] = dense_embeddings[i].tolist() if isinstance(dense_embeddings[i], np.ndarray) else dense_embeddings[i]
        
        # SPLADE: store sparse representation
        if splade_embeddings:
            chunk['embedding_splade'] = splade_embeddings[i]
    
    # Save enhanced chunks
    with open(output_file, 'w', encoding='utf-8') as f:
        for chunk in chunks:
            json.dump(chunk, f, ensure_ascii=False)
            f.write('\n')
    
    print(f"\nSaved {len(chunks)} chunks with embeddings to {output_file}")
    
    # Print sample to verify
    sample = chunks[0]
    print("\nSample chunk:")
    print(f"  doc_id: {sample['doc_id']}")
    print(f"  text_length: {len(sample['text'])} chars")
    print(f"  embedding_dense shape: {np.array(sample['embedding_dense']).shape}")
    if 'embedding_splade' in sample:
        print(f"  embedding_splade: {len(sample['embedding_splade'])} tokens")
    
    # Cleanup
    del dense_model_obj
    if not skip_splade:
        del splade_encoder
    torch.cuda.empty_cache()


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Add embeddings to chunks.jsonl')
    parser.add_argument('--chunks-file', default='outputs/rag/chunks.jsonl')
    parser.add_argument('--output-file', default=None)
    parser.add_argument('--dense-model', default='sentence-transformers/all-MiniLM-L6-v2')
    parser.add_argument('--splade-model', default='naver/splade-cocondenser-ensembledistil')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--skip-splade', action='store_true', help='Skip slower SPLADE encoding')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    
    args = parser.parse_args()
    
    add_embeddings_to_chunks(
        chunks_file=args.chunks_file,
        output_file=args.output_file,
        dense_model=args.dense_model,
        splade_model=args.splade_model,
        batch_size=args.batch_size,
        skip_splade=args.skip_splade,
        device=args.device
    )

