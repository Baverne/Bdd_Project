"""
Generate relevant_doc_ids for QA test data using Dense embeddings.

For each QA pair, finds the most relevant chunks based on embedding similarity.
Stores result back into qa_test.jsonl with new 'relevant_doc_ids' field.
"""

import json
import sys
from pathlib import Path
from typing import List
import numpy as np
from tqdm import tqdm
from sentence_transformers import SentenceTransformer


def generate_relevance_labels(
    qa_test_file: str,
    chunks_file: str,
    output_file: str = None,
    dense_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    top_k: int = 5,
    device: str = "cpu"
):
    """Generate relevant_doc_ids for QA test data.
    
    Args:
        qa_test_file: Path to qa_test.jsonl
        chunks_file: Path to chunks.jsonl with embedding_dense
        output_file: Where to save qa_test with relevant_doc_ids (default: overwrite)
        dense_model: Model for encoding
        top_k: Number of top relevant docs to keep
        device: "cpu" or "cuda"
    """
    
    if output_file is None:
        output_file = qa_test_file
    
    # Load chunks with embeddings
    print(f"Loading chunks from {chunks_file}...")
    chunks = []
    chunk_embeddings = []
    
    with open(chunks_file, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            chunk = json.loads(line)
            chunks.append(chunk)
            
            # Get cached embedding or compute
            if 'embedding_dense' in chunk:
                chunk_embeddings.append(np.array(chunk['embedding_dense'], dtype=np.float32))
            else:
                # If embedding not cached, we'll compute below
                chunk_embeddings.append(None)
    
    print(f"Loaded {len(chunks)} chunks")
    
    # If any embeddings missing, compute them
    missing_count = sum(1 for e in chunk_embeddings if e is None)
    if missing_count > 0:
        print(f"Computing {missing_count} missing embeddings...")
        model = SentenceTransformer(dense_model, device=device)
        missing_texts = [chunks[i]['text'] for i, e in enumerate(chunk_embeddings) if e is None]
        missing_embeddings = model.encode(missing_texts, normalize_embeddings=True, convert_to_numpy=True)
        
        j = 0
        for i in range(len(chunk_embeddings)):
            if chunk_embeddings[i] is None:
                chunk_embeddings[i] = missing_embeddings[j]
                j += 1
    
    # Stack all embeddings
    chunk_embeddings_array = np.array(chunk_embeddings, dtype=np.float32)
    print(f"Embeddings shape: {chunk_embeddings_array.shape}")
    
    # Load QA test data
    print(f"\nLoading QA test data from {qa_test_file}...")
    qa_data = []
    with open(qa_test_file, 'r', encoding='utf-8') as f:
        for line in f:
            qa_data.append(json.loads(line))
    
    print(f"Loaded {len(qa_data)} QA pairs")
    
    # Encode Q+A for each test sample
    print(f"\nMatching QA pairs to chunks...")
    model = SentenceTransformer(dense_model, device=device)
    
    for i, qa in enumerate(tqdm(qa_data)):
        question = qa['question']
        answer = qa['answer']
        
        # Combine Q+A for better matching
        combined = f"{question} {answer}"
        combined_emb = model.encode([combined], normalize_embeddings=True, convert_to_numpy=True)[0]
        
        # Find top-k most similar chunks
        similarities = np.dot(chunk_embeddings_array, combined_emb)
        top_indices = np.argsort(similarities)[-top_k:][::-1]  # Sort descending
        
        # Store doc_ids
        relevant_doc_ids = [chunks[idx]['doc_id'] for idx in top_indices]
        qa['relevant_doc_ids'] = relevant_doc_ids
        
        # Optional: store similarity scores too
        qa['relevant_similarities'] = [float(similarities[idx]) for idx in top_indices]
    
    # Save updated QA data
    print(f"\nSaving to {output_file}...")
    with open(output_file, 'w', encoding='utf-8') as f:
        for qa in qa_data:
            json.dump(qa, f, ensure_ascii=False)
            f.write('\n')
    
    print(f"✓ Saved {len(qa_data)} QA pairs with relevant_doc_ids")
    
    # Show sample
    sample = qa_data[0]
    print(f"\nSample QA pair:")
    print(f"  Q: {sample['question'][:60]}...")
    print(f"  A: {sample['answer'][:60]}...")
    print(f"  Relevant docs: {sample['relevant_doc_ids']}")
    print(f"  Similarities: {[f'{s:.3f}' for s in sample['relevant_similarities']]}")


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Generate relevant_doc_ids for QA test data')
    parser.add_argument('--qa-file', default='outputs/rag/qa_test.jsonl')
    parser.add_argument('--chunks-file', default='outputs/rag/chunks.jsonl')
    parser.add_argument('--output-file', default=None)
    parser.add_argument('--dense-model', default='sentence-transformers/all-MiniLM-L6-v2')
    parser.add_argument('--top-k', type=int, default=5, help='Keep top-k relevant docs per QA pair')
    parser.add_argument('--device', default='cpu')
    
    args = parser.parse_args()
    
    generate_relevance_labels(
        qa_test_file=args.qa_file,
        chunks_file=args.chunks_file,
        output_file=args.output_file,
        dense_model=args.dense_model,
        top_k=args.top_k,
        device=args.device
    )
