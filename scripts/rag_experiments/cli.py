"""
Simplified CLI for RAG experiments with new evaluation methodology.

Key changes from previous version:
1. No pseudo-reference selection (removed Dense bias)
2. Multi-reference ground truth support
3. LLM-as-Judge for answer quality
4. Simplified condition management
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from scripts.rag_experiments.io_utils import read_jsonl
from scripts.rag_experiments.retrievers import BM25Retriever, DenseRetriever, SpladeRetriever
from scripts.rag_experiments.runner import run_no_rag_baseline, run_single_condition
from scripts.rag_experiments.schema import Chunk


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run RAG experiments on medical data")
    parser.add_argument("--data-dir", type=Path, default=Path("outputs/rag"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/rag/experiments"))
    parser.add_argument("--dense-model", type=str, default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--splade-model", type=str, default="distilbert-base-uncased")
    parser.add_argument("--generator", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--llm-judge-model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct",
                       help="Model for LLM-as-Judge evaluation")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--max-new-tokens", type=int, default=120)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-test-samples", type=int, default=200)
    parser.add_argument("--max-chunks", type=int, default=None)
    parser.add_argument(
        "--conditions",
        type=str,
        default="bm25_raw,dense_raw,splade_raw",
        help="Comma-separated retriever conditions to evaluate"
    )
    parser.add_argument("--skip-generation", action="store_true",
                       help="Skip answer generation and LLM judging (only retrieval metrics)")
    parser.add_argument("--use-llm-judge", action="store_true",
                       help="Use LLM-as-Judge for answer quality scoring")
    parser.add_argument("--sample-output-size", type=int, default=5,
                       help="Number of per-condition qualitative samples to export")
    parser.add_argument("--doc-preview-chars", type=int, default=280,
                       help="Character budget for retrieved document previews")
    
    return parser


def build_relevance_lookup(qa_test: List[Dict]) -> Dict[str, List[str]]:
    """Build multi-reference ground truth from QA pairs.
    
    For now, we don't have explicit relevance labels in qa_test.
    This is a placeholder that returns empty lists.
    
    TODO: Update data prep to include `relevant_doc_ids` field in qa_test.jsonl
    """
    lookup = {}
    for i, row in enumerate(qa_test):
        # Placeholder: empty list means no explicit reference
        # When real refs available, use them for evaluation
        lookup[str(i)] = row.get("relevant_doc_ids", [])
    return lookup


def run_experiments(args) -> None:
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    chunk_rows = read_jsonl(args.data_dir / "chunks.jsonl")
    qa_test = read_jsonl(args.data_dir / "qa_test.jsonl")

    if args.max_chunks is not None:
        chunk_rows = chunk_rows[: max(1, args.max_chunks)]

    # Limit test set
    qa_test = qa_test[: min(args.max_test_samples, len(qa_test))]

    # Build chunks
    chunks = [Chunk(doc_id=r["doc_id"], text=r["text"]) for r in chunk_rows]
    print(f"Loaded {len(chunks)} chunks and {len(qa_test)} test samples")

    # Initialize retrievers (with optional cached embeddings)
    print("Loading retrievers...")
    chunks_file_path = str(args.data_dir / "chunks.jsonl")
    
    bm25 = BM25Retriever(chunks)
    dense = DenseRetriever(
        chunks,
        model_name=args.dense_model,
        device=args.device,
        chunks_file=chunks_file_path  # Will attempt to load cached embeddings
    )
    splade = SpladeRetriever(
        chunks,
        model_name=args.splade_model,
        device=args.device,
        chunks_file=chunks_file_path  # Will attempt to load cached embeddings
    )

    # Build relevance lookup
    print("Building ground truth references...")
    relevance_lookup = build_relevance_lookup(qa_test)

    # Load generator (if needed)
    g_tok = None
    g_model = None
    if not args.skip_generation:
        print("Loading generator...")
        g_tok = AutoTokenizer.from_pretrained(args.generator)
        g_model = AutoModelForCausalLM.from_pretrained(
            args.generator,
            torch_dtype=torch.float16 if args.device == "cuda" else torch.float32,
            low_cpu_mem_usage=True,
        ).to(args.device)
        g_model.eval()

    # Define retrieval conditions
    conditions = {
        "bm25_raw": lambda q, k: bm25.search(q, k),
        "dense_raw": lambda q, k: dense.search(q, k),
        "splade_raw": lambda q, k: splade.search(q, k),
    }

    # Parse requested conditions
    requested = [c.strip() for c in args.conditions.split(",") if c.strip()]
    unknown = [c for c in requested if c not in conditions]
    if unknown:
        raise ValueError(f"Unknown conditions: {unknown}. Available: {sorted(list(conditions.keys()))}")

    # Run experiments
    results = []
    sample_out_dir = args.out_dir / "samples"
    sample_out_dir.mkdir(parents=True, exist_ok=True)

    baseline_cache = None
    if not args.skip_generation:
        print("Computing no-RAG baseline once...")
        baseline_cache = run_no_rag_baseline(
            qa_test=qa_test,
            generator_tokenizer=g_tok,
            generator_model=g_model,
            device=args.device,
            max_new_tokens=args.max_new_tokens,
            use_llm_judge=args.use_llm_judge,
            llm_judge_model=args.llm_judge_model,
        )

    for condition_name in requested:
        retrieve_fn = conditions[condition_name]
        print(f"\nRunning condition: {condition_name}")
        
        result = run_single_condition(
            condition_name=condition_name,
            qa_test=qa_test,
            top_k=args.top_k,
            retrieve_fn=retrieve_fn,
            generator_tokenizer=g_tok,
            generator_model=g_model,
            device=args.device,
            max_new_tokens=args.max_new_tokens,
            relevance_lookup=relevance_lookup,
            skip_generation=args.skip_generation,
            sample_output_size=max(0, args.sample_output_size),
            doc_preview_chars=max(50, args.doc_preview_chars),
            sample_out_dir=sample_out_dir,
            use_llm_judge=args.use_llm_judge and not args.skip_generation,
            llm_judge_model=args.llm_judge_model,
            baseline_cache=baseline_cache,
        )
        results.append(result)
        print(f"  Retrieval MRR: {result['retrieval']['MRR']:.4f}")
        print(f"  Retrieval nDCG@k: {result['retrieval']['nDCG@k']:.4f}")
        if "qa_quality" in result and "LLM_Judge_Score" in result.get("qa_quality", {}):
            print(f"  LLM Judge Score: {result['qa_quality']['LLM_Judge_Score']:.2f}/5")
        if "baseline_no_rag_qa_quality" in result and "LLM_Judge_Score" in result.get("baseline_no_rag_qa_quality", {}):
            print(f"  Baseline no-RAG LLM Judge Score: {result['baseline_no_rag_qa_quality']['LLM_Judge_Score']:.2f}/5")

    # Save results
    results_path = args.out_dir / "results.json"
    results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n✓ Saved results to {results_path}")


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    run_experiments(args)


if __name__ == "__main__":
    main()
