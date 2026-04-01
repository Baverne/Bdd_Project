import statistics
from pathlib import Path
from typing import Dict, List, Optional

from scripts.rag_experiments.generation import (
    build_prompt,
    build_prompt_without_context,
    generate_answer,
    generate_answer_from_prompt,
)
from scripts.rag_experiments.io_utils import write_jsonl
from scripts.rag_experiments.metrics import retrieval_metrics
from scripts.rag_experiments.llm_judge import evaluate_answer


def run_no_rag_baseline(
    qa_test: List[Dict],
    generator_tokenizer,
    generator_model,
    device: str,
    max_new_tokens: int,
    use_llm_judge: bool = False,
    llm_judge_model: str = "Qwen/Qwen2.5-0.5B-Instruct",
) -> Dict:
    """Compute no-RAG baseline once for all samples and return reusable outputs."""

    qa_quality_rows = []
    generation_rows = []
    answers = []

    llm_judge = None
    if use_llm_judge:
        from scripts.rag_experiments.llm_judge import LLMJudge
        llm_judge = LLMJudge(model_name=llm_judge_model, device=device)

    for row in qa_test:
        question = row["question"]
        gold_answer = row["answer"]

        baseline_prompt = build_prompt_without_context(question)
        baseline_answer = generate_answer_from_prompt(
            generator_tokenizer,
            generator_model,
            baseline_prompt,
            device,
            max_new_tokens,
        )

        baseline_eval = evaluate_answer(
            question=question,
            generated_answer=baseline_answer,
            reference_answer=gold_answer,
            context="",
            use_llm_judge=use_llm_judge,
            llm_judge=llm_judge,
        )

        answers.append(baseline_answer)
        qa_quality_rows.append(baseline_eval)
        generation_rows.append({
            "rouge1": baseline_eval.get("rouge1_f", 0.0),
            "rouge2": baseline_eval.get("rouge2_f", 0.0),
            "rougeL": baseline_eval.get("rougeL_f", 0.0),
        })

    if llm_judge:
        del llm_judge

    return {
        "answers": answers,
        "qa_quality_rows": qa_quality_rows,
        "generation_rows": generation_rows,
    }


def run_single_condition(
    condition_name: str,
    qa_test: List[Dict],
    top_k: int,
    retrieve_fn,
    generator_tokenizer,
    generator_model,
    device: str,
    max_new_tokens: int,
    relevance_lookup: Dict[str, List[str]],  # Now: doc_id -> [list of relevant doc_ids]
    skip_generation: bool,
    sample_output_size: int,
    doc_preview_chars: int,
    sample_out_dir: Path,
    use_llm_judge: bool = False,
    llm_judge_model: str = "Qwen/Qwen2.5-0.5B-Instruct",
    baseline_cache: Optional[Dict] = None,
) -> Dict:
    """Run evaluation for a single retrieval condition.
    
    Args:
        condition_name: Name of retrieval condition (e.g., "dense_raw")
        qa_test: List of QA test samples
        top_k: Number of docs to retrieve
        retrieve_fn: Retrieval function(question, top_k) -> [(doc_id, score, text), ...]
        generator_tokenizer, generator_model: Generation model
        device: "cpu" or "cuda"
        max_new_tokens: Max generation length
        relevance_lookup: Dict mapping qa_index -> [list of relevant doc_ids]
        skip_generation: If True, skip answer generation and ROUGE
        sample_output_size: Number of samples to export
        doc_preview_chars: Preview character limit
        sample_out_dir: Output directory for samples
        use_llm_judge: Whether to use LLM-as-Judge for answer quality
        llm_judge_model: LLM model for judge
    """

    retrieval_rows = []
    generation_rows = []  # ROUGE scores
    qa_quality_rows = []  # LLM Judge + ROUGE for query-answer pairs
    baseline_generation_rows = (baseline_cache or {}).get("generation_rows", [])
    baseline_qa_quality_rows = (baseline_cache or {}).get("qa_quality_rows", [])
    baseline_answers = (baseline_cache or {}).get("answers", [])
    samples: List[Dict] = []
    
    # Initialize LLM judge if needed
    llm_judge = None
    if use_llm_judge and not skip_generation:
        from scripts.rag_experiments.llm_judge import LLMJudge
        llm_judge = LLMJudge(model_name=llm_judge_model, device=device)

    for i, row in enumerate(qa_test):
        question = row["question"]
        gold_answer = row["answer"]

        retrieved = retrieve_fn(question, top_k)
        pred_ids = [x[0] for x in retrieved]
        contexts = [x[2] for x in retrieved]
        context_str = "\n---\n".join(contexts)

        # Retrieval metrics: use multi-reference ground truth
        relevant_doc_ids = relevance_lookup.get(str(i), [])
        metrics = retrieval_metrics(pred_ids, relevant_doc_ids)
        retrieval_rows.append(metrics)

        if not skip_generation:
            # Generate answer with RAG
            rag_prompt = build_prompt(question, contexts)
            pred_answer = generate_answer(
                generator_tokenizer,
                generator_model,
                question,
                contexts,
                device,
                max_new_tokens,
            )
            
            # Evaluate answer quality (ROUGE + optional LLM Judge)
            qa_eval = evaluate_answer(
                question=question,
                generated_answer=pred_answer,
                reference_answer=gold_answer,
                context=context_str,
                use_llm_judge=use_llm_judge,
                llm_judge=llm_judge
            )
            qa_quality_rows.append(qa_eval)
            
            # Extract ROUGE for backward compatibility
            generation_rows.append({
                "rouge1": qa_eval.get("rouge1_f", 0.0),
                "rouge2": qa_eval.get("rouge2_f", 0.0),
                "rougeL": qa_eval.get("rougeL_f", 0.0),
            })
            baseline_prompt = build_prompt_without_context(question)
            baseline_answer = baseline_answers[i] if i < len(baseline_answers) else None
        else:
            rag_prompt = None
            pred_answer = None
            baseline_prompt = build_prompt_without_context(question)
            baseline_answer = None

        if len(samples) < sample_output_size:
            sample_dict = {
                "sample_index": i,
                "condition": condition_name,
                "query": question,
                "gold_answer": gold_answer,
                "retrieved_docs": [
                    {
                        "rank": rank,
                        "doc_id": doc_id,
                        "score": float(score),
                        "text_preview": text[:doc_preview_chars],
                    }
                    for rank, (doc_id, score, text) in enumerate(retrieved, start=1)
                ],
                "prompt_with_rag": rag_prompt,
                "prompt_without_rag": baseline_prompt,
                "answer_with_rag": pred_answer,
                "answer_without_rag": baseline_answer,
            }
            
            # Add QA quality eval if computed
            if not skip_generation and qa_quality_rows and len(qa_quality_rows) > len(samples):
                sample_dict["qa_eval"] = qa_quality_rows[-1]
            if not skip_generation and i < len(baseline_qa_quality_rows):
                sample_dict["qa_eval_without_rag"] = baseline_qa_quality_rows[i]
            
            samples.append(sample_dict)

    sample_path = sample_out_dir / f"samples_{condition_name}.jsonl"
    write_jsonl(sample_path, samples)

    # Aggregate metrics
    result = {
        "condition": condition_name,
        "retrieval": {
            "MRR": statistics.mean([x["mrr"] for x in retrieval_rows]) if retrieval_rows else 0.0,
            "nDCG@k": statistics.mean([x["ndcg"] for x in retrieval_rows]) if retrieval_rows else 0.0,
        },
    }
    
    if not skip_generation:
        # ROUGE metrics
        result["generation_rouge"] = {
            "ROUGE-1": statistics.mean([x["rouge1"] for x in generation_rows]) if generation_rows else 0.0,
            "ROUGE-2": statistics.mean([x["rouge2"] for x in generation_rows]) if generation_rows else 0.0,
            "ROUGE-L": statistics.mean([x["rougeL"] for x in generation_rows]) if generation_rows else 0.0,
        }
        result["baseline_no_rag_generation_rouge"] = {
            "ROUGE-1": statistics.mean([x["rouge1"] for x in baseline_generation_rows]) if baseline_generation_rows else 0.0,
            "ROUGE-2": statistics.mean([x["rouge2"] for x in baseline_generation_rows]) if baseline_generation_rows else 0.0,
            "ROUGE-L": statistics.mean([x["rougeL"] for x in baseline_generation_rows]) if baseline_generation_rows else 0.0,
        }
        
        # QA quality metrics (ROUGE + LLM Judge)
        if use_llm_judge and qa_quality_rows:
            result["qa_quality"] = {
                "ROUGE-1_f": statistics.mean([x["rouge1_f"] for x in qa_quality_rows]),
                "ROUGE-2_f": statistics.mean([x["rouge2_f"] for x in qa_quality_rows]),
                "ROUGE-L_f": statistics.mean([x["rougeL_f"] for x in qa_quality_rows]),
                "LLM_Judge_Score": statistics.mean([x["llm_judge_score"] for x in qa_quality_rows]),
            }
            result["baseline_no_rag_qa_quality"] = {
                "ROUGE-1_f": statistics.mean([x["rouge1_f"] for x in baseline_qa_quality_rows]) if baseline_qa_quality_rows else 0.0,
                "ROUGE-2_f": statistics.mean([x["rouge2_f"] for x in baseline_qa_quality_rows]) if baseline_qa_quality_rows else 0.0,
                "ROUGE-L_f": statistics.mean([x["rougeL_f"] for x in baseline_qa_quality_rows]) if baseline_qa_quality_rows else 0.0,
                "LLM_Judge_Score": statistics.mean([x["llm_judge_score"] for x in baseline_qa_quality_rows]) if baseline_qa_quality_rows else 0.0,
            }
        else:
            result["qa_quality"] = {"skipped": True}
            result["baseline_no_rag_qa_quality"] = {"skipped": True}
    else:
        result["generation_rouge"] = {"skipped": True}
        result["baseline_no_rag_generation_rouge"] = {"skipped": True}
        result["qa_quality"] = {"skipped": True}
        result["baseline_no_rag_qa_quality"] = {"skipped": True}

    result["samples_path"] = str(sample_path)
    
    # Cleanup LLM judge if we created it
    if llm_judge:
        del llm_judge
    
    return result

