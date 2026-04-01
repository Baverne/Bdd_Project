"""
LLM-as-Judge evaluation module.

Evaluates answer quality using:
1. LLM-based relevance scoring (1-5 scale)
2. ROUGE comparison (generated vs expected answer)
"""

from typing import Dict, List, Tuple
import json
import re

from rouge_score import rouge_scorer
from transformers import AutoModelForCausalLM, AutoTokenizer


class LLMJudge:
    """LLM-based judge for answer quality against explicit ground truth."""
    
    def __init__(self, model_name: str = "Qwen/Qwen2.5-0.5B-Instruct", device: str = "cpu"):
        """Initialize LLM judge with specified model.
        
        Args:
            model_name: HuggingFace model identifier
            device: "cpu" or "cuda"
        """
        self.model_name = model_name
        self.device = device
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype="auto",
            device_map="auto" if device == "cuda" else "cpu",
            trust_remote_code=True
        )
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        
    def score_relevance(
        self,
        question: str,
        generated_answer: str,
        ground_truth_answer: str,
        context: str = "",
    ) -> Tuple[int, str]:
        """Score generated answer quality on 1-5 scale.
        
        Args:
            question: Medical question
            generated_answer: Generated answer to evaluate
            ground_truth_answer: Reference/expected answer (explicit ground truth)
            context: Optional retrieved context
            
        Returns:
            (score: 1-5, reasoning: explanation)
        """
        # Truncate context if too long
        context = context[:1000] if context else ""
        
        prompt = f"""You are a strict medical QA evaluator.
    Rate the GENERATED_ANSWER against the GROUND_TRUTH_ANSWER for the QUESTION.

    Scoring rubric (1-5):
    - 1: Incorrect or irrelevant answer
    - 2: Partially correct but major medical gaps/errors
    - 3: Mostly correct but incomplete or imprecise
    - 4: Correct with minor omissions
    - 5: Fully correct, precise, and aligned with ground truth

    QUESTION:
    {question[:300]}

    GROUND_TRUTH_ANSWER:
    {ground_truth_answer[:300]}

    GENERATED_ANSWER:
    {generated_answer[:300]}

    RETRIEVED_CONTEXT (optional):
    {context[:300]}

    Return format:
    SCORE: <1-5>
    REASON: <short justification>
    """
        
        inputs = self.tokenizer.encode(prompt, return_tensors="pt").to(self.device)
        outputs = self.model.generate(
            inputs,
            max_new_tokens=50,
            temperature=0.7,
            top_p=0.9,
            do_sample=False,
            pad_token_id=self.tokenizer.eos_token_id
        )
        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extract score (look for first digit 1-5)
        for char in response:
            if char in '12345':
                score = int(char)
                # Extract reasoning if available (after first newline or period)
                reasoning_start = max(response.find('\n'), response.find('.'))
                if reasoning_start >= 0:
                    reasoning = response[reasoning_start + 1:].strip()[:100]
                else:
                    reasoning = "See score above"
                return score, reasoning
        
        # Default if parsing fails
        return 3, "Unable to parse response"
    
    def __del__(self):
        """Cleanup model on deletion."""
        if hasattr(self, 'model'):
            del self.model


class RougeEvaluator:
    """ROUGE-based answer quality evaluation."""
    
    def __init__(self, rouge_types: List[str] = ["rouge1", "rouge2", "rougeL"]):
        """Initialize ROUGE evaluator.
        
        Args:
            rouge_types: List of ROUGE metric types to compute
        """
        self.scorer = rouge_scorer.RougeScorer(rouge_types, use_stemmer=True)
        self.rouge_types = rouge_types
    
    def score(self, generated: str, reference: str) -> Dict[str, Dict[str, float]]:
        """Compute ROUGE scores.
        
        Args:
            generated: Generated answer text
            reference: Reference/expected answer text
            
        Returns:
            Dict mapping ROUGE type -> {"precision", "recall", "fmeasure"}
        """
        return self.scorer.score(reference, generated)


def format_rouge_scores(scores: Dict[str, 'Score']) -> Dict[str, float]:
    """Extract F-measure from ROUGE scores.
    
    Args:
        scores: Dict from RougeEvaluator.score()
        
    Returns:
        Dict mapping "rouge1_f", "rouge2_f", "rougeL_f" -> float
    """
    result = {}
    for rouge_type, score in scores.items():
        result[f"{rouge_type}_f"] = score.fmeasure
        result[f"{rouge_type}_p"] = score.precision
        result[f"{rouge_type}_r"] = score.recall
    return result


def evaluate_answer(
    question: str,
    generated_answer: str,
    reference_answer: str,
    context: str = "",
    use_llm_judge: bool = True,
    llm_judge: "LLMJudge" = None
) -> Dict[str, float]:
    """Comprehensive answer evaluation using ROUGE + optional LLM Judge.
    
    Args:
        question: Medical question
        generated_answer: Answer from RAG pipeline
        reference_answer: Expected/ground truth answer
        context: Retrieved context (for LLM judge)
        use_llm_judge: Whether to use LLM judge
        llm_judge: LLMJudge instance (created if None and use_llm_judge=True)
        
    Returns:
        Dict with keys:
        - "rouge1_f", "rouge1_p", "rouge1_r"
        - "rouge2_f", "rouge2_p", "rouge2_r"
        - "rougeL_f", "rougeL_p", "rougeL_r"
        - "llm_judge_score" (1-5), "llm_judge_reasoning" (if use_llm_judge)
    """
    result = {}
    
    # ROUGE scores
    evaluator = RougeEvaluator()
    rouge_scores = evaluator.score(generated_answer, reference_answer)
    result.update(format_rouge_scores(rouge_scores))
    
    # LLM Judge score
    if use_llm_judge:
        if llm_judge is None:
            llm_judge = LLMJudge()
        score, reasoning = llm_judge.score_relevance(
            question=question,
            generated_answer=generated_answer,
            ground_truth_answer=reference_answer,
            context=context,
        )
        result["llm_judge_score"] = float(score)
        result["llm_judge_reasoning"] = reasoning
    
    return result
