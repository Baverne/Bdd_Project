"""
Generate synthetic training triplets (query, positive_doc, negative_doc) 
using few-shot learning with a language model.
"""

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def read_jsonl(path: Path) -> List[Dict]:
    """Read JSONL file."""
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: List[Dict]) -> None:
    """Write JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_prompt(
    few_shot_examples: List[Tuple[str, str]],
    target_document: str,
    max_tokens: int = 100,
) -> str:
    """
    Build a few-shot prompt for question generation.
    
    Args:
        few_shot_examples: List of (question, answer) pairs for context
        target_document: The document to generate questions for
        max_tokens: Max tokens per generated question
    
    Returns:
        Formatted prompt string
    """
    prompt = (
        "You are an expert at generating concise, specific questions about medical documents.\n"
        "Generate questions that can be directly answered by the provided document.\n"
        "Each question should be clear, focused, and answerable from the text.\n"
        "Limit each question to maximum 100 tokens.\n\n"
    )
    
    # Add few-shot examples
    prompt += "EXAMPLES:\n"
    prompt += "=" * 60 + "\n"
    for i, (question, answer) in enumerate(few_shot_examples, 1):
        prompt += f"Example {i}:\n"
        prompt += f"Q: {question}\n"
        prompt += f"A: {answer}\n"
        prompt += "-" * 60 + "\n"
    
    # Add target document
    prompt += "\nNow generate 3 questions that the following document can answer:\n"
    prompt += "=" * 60 + "\n"
    prompt += f"DOCUMENT:\n{target_document}\n"
    prompt += "=" * 60 + "\n"
    prompt += (
        "Generate exactly 3 questions. Format them as:\n"
        "Q1: [question]\n"
        "Q2: [question]\n"
        "Q3: [question]\n"
    )
    
    return prompt


def parse_generated_questions(text: str) -> List[str]:
    """
    Parse generated questions from model output.
    
    Expects format like:
    Q1: question text
    Q2: question text
    Q3: question text
    """
    questions = []
    lines = text.strip().split("\n")
    
    for line in lines:
        line = line.strip()
        # Match Q1:, Q2:, Q3: patterns
        if line.startswith("Q") and ":" in line:
            # Extract text after "Q#:"
            question = line.split(":", 1)[1].strip()
            if question:
                questions.append(question)
    
    return questions


def generate_questions(
    model,
    tokenizer,
    prompt: str,
    device: str,
    max_new_tokens: int = 150,
) -> List[str]:
    """
    Generate questions using the language model.
    
    Args:
        model: Language model
        tokenizer: Tokenizer
        prompt: Generation prompt
        device: Device to run on (cuda/cpu)
        max_new_tokens: Maximum new tokens to generate
    
    Returns:
        List of generated questions
    """
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            num_beams=1,
            temperature=0.7,
            top_p=0.9,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )
    
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    # Extract only the generated part (after the prompt)
    if len(outputs[0]) > len(inputs["input_ids"][0]):
        generated_part = tokenizer.decode(outputs[0][len(inputs["input_ids"][0]):], skip_special_tokens=True)
    else:
        generated_part = generated_text
    
    questions = parse_generated_questions(generated_part)
    return questions


def main():
    parser = argparse.ArgumentParser(
        description="Generate synthetic training triplets using few-shot learning"
    )
    parser.add_argument(
        "--chunks-path",
        type=Path,
        default=Path("outputs/rag/chunks.jsonl"),
        help="Path to chunks JSONL file",
    )
    parser.add_argument(
        "--qa-test-path",
        type=Path,
        default=Path("outputs/rag/qa_test.jsonl"),
        help="Path to QA test JSONL file",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=Path("outputs/rag/training_triplets.jsonl"),
        help="Output path for generated triplets",
    )
    parser.add_argument(
        "--generator",
        type=str,
        default="gpt2",
        help="Hugging Face model for generation",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device (cuda/cpu)",
    )
    parser.add_argument(
        "--n-iterations",
        type=int,
        default=5,
        help="Number of iterations (debug mode)",
    )
    parser.add_argument(
        "--questions-per-doc",
        type=int,
        default=3,
        help="Number of questions to generate per document",
    )
    parser.add_argument(
        "--include-text",
        action="store_true",
        help="Include document text in output for debugging",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=42,
        help="Random seed for reproducibility",
    )
    
    args = parser.parse_args()
    
    # Set seed
    random.seed(args.random_seed)
    torch.manual_seed(args.random_seed)
    
    # Load data
    print("Loading data...")
    chunks = read_jsonl(args.chunks_path)
    qa_test = read_jsonl(args.qa_test_path)
    
    print(f"Loaded {len(chunks)} chunks")
    print(f"Loaded {len(qa_test)} QA pairs")
    
    if len(chunks) < 2:
        raise ValueError("Need at least 2 chunks")
    if len(qa_test) < 3:
        raise ValueError("Need at least 3 QA pairs for few-shot examples")
    
    # Load model
    print(f"Loading model: {args.generator}")
    tokenizer = AutoTokenizer.from_pretrained(args.generator)
    model = AutoModelForCausalLM.from_pretrained(args.generator, torch_dtype=torch.float16, device_map=args.device)
    model.eval()
    
    # Set pad token if not set
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    triplets = []
    
    print(f"\nGenerating {args.n_iterations} iterations × {args.questions_per_doc} questions...")
    print("=" * 60)
    
    for iteration in range(args.n_iterations):
        print(f"\n[Iteration {iteration + 1}/{args.n_iterations}]")
        
        # Sample 2 random chunks
        pos_idx, neg_idx = random.sample(range(len(chunks)), 2)
        positive_chunk = chunks[pos_idx]
        negative_chunk = chunks[neg_idx]
        
        # Sample 3 QA pairs for few-shot examples
        few_shot_qa = random.sample(qa_test, min(3, len(qa_test)))
        few_shot_examples = [(row["question"], row["answer"]) for row in few_shot_qa]
        
        # Build prompt
        prompt = build_prompt(few_shot_examples, positive_chunk["text"], max_tokens=100)
        
        print(f"  Positive doc idx: {pos_idx} (chunk_id: {positive_chunk.get('doc_id', 'N/A')})")
        print(f"  Negative doc idx: {neg_idx} (chunk_id: {negative_chunk.get('doc_id', 'N/A')})")
        print(f"  Generating {args.questions_per_doc} questions...")
        
        # Generate questions
        try:
            generated_questions = generate_questions(
                model,
                tokenizer,
                prompt,
                args.device,
                max_new_tokens=150,
            )
        except Exception as e:
            print(f"  ⚠️  Generation failed: {e}")
            continue
        
        # Take up to p questions
        generated_questions = generated_questions[:args.questions_per_doc]
        
        print(f"  ✓ Generated {len(generated_questions)} question(s)")
        
        # Create triplets
        for q_idx, question in enumerate(generated_questions):
            if not question.strip():
                continue
            
            triplet = {
                "query": question,
                "positive_doc_idx": pos_idx,
                "negative_doc_idx": neg_idx,
                "iteration": iteration,
            }
            
            if args.include_text:
                triplet["positive_doc_text"] = positive_chunk["text"]
                triplet["negative_doc_text"] = negative_chunk["text"]
            
            triplets.append(triplet)
            print(f"    Q{q_idx + 1}: {question[:80]}...")
    
    # Save triplets
    print(f"\n{'=' * 60}")
    print(f"Saving {len(triplets)} triplets to {args.output_path}")
    write_jsonl(args.output_path, triplets)
    print("✓ Done!")


if __name__ == "__main__":
    main()
