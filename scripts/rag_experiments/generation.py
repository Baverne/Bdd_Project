from typing import List

import torch


def build_prompt(question: str, contexts: List[str]) -> str:
    context_block = "\n\n".join(contexts)
    return (
        "You are a medical assistant. Use only the provided context. "
        "If context is insufficient, say so briefly.\n\n"
        f"Context:\n{context_block}\n\n"
        f"Question: {question}\n"
        "Answer:"
    )


def build_prompt_without_context(question: str) -> str:
    return (
        "You are a medical assistant. Answer briefly and safely. "
        "If uncertain, say so clearly.\n\n"
        f"Question: {question}\n"
        "Answer:"
    )


def generate_answer_from_prompt(
    generator_tokenizer,
    generator_model,
    prompt: str,
    device: str,
    max_new_tokens: int,
) -> str:
    messages = [{"role": "user", "content": prompt}]
    model_input = generator_tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = generator_tokenizer(model_input, return_tensors="pt").to(device)

    with torch.no_grad():
        out = generator_model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            pad_token_id=generator_tokenizer.eos_token_id,
        )

    text = generator_tokenizer.decode(out[0][inputs.input_ids.shape[1] :], skip_special_tokens=True)
    return text.strip()


def generate_answer(
    generator_tokenizer,
    generator_model,
    question: str,
    contexts: List[str],
    device: str,
    max_new_tokens: int,
) -> str:
    prompt = build_prompt(question, contexts)
    return generate_answer_from_prompt(
        generator_tokenizer,
        generator_model,
        prompt,
        device,
        max_new_tokens,
    )
