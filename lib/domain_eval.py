"""Custom MMLU evaluation — no lm-eval dependency needed.

Evaluates by comparing log-probs of answer tokens (A/B/C/D) at the
last position of the formatted prompt.
"""

import torch
from datasets import load_dataset


def load_mmlu_domain(domain_subsets):
    """Load and merge MMLU subsets for a domain.

    Args:
        domain_subsets: list of MMLU subset names, e.g. ["high_school_physics", "college_physics"]

    Returns:
        list of {"question": str, "choices": list[str], "answer": int}
    """
    all_questions = []
    for subset in domain_subsets:
        try:
            ds = load_dataset("cais/mmlu", subset, split="test")
        except Exception:
            try:
                ds = load_dataset("cais/mmlu", subset, split="validation")
            except Exception:
                print(f"  WARNING: Could not load MMLU subset {subset}")
                continue

        for row in ds:
            all_questions.append({
                "question": row["question"],
                "choices": row["choices"],
                "answer": row["answer"],
                "subset": subset,
            })
    return all_questions


def format_mmlu_prompt(question, choices, tokenizer, model_key):
    """Format MMLU question with chat template.

    Uses simple Q&A format inside chat template:
      Q: {question}
      A. {choice_0}
      B. {choice_1}
      C. {choice_2}
      D. {choice_3}
      Answer:
    """
    letters = ["A", "B", "C", "D"]
    choice_text = "\n".join(f"{letters[i]}. {c}" for i, c in enumerate(choices))
    content = f"Q: {question}\n{choice_text}\nAnswer:"

    try:
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
        )
    except Exception:
        prompt = f"User: {content}\nAssistant:"

    # Handle BOS stripping per model config
    from lib.domain_config import MODEL_CONFIGS
    cfg = MODEL_CONFIGS.get(model_key, {})
    bos = getattr(tokenizer, "bos_token", None)
    if cfg.get("strip_bos", True) and bos and prompt.startswith(bos):
        prompt = prompt[len(bos):]

    return prompt


def evaluate_mmlu(model, tokenizer, domain_subsets, model_key):
    """Evaluate model accuracy on MMLU domain subsets.

    Method: forward pass, compare logits at A/B/C/D tokens.

    Returns:
        dict with accuracy, n_correct, n_total, per_subset breakdown
    """
    questions = load_mmlu_domain(domain_subsets)

    # Get token IDs for A, B, C, D
    answer_tokens = {}
    for letter in ["A", "B", "C", "D"]:
        # Try different tokenizations
        for variant in [letter, f" {letter}", f"\n{letter}"]:
            ids = tokenizer.encode(variant, add_special_tokens=False)
            if ids:
                answer_tokens[letter] = ids[-1]  # Take last token (the letter itself)
                break

    n_correct = 0
    n_total = 0
    per_subset = {}

    for q in questions:
        prompt = format_mmlu_prompt(q["question"], q["choices"], tokenizer, model_key)
        tokens = tokenizer.encode(prompt, return_tensors="pt").to(model.cfg.device)

        with torch.no_grad():
            logits = model(tokens)

        # Get logits at the last position
        last_logits = logits[0, -1, :].float()

        # Compare answer token logits
        answer_logits = {}
        for letter, tok_id in answer_tokens.items():
            answer_logits[letter] = last_logits[tok_id].item()

        predicted = max(answer_logits, key=answer_logits.get)
        correct_letter = ["A", "B", "C", "D"][q["answer"]]
        is_correct = predicted == correct_letter

        n_correct += int(is_correct)
        n_total += 1

        subset = q["subset"]
        if subset not in per_subset:
            per_subset[subset] = {"correct": 0, "total": 0}
        per_subset[subset]["correct"] += int(is_correct)
        per_subset[subset]["total"] += 1

    for subset in per_subset:
        s = per_subset[subset]
        s["accuracy"] = round(s["correct"] / max(s["total"], 1), 4)

    return {
        "accuracy": round(n_correct / max(n_total, 1), 4),
        "n_correct": n_correct,
        "n_total": n_total,
        "per_subset": per_subset,
    }
