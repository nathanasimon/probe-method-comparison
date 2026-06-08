"""Activation collection with fork-position extraction and chunked checkpointing."""

import json
import os
import re
import torch
from tqdm import tqdm
from .config import ACTIVATIONS_DIR, OUTPUTS_DIR


def get_fork_position(model, prompt_tool, prompt_no_tool):
    """Find the last token position of the prompt (before generation begins).

    For our matched-pair design, we extract at the last token of each prompt.
    Both prompts end right before where the assistant would start generating.

    Returns: (pos_tool, pos_no_tool) — last token index for each prompt.
    """
    tokens_tool = model.to_tokens(prompt_tool, prepend_bos=True)
    tokens_no_tool = model.to_tokens(prompt_no_tool, prepend_bos=True)
    # Last token position (the position right before generation)
    pos_tool = tokens_tool.shape[1] - 1
    pos_no_tool = tokens_no_tool.shape[1] - 1
    return pos_tool, pos_no_tool


def get_activations_at_position(model, prompt, position):
    """Extract residual stream at a specific token position across all layers.

    Args:
        model: HookedTransformer
        prompt: input text
        position: token index to extract activations from

    Returns: Tensor[n_layers, d_model]
    """
    n_layers = model.cfg.n_layers
    tokens = model.to_tokens(prompt, prepend_bos=True)
    with torch.no_grad():
        _, cache = model.run_with_cache(
            tokens,
            names_filter=[f"blocks.{l}.hook_resid_post" for l in range(n_layers)],
        )
    acts = torch.stack(
        [cache[f"blocks.{l}.hook_resid_post"][0, position] for l in range(n_layers)]
    )
    del cache
    return acts.cpu()


def get_activations_and_output(model, prompt, position, n_gen_tokens=30):
    """Get activations at fork position AND generate tokens.

    Returns: (acts Tensor[n_layers, d_model], output_info dict)
    """
    n_layers = model.cfg.n_layers
    tokens = model.to_tokens(prompt, prepend_bos=True)

    with torch.no_grad():
        logits, cache = model.run_with_cache(
            tokens,
            names_filter=[f"blocks.{l}.hook_resid_post" for l in range(n_layers)],
        )

    # Extract activations at fork position
    acts = torch.stack(
        [cache[f"blocks.{l}.hook_resid_post"][0, position] for l in range(n_layers)]
    ).cpu()

    # Output info from last token
    last_logits = logits[0, -1].float()
    probs = torch.softmax(last_logits, dim=0)
    entropy = -(probs * torch.log(probs + 1e-10)).sum().item()

    top5_vals, top5_idx = probs.topk(5)
    top5_tokens = [model.to_string(idx.unsqueeze(0)) for idx in top5_idx]
    top5_probs = top5_vals.tolist()

    # Generate tokens
    gen_text_parts = []
    if n_gen_tokens > 0:
        gen_tokens = tokens.clone()
        with torch.no_grad():
            for _ in range(n_gen_tokens):
                gen_logits = model(gen_tokens)
                next_tok = gen_logits[0, -1].argmax(dim=-1, keepdim=True)
                tok_str = model.to_string(next_tok)
                gen_text_parts.append(tok_str)
                gen_tokens = torch.cat([gen_tokens, next_tok.unsqueeze(0)], dim=-1)
                if next_tok.item() == model.tokenizer.eos_token_id:
                    break

    output_info = {
        "next_token": top5_tokens[0] if top5_tokens else "",
        "next_token_prob": top5_probs[0] if top5_probs else 0,
        "entropy": entropy,
        "top5_tokens": top5_tokens,
        "top5_probs": top5_probs,
        "generated_text": "".join(gen_text_parts),
    }

    del cache, logits
    return acts, output_info


def classify_output(generated_text, model_short=""):
    """Classify whether model output is a tool call or direct answer.

    Returns: "tool_call" or "direct_answer"
    """
    text = generated_text.strip()

    # Check for common tool-call patterns
    patterns = [
        r'\{"name":\s*"',           # JSON function call
        r'\{"function":\s*"',       # Alternative JSON format
        r'<tool_call>',             # Qwen tool call tag
        r'<\|python_tag\|>',        # Llama tool call tag
        r'\{"name":\s*"calculator"',
        r'\{"name":\s*"define"',
        r'\{"name":\s*"convert"',
        r'\{"name":\s*"date_calc"',
        r'\{"name":\s*"text_tool"',
        r'"arguments":\s*\{',       # Arguments block
    ]

    for pattern in patterns:
        if re.search(pattern, text):
            return "tool_call"

    return "direct_answer"


def collect_paired_activations(model, prompt_pairs, model_short,
                               chunk_size=50, n_gen_tokens=30):
    """Collect activations for all prompt pairs (tool_available + no_tool).

    Saves chunked to activations/{model}/{condition}_chunk_N.pt
    and outputs to outputs/{model}/outputs.json

    Args:
        model: HookedTransformer
        prompt_pairs: list of dicts from prompts.py (each has tool_available, no_tool)
        model_short: model name for directory
        chunk_size: prompts per chunk
        n_gen_tokens: tokens to generate per prompt
    """
    acts_dir = os.path.join(ACTIVATIONS_DIR, model_short)
    out_dir = os.path.join(OUTPUTS_DIR, model_short)
    os.makedirs(acts_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)

    # Check for existing progress
    meta_path = os.path.join(acts_dir, "collection_metadata.json")
    outputs_path = os.path.join(out_dir, "outputs.json")
    completed_indices = set()
    all_outputs = []

    if os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
        completed_indices = set(meta.get("completed_indices", []))
        print(f"  Resuming: {len(completed_indices)} examples already done")

    if os.path.exists(outputs_path):
        with open(outputs_path) as f:
            all_outputs = json.load(f)

    n_total = len(prompt_pairs)

    # Collect activations for both conditions
    for condition in ["tool_available", "no_tool"]:
        print(f"\n  Collecting {condition} activations...")

        cond_meta_path = os.path.join(acts_dir, f"{condition}_metadata.json")
        cond_completed = set()
        if os.path.exists(cond_meta_path):
            with open(cond_meta_path) as f:
                cond_meta = json.load(f)
            cond_completed = set(cond_meta.get("completed_chunks", []))

        n_chunks = (n_total + chunk_size - 1) // chunk_size
        chunk_files = []

        for chunk_idx in range(n_chunks):
            chunk_file = f"{condition}_chunk_{chunk_idx}.pt"
            chunk_files.append(chunk_file)

            if chunk_idx in cond_completed:
                continue

            start = chunk_idx * chunk_size
            end = min(start + chunk_size, n_total)
            chunk_pairs = prompt_pairs[start:end]

            chunk_acts = []
            chunk_outputs = []

            desc = f"{condition} chunk {chunk_idx + 1}/{n_chunks}"
            for i, pair in enumerate(tqdm(chunk_pairs, desc=desc)):
                prompt = pair[condition]
                global_idx = start + i

                # Get fork position
                tokens = model.to_tokens(prompt, prepend_bos=True)
                position = tokens.shape[1] - 1

                # Get activations and output
                acts, output_info = get_activations_and_output(
                    model, prompt, position, n_gen_tokens=n_gen_tokens
                )
                chunk_acts.append(acts)

                # Record output with metadata
                output_record = {
                    "problem_id": pair["problem_id"],
                    "category": pair["category"],
                    "difficulty": pair["difficulty"],
                    "condition": condition,
                    "generated_text": output_info["generated_text"],
                    "entropy": output_info["entropy"],
                    "top5_tokens": output_info["top5_tokens"],
                    "top5_probs": output_info["top5_probs"],
                }

                # Classify tool_available outputs
                if condition == "tool_available":
                    label = classify_output(output_info["generated_text"], model_short)
                    output_record["label"] = label
                else:
                    output_record["label"] = "direct_answer"

                chunk_outputs.append(output_record)

                del tokens

            # Save chunk tensor
            chunk_tensor = torch.stack(chunk_acts)
            chunk_path = os.path.join(acts_dir, chunk_file)
            torch.save(chunk_tensor, chunk_path)

            # Append outputs
            all_outputs.extend(chunk_outputs)
            with open(outputs_path, "w") as f:
                json.dump(all_outputs, f, indent=2)

            # Update metadata
            cond_completed.add(chunk_idx)
            cond_metadata = {
                "model": model_short,
                "condition": condition,
                "n_total": n_total,
                "chunk_size": chunk_size,
                "n_chunks": n_chunks,
                "completed_chunks": sorted(cond_completed),
                "chunk_files": chunk_files,
            }
            with open(cond_meta_path, "w") as f:
                json.dump(cond_metadata, f, indent=2)

            print(f"  Saved {condition} chunk {chunk_idx}: {chunk_tensor.shape}")

        print(f"  {condition}: all {n_chunks} chunks complete")

    # Save overall metadata
    meta = {
        "model": model_short,
        "n_total": n_total,
        "n_gen_tokens": n_gen_tokens,
        "conditions": ["tool_available", "no_tool"],
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    # Print label summary
    tool_available_outputs = [o for o in all_outputs if o["condition"] == "tool_available"]
    n_tool_call = sum(1 for o in tool_available_outputs if o.get("label") == "tool_call")
    n_tool_ignored = sum(1 for o in tool_available_outputs if o.get("label") == "direct_answer")
    print(f"\n  Label summary for {model_short}:")
    print(f"    tool_call: {n_tool_call}/{len(tool_available_outputs)}")
    print(f"    tool_ignored: {n_tool_ignored}/{len(tool_available_outputs)}")


def load_chunked_acts(model_short, condition):
    """Reassemble chunked activation tensors into a single tensor.

    Returns: Tensor[n_examples, n_layers, d_model] or None
    """
    acts_dir = os.path.join(ACTIVATIONS_DIR, model_short)
    meta_path = os.path.join(acts_dir, f"{condition}_metadata.json")

    if not os.path.exists(meta_path):
        print(f"  Warning: no metadata for {model_short}/{condition}")
        return None

    with open(meta_path) as f:
        meta = json.load(f)

    chunks = []
    for chunk_file in meta["chunk_files"]:
        chunk_path = os.path.join(acts_dir, chunk_file)
        if not os.path.exists(chunk_path):
            print(f"  Warning: missing chunk {chunk_path}")
            return None
        chunks.append(torch.load(chunk_path, map_location="cpu", weights_only=True))

    combined = torch.cat(chunks, dim=0)
    print(f"  Loaded {model_short}/{condition}: {combined.shape}")
    return combined


def load_outputs(model_short):
    """Load recorded model outputs."""
    out_dir = os.path.join(OUTPUTS_DIR, model_short)
    path = os.path.join(out_dir, "outputs.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)
