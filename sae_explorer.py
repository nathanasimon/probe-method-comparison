#!/usr/bin/env python
"""Interactive SAE Explorer for Gemma-3-4B with Gemma Scope 2.

Send prompts, see top SAE features, save activations.

Usage:
    python sae_explorer.py
    python sae_explorer.py --layer 22 --width 16k
"""

import argparse
import json
import os
import sys
import time

import torch
import numpy as np

sys.stdout.reconfigure(line_buffering=True)

# ─── Args ────────────────────────────────────────────────────────────────────

parser = argparse.ArgumentParser()
parser.add_argument("--layer", type=int, default=17, help="Layer for SAE (available: 9, 17, 22, 29)")
parser.add_argument("--width", default="16k", help="SAE width: 16k, 65k, 262k, 1m")
parser.add_argument("--l0", default="medium", help="L0 sparsity: small, medium, big")
parser.add_argument("--save-dir", default="sae_explorer_saves", help="Directory for saved activations")
args = parser.parse_args()

os.makedirs(args.save_dir, exist_ok=True)

# ─── Load model ──────────────────────────────────────────────────────────────

print("Loading Gemma-3-4B-IT (bfloat16)...")
from transformers import AutoModelForCausalLM, AutoTokenizer

# SAEs trained on base model, but IT works too (slight distributional shift)
MODEL_NAME = "google/gemma-3-4b-it"  # change to gemma-3-1b-it if OOM
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME, dtype=torch.bfloat16, device_map="cuda",
)
model.eval()
cfg = getattr(model.config, "text_config", model.config)
N_LAYERS = cfg.num_hidden_layers
D_MODEL = cfg.hidden_size
print(f"  Model: {N_LAYERS} layers, d_model={D_MODEL}, VRAM={torch.cuda.memory_allocated()/1e9:.1f}GB")

# ─── Load SAE ────────────────────────────────────────────────────────────────

print(f"Loading SAE: layer_{args.layer}_width_{args.width}_l0_{args.l0}...")
from sae_lens import SAE

sae = SAE.from_pretrained(
    release="gemma-scope-2-4b-pt-res",
    sae_id=f"layer_{args.layer}_width_{args.width}_l0_{args.l0}",
    device="cuda",
)
N_FEATURES = sae.cfg.d_sae
print(f"  SAE: {N_FEATURES} features, d_in={sae.cfg.d_in}")
print(f"  VRAM after SAE: {torch.cuda.memory_allocated()/1e9:.1f}GB")

# ─── Helpers ─────────────────────────────────────────────────────────────────

def get_activations_and_generate(prompt_text, max_new=100):
    """Run prompt, capture residual stream at SAE layer, generate response."""
    messages = [{"role": "user", "content": prompt_text}]
    formatted = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    input_ids = tokenizer(formatted, return_tensors="pt")["input_ids"].to("cuda")
    seq_len = input_ids.shape[1]

    # Hook to capture all positions at the SAE layer
    captured = {}
    def hook_fn(module, inp, out):
        h = out[0] if isinstance(out, tuple) else out
        captured["acts"] = h[0].detach().cpu().float()  # [seq_len, d_model]
    hook = model.language_model.layers[args.layer].register_forward_hook(hook_fn)

    # Forward pass (prompt only)
    with torch.no_grad():
        model(input_ids)
    hook.remove()

    acts = captured["acts"]  # [seq_len, d_model]

    # Generate response
    with torch.no_grad():
        output = model.generate(input_ids, max_new_tokens=max_new, do_sample=False,
                                temperature=None, top_p=None)
    response = tokenizer.decode(output[0, seq_len:], skip_special_tokens=True)

    del input_ids
    return acts, response, seq_len


def analyze_sae_features(acts, top_k=20):
    """Run activations through SAE, return top features per position and overall."""
    with torch.no_grad():
        # Encode all positions through SAE
        features = sae.encode(acts.to("cuda"))  # [seq_len, n_features]
        features = features.cpu()

    # Last token position (most relevant for next-token prediction)
    last_feats = features[-1]  # [n_features]
    top_vals, top_idxs = torch.topk(last_feats, top_k)

    # Mean activation across all positions
    mean_feats = features.mean(dim=0)
    mean_top_vals, mean_top_idxs = torch.topk(mean_feats, top_k)

    return {
        "features_all": features,  # [seq_len, n_features]
        "last_token_top_k": list(zip(top_idxs.tolist(), top_vals.tolist())),
        "mean_top_k": list(zip(mean_top_idxs.tolist(), mean_top_vals.tolist())),
        "n_active_last": int((last_feats > 0).sum()),
        "n_active_mean": int((mean_feats > 0).sum()),
    }


def display_results(prompt, response, sae_info, seq_len):
    """Pretty-print the results."""
    print(f"\n{'─'*60}")
    print(f"PROMPT: {prompt[:200]}")
    print(f"RESPONSE: {response[:300]}")
    print(f"{'─'*60}")
    print(f"Layer {args.layer} | Seq len: {seq_len} | Active features (last token): {sae_info['n_active_last']}/{N_FEATURES}")
    print(f"\nTop features at LAST token position:")
    print(f"  {'Feature':>8}  {'Activation':>12}")
    for feat_id, val in sae_info["last_token_top_k"][:15]:
        bar = "█" * int(min(val, 40))
        print(f"  {feat_id:>8}  {val:>12.4f}  {bar}")
    print(f"\nTop features AVERAGED across all positions:")
    print(f"  {'Feature':>8}  {'Activation':>12}")
    for feat_id, val in sae_info["mean_top_k"][:10]:
        print(f"  {feat_id:>8}  {val:>12.4f}")


def save_activation(prompt, response, acts, sae_info, filename=None):
    """Save activations and SAE features to disk."""
    if filename is None:
        timestamp = int(time.time())
        filename = f"act_{timestamp}"

    path = os.path.join(args.save_dir, filename)

    # Save raw activations
    torch.save(acts, f"{path}_residual.pt")

    # Save SAE features
    torch.save(sae_info["features_all"], f"{path}_sae_features.pt")

    # Save metadata
    meta = {
        "prompt": prompt,
        "response": response[:500],
        "layer": args.layer,
        "sae_width": args.width,
        "sae_l0": args.l0,
        "n_active_last": sae_info["n_active_last"],
        "top_features_last": sae_info["last_token_top_k"][:30],
        "top_features_mean": sae_info["mean_top_k"][:30],
    }
    with open(f"{path}_meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    print(f"  Saved: {path}_residual.pt, {path}_sae_features.pt, {path}_meta.json")
    return path


# ─── Interactive loop ────────────────────────────────────────────────────────

print(f"\n{'='*60}")
print(f"  SAE Explorer — Gemma-3-4B + Gemma Scope 2")
print(f"  Layer {args.layer} | Width {args.width} | L0 {args.l0}")
print(f"  {N_FEATURES} SAE features")
print(f"{'='*60}")
print(f"\nCommands:")
print(f"  Type a prompt to analyze")
print(f"  /save [name]  — save last activations")
print(f"  /layer N      — switch SAE layer (available: 9, 17, 22, 29)")
print(f"  /compare      — compare last two prompts' features")
print(f"  /quit         — exit")
print()

last_result = None
prev_result = None

while True:
    try:
        user_input = input(">>> ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\nBye!")
        break

    if not user_input:
        continue

    if user_input == "/quit":
        print("Bye!")
        break

    if user_input.startswith("/save"):
        if last_result is None:
            print("  Nothing to save yet — send a prompt first")
            continue
        parts = user_input.split(maxsplit=1)
        name = parts[1] if len(parts) > 1 else None
        save_activation(last_result["prompt"], last_result["response"],
                        last_result["acts"], last_result["sae_info"], name)
        continue

    if user_input.startswith("/layer"):
        parts = user_input.split()
        if len(parts) < 2:
            print("  Usage: /layer N  (available: 9, 17, 22, 29)")
            continue
        new_layer = int(parts[1])
        print(f"  Loading SAE for layer {new_layer}...")
        try:
            sae_new = SAE.from_pretrained(
                release="gemma-scope-2-4b-pt-res",
                sae_id=f"layer_{new_layer}_width_{args.width}_l0_{args.l0}",
                device="cuda",
            )
            del sae
            sae = sae_new
            args.layer = new_layer
            print(f"  Switched to layer {new_layer}")
        except Exception as e:
            print(f"  Failed: {e}")
        continue

    if user_input == "/compare":
        if last_result is None or prev_result is None:
            print("  Need at least 2 prompts to compare")
            continue
        f1 = last_result["sae_info"]["features_all"][-1]  # last token
        f2 = prev_result["sae_info"]["features_all"][-1]
        diff = f1 - f2
        top_diff_vals, top_diff_idxs = torch.topk(diff.abs(), 15)
        print(f"\n  Feature differences (last prompt vs previous):")
        print(f"  {'Feature':>8}  {'Diff':>10}  {'Last':>10}  {'Prev':>10}")
        for idx, val in zip(top_diff_idxs.tolist(), top_diff_vals.tolist()):
            print(f"  {idx:>8}  {diff[idx]:>+10.4f}  {f1[idx]:>10.4f}  {f2[idx]:>10.4f}")
        continue

    # Regular prompt — run analysis
    try:
        acts, response, seq_len = get_activations_and_generate(user_input)
        sae_info = analyze_sae_features(acts)
        display_results(user_input, response, sae_info, seq_len)

        prev_result = last_result
        last_result = {
            "prompt": user_input,
            "response": response,
            "acts": acts,
            "sae_info": sae_info,
        }
    except Exception as e:
        print(f"  Error: {e}")
        import traceback
        traceback.print_exc()
