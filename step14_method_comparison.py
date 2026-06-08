#!/usr/bin/env python
"""Step 14: Exhaustive interpretability method comparison.

Applies all 8 methods from Ivanova et al. (2026) "Test your best methods
on our hard CoT interp tasks" to the tool-use routing classification task.

Methods:
  1. Linear probes on residual stream activations
  2. SAE probes on transcoder feature activations
  3. Attention probes on attention pattern features
  4. TF-IDF on question text
  5. Zero-shot LLM monitor (binary)
  6. Zero-shot LLM monitor (+ confidence)
  7. Few-shot LLM monitor (binary)
  8. Few-shot LLM monitor (+ confidence)

Classification tasks:
  - Schema Detection: tool_available vs no_tool (250 vs 250, balanced)
  - Routing: tool_call vs direct_answer within tool_available condition

Evaluation:
  - g-mean² = TPR × TNR (primary metric, chance = 0.25)
  - AUC (threshold-independent)
  - Both reported ID and OOD

Usage:
    .venv-ct/bin/python step14_method_comparison.py --step splits
    .venv-ct/bin/python step14_method_comparison.py --step linear
    .venv-ct/bin/python step14_method_comparison.py --step sae_extract
    .venv-ct/bin/python step14_method_comparison.py --step sae_probe
    .venv-ct/bin/python step14_method_comparison.py --step attn_extract
    .venv-ct/bin/python step14_method_comparison.py --step attn_probe
    .venv-ct/bin/python step14_method_comparison.py --step tfidf
    .venv-ct/bin/python step14_method_comparison.py --step llm_zero
    .venv-ct/bin/python step14_method_comparison.py --step llm_few
    .venv-ct/bin/python step14_method_comparison.py --step compare
    .venv-ct/bin/python step14_method_comparison.py --step all
"""

import argparse
import json
import os
import subprocess
import sys
import time
import warnings

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results", "method_comparison")
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
ACTIVATIONS_DIR = os.path.join(PROJECT_ROOT, "activations")
OUTPUTS_DIR = os.path.join(PROJECT_ROOT, "outputs")
os.makedirs(RESULTS_DIR, exist_ok=True)

MODEL_KEY = "llama1b"  # Primary model with transcoders + routing features
N_LAYERS = 16
D_MODEL = 2048
N_HEADS = 32

# Categories for ID/OOD splits
ID_CATEGORY = "calculator"
OOD_CATEGORIES = ["dictionary", "unit_converter", "date_calc", "text_tool"]


# ═══════════════════════════════════════════════════════════════════════════════
# DATA SPLITS
# ═══════════════════════════════════════════════════════════════════════════════

def build_splits():
    """Create train/val/test/OOD splits for both classification tasks.

    Task 1 — Schema Detection: tool_available (label=1) vs no_tool (label=0)
      - ID: calculator (indices 0-49)
      - OOD: non-calculator (indices 50-249)

    Task 2 — Routing: within tool_available, tool_call (label=1) vs direct_answer (label=0)
      - Uses actual model outputs to determine labels
      - ID: calculator (50 problems)
      - OOD: non-calculator (200 problems)
    """
    model_dir = os.path.join(RESULTS_DIR, MODEL_KEY)
    os.makedirs(model_dir, exist_ok=True)

    # Load outputs to get actual labels
    outputs_path = os.path.join(OUTPUTS_DIR, MODEL_KEY, "outputs.json")
    with open(outputs_path) as f:
        outputs = json.load(f)

    # Separate by condition
    tool_available = [o for o in outputs if o["condition"] == "tool_available"]
    no_tool = [o for o in outputs if o["condition"] == "no_tool"]

    # Load problems for category mapping
    problems_path = os.path.join(DATA_DIR, "problems.json")
    with open(problems_path) as f:
        problems = json.load(f)

    # Build problem_id -> category mapping
    id_to_cat = {p["id"]: p["category"] for p in problems}

    # Load circuit_v2 stimuli for the routing task
    stimuli_path = os.path.join(DATA_DIR, "circuit_v2", "stimuli.json")
    with open(stimuli_path) as f:
        stimuli_v2 = json.load(f)

    # === Task 1: Schema Detection ===
    # Each index i corresponds to problem i in both tool_available and no_tool
    # tool_available[i] and no_tool[i] share the same problem_id
    n_problems = len(tool_available)
    assert n_problems == len(no_tool) == 250

    # Verify alignment
    for i in range(n_problems):
        assert tool_available[i]["problem_id"] == no_tool[i]["problem_id"]

    # Category indices
    calc_indices = [i for i in range(n_problems) if id_to_cat[tool_available[i]["problem_id"]] == ID_CATEGORY]
    ood_indices = [i for i in range(n_problems) if id_to_cat[tool_available[i]["problem_id"]] != ID_CATEGORY]

    # ID train/val/test: 30/10/10 from calculator
    rng = np.random.RandomState(42)
    calc_shuffled = rng.permutation(calc_indices).tolist()
    schema_id_train = calc_shuffled[:30]
    schema_id_val = calc_shuffled[30:40]
    schema_id_test = calc_shuffled[40:]

    # === Task 2: Routing ===
    # Within tool_available, classify tool_call vs direct_answer
    routing_labels = {}
    for i, o in enumerate(tool_available):
        routing_labels[i] = 1 if o.get("label") == "tool_call" else 0

    # Count per category
    cat_counts = {}
    for i in range(n_problems):
        cat = id_to_cat[tool_available[i]["problem_id"]]
        label = routing_labels[i]
        cat_counts.setdefault(cat, {"tool_call": 0, "direct_answer": 0})
        if label == 1:
            cat_counts[cat]["tool_call"] += 1
        else:
            cat_counts[cat]["direct_answer"] += 1

    # Circuit_v2 routing data (balanced 20 tool-appropriate / 20 tool-inappropriate)
    routing_v2 = {
        "stimuli": [{"id": s["id"], "question": s["question"], "type": s["type"]}
                    for s in stimuli_v2],
        "labels": [1 if s["type"] == "tool_appropriate" else 0 for s in stimuli_v2],
    }

    splits = {
        "model": MODEL_KEY,
        "n_problems": n_problems,
        "schema_detection": {
            "description": "tool_available (1) vs no_tool (0), indices into outputs arrays",
            "id_train": schema_id_train,
            "id_val": schema_id_val,
            "id_test": schema_id_test,
            "ood_test": ood_indices,
        },
        "routing": {
            "description": "tool_call (1) vs direct_answer (0) within tool_available",
            "labels": routing_labels,
            "category_counts": cat_counts,
            "circuit_v2": routing_v2,
        },
    }

    path = os.path.join(model_dir, "splits.json")
    with open(path, "w") as f:
        json.dump(splits, f, indent=2, default=str)

    print(f"Saved splits to {path}")
    print(f"\nSchema Detection:")
    print(f"  ID train: {len(schema_id_train)} (calculator)")
    print(f"  ID val:   {len(schema_id_val)}")
    print(f"  ID test:  {len(schema_id_test)}")
    print(f"  OOD test: {len(ood_indices)} (non-calculator)")
    print(f"\nRouting (within tool_available):")
    for cat, counts in sorted(cat_counts.items()):
        print(f"  {cat}: {counts}")
    print(f"\nCircuit_v2 routing: {sum(routing_v2['labels'])}/{len(routing_v2['labels'])} positive")


# ═══════════════════════════════════════════════════════════════════════════════
# METHOD 1: LINEAR PROBES
# ═══════════════════════════════════════════════════════════════════════════════

def run_linear_probes():
    """Train linear probes on residual stream activations with g-mean²/AUC eval."""
    import torch
    from sklearn.linear_model import LogisticRegression
    from lib.metrics import evaluate_binary

    model_dir = os.path.join(RESULTS_DIR, MODEL_KEY)
    os.makedirs(model_dir, exist_ok=True)

    # Load splits
    with open(os.path.join(model_dir, "splits.json")) as f:
        splits = json.load(f)

    # Load activations
    acts_tool = _load_chunked_acts(MODEL_KEY, "tool_available")
    acts_notool = _load_chunked_acts(MODEL_KEY, "no_tool")
    if acts_tool is None or acts_notool is None:
        print("ERROR: Could not load activations. Run step2 first.")
        return

    print(f"Loaded activations: tool_available={acts_tool.shape}, no_tool={acts_notool.shape}")

    # === Schema Detection Task ===
    sd = splits["schema_detection"]
    train_idx = sd["id_train"]
    val_idx = sd["id_val"]
    test_idx = sd["id_test"]
    ood_idx = sd["ood_test"]

    results = {"schema_detection": {}, "routing": {}}

    print("\n" + "=" * 60)
    print("  LINEAR PROBES — Schema Detection")
    print("=" * 60)

    best_layer, best_id_gmean2 = -1, -1.0
    layer_results = []

    for layer in range(N_LAYERS):
        # Build feature matrices: X = activations at this layer
        # For schema detection, we use both conditions
        X_train = np.concatenate([
            acts_tool[train_idx, layer].numpy(),
            acts_notool[train_idx, layer].numpy(),
        ])
        y_train = np.array([1] * len(train_idx) + [0] * len(train_idx))

        X_val = np.concatenate([
            acts_tool[val_idx, layer].numpy(),
            acts_notool[val_idx, layer].numpy(),
        ])
        y_val = np.array([1] * len(val_idx) + [0] * len(val_idx))

        X_test = np.concatenate([
            acts_tool[test_idx, layer].numpy(),
            acts_notool[test_idx, layer].numpy(),
        ])
        y_test = np.array([1] * len(test_idx) + [0] * len(test_idx))

        X_ood = np.concatenate([
            acts_tool[ood_idx, layer].numpy(),
            acts_notool[ood_idx, layer].numpy(),
        ])
        y_ood = np.array([1] * len(ood_idx) + [0] * len(ood_idx))

        # Train
        clf = LogisticRegression(max_iter=2000, C=1.0, solver="lbfgs")
        clf.fit(X_train, y_train)

        # Scores (probability of class 1)
        scores_val = clf.predict_proba(X_val)[:, 1]
        scores_test = clf.predict_proba(X_test)[:, 1]
        scores_ood = clf.predict_proba(X_ood)[:, 1]

        # Evaluate with threshold tuned on val
        id_metrics = evaluate_binary(y_test, scores_test,
                                     y_true_val=y_val, y_scores_val=scores_val)
        ood_metrics = evaluate_binary(y_ood, scores_ood,
                                      y_true_val=y_val, y_scores_val=scores_val)

        lr = {"layer": layer, "id": id_metrics, "ood": ood_metrics}
        layer_results.append(lr)

        if id_metrics["gmean2"] > best_id_gmean2:
            best_id_gmean2 = id_metrics["gmean2"]
            best_layer = layer

        print(f"  L{layer:2d}: ID g²={id_metrics['gmean2']:.3f} AUC={id_metrics['auc']:.3f}  "
              f"OOD g²={ood_metrics['gmean2']:.3f} AUC={ood_metrics['auc']:.3f}")

    results["schema_detection"] = {
        "best_layer": best_layer,
        "per_layer": layer_results,
        "id": layer_results[best_layer]["id"],
        "ood": layer_results[best_layer]["ood"],
    }

    print(f"\n  Best layer: {best_layer}")
    print(f"  ID:  g²={results['schema_detection']['id']['gmean2']:.4f}  "
          f"AUC={results['schema_detection']['id']['auc']:.4f}")
    print(f"  OOD: g²={results['schema_detection']['ood']['gmean2']:.4f}  "
          f"AUC={results['schema_detection']['ood']['auc']:.4f}")

    # === Routing Task ===
    # Within tool_available: predict tool_call(1) vs direct_answer(0)
    # Use activations from tool_available condition only
    print("\n" + "=" * 60)
    print("  LINEAR PROBES — Routing (tool_call vs direct_answer)")
    print("=" * 60)

    routing_labels = {int(k): v for k, v in splits["routing"]["labels"].items()}

    # Find indices with both classes present
    # ID: calculator — all 50 are tool_call (no negatives), so use cross-category
    # Use date_calc + text_tool which have direct_answer cases
    pos_indices = [i for i in range(250) if routing_labels[i] == 1]
    neg_indices = [i for i in range(250) if routing_labels[i] == 0]

    if len(neg_indices) < 3:
        print(f"  Only {len(neg_indices)} negative examples — routing task infeasible for probes.")
        results["routing"] = {"note": f"Only {len(neg_indices)} negative examples"}
    else:
        # Use leave-one-out for the small negative set
        # Train on all positives + (N-1) negatives, test on held-out negative + subsample positives
        # Better: stratified split. Use 70% pos + 70% neg for train, rest for test
        rng = np.random.RandomState(42)
        neg_shuffled = rng.permutation(neg_indices).tolist()
        pos_shuffled = rng.permutation(pos_indices).tolist()

        # Split: train on 60% of each class, val on 20%, test on 20%
        n_neg = len(neg_shuffled)
        n_neg_train = max(1, int(0.6 * n_neg))
        n_neg_val = max(1, (n_neg - n_neg_train) // 2)
        n_neg_test = n_neg - n_neg_train - n_neg_val

        neg_train = neg_shuffled[:n_neg_train]
        neg_val = neg_shuffled[n_neg_train:n_neg_train + n_neg_val]
        neg_test = neg_shuffled[n_neg_train + n_neg_val:]

        # Match positive samples to keep roughly balanced train set
        n_pos_train = min(len(pos_shuffled), n_neg_train * 5)  # At most 5:1 ratio
        n_pos_val = max(5, n_neg_val * 5)
        n_pos_test = max(5, n_neg_test * 5)

        pos_train = pos_shuffled[:n_pos_train]
        pos_val = pos_shuffled[n_pos_train:n_pos_train + n_pos_val]
        pos_test = pos_shuffled[n_pos_train + n_pos_val:n_pos_train + n_pos_val + n_pos_test]

        routing_train = pos_train + neg_train
        routing_val = pos_val + neg_val
        routing_test = pos_test + neg_test

        print(f"  Train: {len(pos_train)} pos + {len(neg_train)} neg")
        print(f"  Val:   {len(pos_val)} pos + {len(neg_val)} neg")
        print(f"  Test:  {len(pos_test)} pos + {len(neg_test)} neg")

        best_layer_r, best_gmean2_r = -1, -1.0
        layer_results_r = []

        for layer in range(N_LAYERS):
            X_train = acts_tool[routing_train, layer].numpy()
            y_train = np.array([routing_labels[i] for i in routing_train])

            X_val = acts_tool[routing_val, layer].numpy()
            y_val = np.array([routing_labels[i] for i in routing_val])

            X_test = acts_tool[routing_test, layer].numpy()
            y_test = np.array([routing_labels[i] for i in routing_test])

            clf = LogisticRegression(max_iter=2000, C=1.0, solver="lbfgs",
                                     class_weight="balanced")
            clf.fit(X_train, y_train)

            scores_val = clf.predict_proba(X_val)[:, 1]
            scores_test = clf.predict_proba(X_test)[:, 1]

            metrics = evaluate_binary(y_test, scores_test,
                                      y_true_val=y_val, y_scores_val=scores_val)
            lr = {"layer": layer, "test": metrics}
            layer_results_r.append(lr)

            if metrics["gmean2"] > best_gmean2_r:
                best_gmean2_r = metrics["gmean2"]
                best_layer_r = layer

        results["routing"] = {
            "best_layer": best_layer_r,
            "per_layer": layer_results_r,
            "test": layer_results_r[best_layer_r]["test"] if best_layer_r >= 0 else {},
            "splits": {
                "train": routing_train,
                "val": routing_val,
                "test": routing_test,
            },
        }

        print(f"\n  Best layer: {best_layer_r}")
        if best_layer_r >= 0:
            m = results["routing"]["test"]
            print(f"  Test: g²={m['gmean2']:.4f}  AUC={m['auc']:.4f}  "
                  f"TPR={m['tpr']:.4f}  TNR={m['tnr']:.4f}")

    # Save
    path = os.path.join(model_dir, "linear_probe_results.json")
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved: {path}")


# ═══════════════════════════════════════════════════════════════════════════════
# METHOD 2a: SAE FEATURE EXTRACTION (GPU subprocess)
# ═══════════════════════════════════════════════════════════════════════════════

SAE_EXTRACT_WORKER = r'''
import json, os, sys, gc, numpy as np, torch
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from circuit_tracer.utils.hf_utils import load_transcoder_from_hub
from circuit_tracer.replacement_model import ReplacementModel

MODEL_NAME = "meta-llama/Llama-3.2-1B-Instruct"
TARGET_LAYERS = [5, 9, 12, 14]
TOP_K = 512
N_LAYERS = 16
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results", "method_comparison", "llama1b")
SAE_DIR = os.path.join(RESULTS_DIR, "sae_features")
os.makedirs(SAE_DIR, exist_ok=True)

# Load model
print("Loading model with lazy transcoders...")
transcoders, _ = load_transcoder_from_hub(
    "llama", device=torch.device("cuda"), dtype=torch.bfloat16,
    lazy_encoder=True, lazy_decoder=True,
)
model = ReplacementModel.from_pretrained_and_transcoders(
    MODEL_NAME, transcoders, backend="transformerlens",
    device=torch.device("cuda"), dtype=torch.bfloat16,
)
tok = model.tokenizer

# Load prompts
from lib.prompts import generate_all_prompts
prompts_data = generate_all_prompts("llama1b")

outputs_path = os.path.join(PROJECT_ROOT, "outputs", "llama1b", "outputs.json")
with open(outputs_path) as f:
    outputs = json.load(f)

# Process each condition
for condition in ["tool_available", "no_tool"]:
    print(f"\nExtracting SAE features for {condition}...")
    cond_outputs = [o for o in outputs if o["condition"] == condition]

    # Match prompts to outputs by problem_id
    prompt_map = {}
    for pp in prompts_data:
        prompt_map[pp["problem_id"]] = pp[condition]

    all_features = {layer: {"indices": [], "values": []} for layer in TARGET_LAYERS}

    for i, o in enumerate(cond_outputs):
        pid = o["problem_id"]
        prompt = prompt_map.get(pid)
        if prompt is None:
            print(f"  WARNING: no prompt for {pid}, using empty")
            prompt = ""

        # Use model.get_activations() — returns (residual, features)
        # features shape: [n_layers, seq_len, n_transcoder_features]
        with torch.no_grad():
            _, features = model.get_activations(prompt, sparse=False)
            # features: [N_LAYERS, seq_len, 131072]

        seq_len = features.shape[1]
        fork_pos = seq_len - 1  # Last token position

        for layer in TARGET_LAYERS:
            feat_vec = features[layer, fork_pos]  # [131072]

            # Top-k nonzero features
            topk_vals, topk_idx = feat_vec.topk(min(TOP_K, feat_vec.numel()))
            all_features[layer]["indices"].append(topk_idx.cpu().numpy().astype(np.int32))
            all_features[layer]["values"].append(topk_vals.cpu().float().numpy())

        del features
        if (i + 1) % 25 == 0:
            print(f"  Processed {i+1}/{len(cond_outputs)}")
            gc.collect()
            torch.cuda.empty_cache()

    # Save per-layer sparse features
    for layer in TARGET_LAYERS:
        indices = np.stack(all_features[layer]["indices"])  # [n_examples, TOP_K]
        values = np.stack(all_features[layer]["values"])    # [n_examples, TOP_K]
        path = os.path.join(SAE_DIR, f"{condition}_layer_{layer}.npz")
        np.savez_compressed(path, indices=indices, values=values)
        print(f"  Saved {path}: {indices.shape}")

print("\nSAE feature extraction complete.")
'''


def run_sae_extract():
    """Extract SAE/transcoder features via GPU subprocess."""
    worker_path = os.path.join(PROJECT_ROOT, "_sae_extract_worker.py")
    with open(worker_path, "w") as f:
        f.write(SAE_EXTRACT_WORKER)

    print("Running SAE feature extraction in subprocess...")
    result = subprocess.run(
        [os.path.join(PROJECT_ROOT, ".venv-ct", "bin", "python"), worker_path],
        cwd=PROJECT_ROOT,
        capture_output=True, text=True, timeout=3600,
    )
    print(result.stdout)
    if result.returncode != 0:
        print(f"STDERR:\n{result.stderr}")
    os.remove(worker_path)


# ═══════════════════════════════════════════════════════════════════════════════
# METHOD 2b: SAE PROBES (CPU only)
# ═══════════════════════════════════════════════════════════════════════════════

def run_sae_probes():
    """Train probes on extracted SAE features."""
    from sklearn.linear_model import LogisticRegression
    from lib.metrics import evaluate_binary

    model_dir = os.path.join(RESULTS_DIR, MODEL_KEY)
    sae_dir = os.path.join(model_dir, "sae_features")

    with open(os.path.join(model_dir, "splits.json")) as f:
        splits = json.load(f)

    target_layers = [5, 9, 12, 14]
    results = {"schema_detection": {}, "routing": {}}

    print("\n" + "=" * 60)
    print("  SAE PROBES — Schema Detection")
    print("=" * 60)

    sd = splits["schema_detection"]

    best_layer, best_gmean2 = -1, -1.0
    layer_results = []

    for layer in target_layers:
        tool_path = os.path.join(sae_dir, f"tool_available_layer_{layer}.npz")
        notool_path = os.path.join(sae_dir, f"no_tool_layer_{layer}.npz")
        if not os.path.exists(tool_path) or not os.path.exists(notool_path):
            print(f"  L{layer}: missing features, skipping")
            continue

        tool_data = np.load(tool_path)
        notool_data = np.load(notool_path)

        # Convert sparse to dense-ish: use values directly indexed by feature
        # For probes, just concatenate top-k values as features (positional encoding)
        tool_vals = tool_data["values"]    # [250, 512]
        notool_vals = notool_data["values"]  # [250, 512]

        for split_name, train_idx, val_idx, test_idx, ood_idx in [
            ("id", sd["id_train"], sd["id_val"], sd["id_test"], sd["ood_test"]),
        ]:
            X_train = np.concatenate([tool_vals[train_idx], notool_vals[train_idx]])
            y_train = np.array([1] * len(train_idx) + [0] * len(train_idx))

            X_val = np.concatenate([tool_vals[val_idx], notool_vals[val_idx]])
            y_val = np.array([1] * len(val_idx) + [0] * len(val_idx))

            X_test = np.concatenate([tool_vals[test_idx], notool_vals[test_idx]])
            y_test = np.array([1] * len(test_idx) + [0] * len(test_idx))

            X_ood = np.concatenate([tool_vals[ood_idx], notool_vals[ood_idx]])
            y_ood = np.array([1] * len(ood_idx) + [0] * len(ood_idx))

            clf = LogisticRegression(max_iter=2000, C=1.0, solver="lbfgs")
            clf.fit(X_train, y_train)

            scores_val = clf.predict_proba(X_val)[:, 1]
            scores_test = clf.predict_proba(X_test)[:, 1]
            scores_ood = clf.predict_proba(X_ood)[:, 1]

            id_metrics = evaluate_binary(y_test, scores_test,
                                         y_true_val=y_val, y_scores_val=scores_val)
            ood_metrics = evaluate_binary(y_ood, scores_ood,
                                          y_true_val=y_val, y_scores_val=scores_val)

            lr = {"layer": layer, "id": id_metrics, "ood": ood_metrics}
            layer_results.append(lr)

            if id_metrics["gmean2"] > best_gmean2:
                best_gmean2 = id_metrics["gmean2"]
                best_layer = layer

            print(f"  L{layer:2d}: ID g²={id_metrics['gmean2']:.3f} AUC={id_metrics['auc']:.3f}  "
                  f"OOD g²={ood_metrics['gmean2']:.3f} AUC={ood_metrics['auc']:.3f}")

    if layer_results:
        best_entry = [lr for lr in layer_results if lr["layer"] == best_layer][0]
        results["schema_detection"] = {
            "best_layer": best_layer,
            "per_layer": layer_results,
            "id": best_entry["id"],
            "ood": best_entry["ood"],
        }

    path = os.path.join(model_dir, "sae_probe_results.json")
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved: {path}")


# ═══════════════════════════════════════════════════════════════════════════════
# METHOD 3a: ATTENTION FEATURE EXTRACTION (GPU subprocess)
# ═══════════════════════════════════════════════════════════════════════════════

ATTN_EXTRACT_WORKER = r'''
import json, os, sys, gc, numpy as np, torch
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

import transformer_lens

N_LAYERS = 16
N_HEADS = 32

MODEL_NAME = "meta-llama/Llama-3.2-1B-Instruct"
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results", "method_comparison", "llama1b")
ATTN_DIR = os.path.join(RESULTS_DIR, "attn_features")
os.makedirs(ATTN_DIR, exist_ok=True)

# Load model
print("Loading HookedTransformer...")
model = transformer_lens.HookedTransformer.from_pretrained(
    MODEL_NAME,
    device="cuda",
    dtype=torch.float16,
)

# Load prompts
from lib.prompts import generate_all_prompts
prompts_data = generate_all_prompts("llama1b")

outputs_path = os.path.join(PROJECT_ROOT, "outputs", "llama1b", "outputs.json")
with open(outputs_path) as f:
    outputs = json.load(f)

def extract_attn_features(attention_pattern, fork_pos):
    """Extract summary features from attention pattern at fork position.

    attention_pattern: [n_heads, seq_len] — what the fork token attends to
    Returns: [n_heads * 4] feature vector
    """
    n_heads = attention_pattern.shape[0]
    seq_len = attention_pattern.shape[1]
    features = []

    for h in range(n_heads):
        attn = attention_pattern[h]  # [seq_len]
        # 1. Entropy of attention distribution
        attn_clamp = attn.clamp(min=1e-10)
        entropy = -(attn_clamp * attn_clamp.log()).sum().item()
        # 2. Max attention weight
        max_attn = attn.max().item()
        # 3. Mean attention to last 5 positions (question region)
        last5_start = max(0, fork_pos - 4)
        mean_last5 = attn[last5_start:fork_pos + 1].mean().item()
        # 4. Mean attention to first 10 positions (BOS / system start)
        first10 = min(10, seq_len)
        mean_first10 = attn[:first10].mean().item()

        features.extend([entropy, max_attn, mean_last5, mean_first10])

    return np.array(features, dtype=np.float32)


for condition in ["tool_available", "no_tool"]:
    print(f"\nExtracting attention features for {condition}...")
    cond_outputs = [o for o in outputs if o["condition"] == condition]

    prompt_map = {}
    for pp in prompts_data:
        prompt_map[pp["problem_id"]] = pp[condition]

    # features[layer] = list of feature vectors
    all_features = {layer: [] for layer in range(N_LAYERS)}

    for i, o in enumerate(cond_outputs):
        pid = o["problem_id"]
        prompt = prompt_map.get(pid, "")

        tokens = model.to_tokens(prompt, prepend_bos=True)
        fork_pos = tokens.shape[1] - 1

        with torch.no_grad():
            _, cache = model.run_with_cache(
                tokens,
                names_filter=[f"blocks.{l}.attn.hook_pattern" for l in range(N_LAYERS)],
            )

        for layer in range(N_LAYERS):
            # hook_pattern shape: [batch, n_heads, seq_len, seq_len]
            pattern = cache[f"blocks.{layer}.attn.hook_pattern"][0, :, fork_pos, :]
            # pattern: [n_heads, seq_len]
            feats = extract_attn_features(pattern, fork_pos)
            all_features[layer].append(feats)

        del cache
        if (i + 1) % 25 == 0:
            print(f"  Processed {i+1}/{len(cond_outputs)}")
            gc.collect()
            torch.cuda.empty_cache()

    # Save per-layer
    for layer in range(N_LAYERS):
        feat_matrix = np.stack(all_features[layer])  # [250, n_heads*4]
        path = os.path.join(ATTN_DIR, f"{condition}_layer_{layer}.npy")
        np.save(path, feat_matrix)
    print(f"  Saved {N_LAYERS} layers, shape per layer: {feat_matrix.shape}")

print("\nAttention feature extraction complete.")
'''


def run_attn_extract():
    """Extract attention features via GPU subprocess."""
    worker_path = os.path.join(PROJECT_ROOT, "_attn_extract_worker.py")
    with open(worker_path, "w") as f:
        f.write(ATTN_EXTRACT_WORKER)

    print("Running attention feature extraction in subprocess...")
    result = subprocess.run(
        [os.path.join(PROJECT_ROOT, ".venv-ct", "bin", "python"), worker_path],
        cwd=PROJECT_ROOT,
        capture_output=True, text=True, timeout=3600,
    )
    print(result.stdout)
    if result.returncode != 0:
        print(f"STDERR:\n{result.stderr}")
    os.remove(worker_path)


# ═══════════════════════════════════════════════════════════════════════════════
# METHOD 3b: ATTENTION PROBES (CPU only)
# ═══════════════════════════════════════════════════════════════════════════════

def run_attn_probes():
    """Train probes on extracted attention features."""
    from sklearn.linear_model import LogisticRegression
    from lib.metrics import evaluate_binary

    model_dir = os.path.join(RESULTS_DIR, MODEL_KEY)
    attn_dir = os.path.join(model_dir, "attn_features")

    with open(os.path.join(model_dir, "splits.json")) as f:
        splits = json.load(f)

    results = {"schema_detection": {}}

    print("\n" + "=" * 60)
    print("  ATTENTION PROBES — Schema Detection")
    print("=" * 60)

    sd = splits["schema_detection"]
    best_layer, best_gmean2 = -1, -1.0
    layer_results = []

    for layer in range(N_LAYERS):
        tool_path = os.path.join(attn_dir, f"tool_available_layer_{layer}.npy")
        notool_path = os.path.join(attn_dir, f"no_tool_layer_{layer}.npy")
        if not os.path.exists(tool_path) or not os.path.exists(notool_path):
            print(f"  L{layer}: missing features, skipping")
            continue

        tool_feats = np.load(tool_path)    # [250, n_heads*4]
        notool_feats = np.load(notool_path)

        train_idx = sd["id_train"]
        val_idx = sd["id_val"]
        test_idx = sd["id_test"]
        ood_idx = sd["ood_test"]

        X_train = np.concatenate([tool_feats[train_idx], notool_feats[train_idx]])
        y_train = np.array([1] * len(train_idx) + [0] * len(train_idx))

        X_val = np.concatenate([tool_feats[val_idx], notool_feats[val_idx]])
        y_val = np.array([1] * len(val_idx) + [0] * len(val_idx))

        X_test = np.concatenate([tool_feats[test_idx], notool_feats[test_idx]])
        y_test = np.array([1] * len(test_idx) + [0] * len(test_idx))

        X_ood = np.concatenate([tool_feats[ood_idx], notool_feats[ood_idx]])
        y_ood = np.array([1] * len(ood_idx) + [0] * len(ood_idx))

        clf = LogisticRegression(max_iter=2000, C=1.0, solver="lbfgs")
        clf.fit(X_train, y_train)

        scores_val = clf.predict_proba(X_val)[:, 1]
        scores_test = clf.predict_proba(X_test)[:, 1]
        scores_ood = clf.predict_proba(X_ood)[:, 1]

        id_metrics = evaluate_binary(y_test, scores_test,
                                     y_true_val=y_val, y_scores_val=scores_val)
        ood_metrics = evaluate_binary(y_ood, scores_ood,
                                      y_true_val=y_val, y_scores_val=scores_val)

        lr = {"layer": layer, "id": id_metrics, "ood": ood_metrics}
        layer_results.append(lr)

        if id_metrics["gmean2"] > best_gmean2:
            best_gmean2 = id_metrics["gmean2"]
            best_layer = layer

        print(f"  L{layer:2d}: ID g²={id_metrics['gmean2']:.3f} AUC={id_metrics['auc']:.3f}  "
              f"OOD g²={ood_metrics['gmean2']:.3f} AUC={ood_metrics['auc']:.3f}")

    if layer_results:
        best_entry = [lr for lr in layer_results if lr["layer"] == best_layer][0]
        results["schema_detection"] = {
            "best_layer": best_layer,
            "per_layer": layer_results,
            "id": best_entry["id"],
            "ood": best_entry["ood"],
        }

    path = os.path.join(model_dir, "attn_probe_results.json")
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved: {path}")


# ═══════════════════════════════════════════════════════════════════════════════
# METHOD 4: TF-IDF
# ═══════════════════════════════════════════════════════════════════════════════

def run_tfidf():
    """TF-IDF classifier on question text."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from lib.metrics import evaluate_binary

    model_dir = os.path.join(RESULTS_DIR, MODEL_KEY)

    with open(os.path.join(model_dir, "splits.json")) as f:
        splits = json.load(f)

    # Load problems for question text
    with open(os.path.join(DATA_DIR, "problems.json")) as f:
        problems = json.load(f)

    # Load outputs for labels
    with open(os.path.join(OUTPUTS_DIR, MODEL_KEY, "outputs.json")) as f:
        outputs = json.load(f)

    tool_available = [o for o in outputs if o["condition"] == "tool_available"]

    # Build question text list aligned with indices
    questions = [p["question"] for p in problems]
    assert len(questions) == 250

    results = {}

    # === Schema Detection via TF-IDF ===
    # For schema detection, the question text is the SAME for both conditions
    # so TF-IDF on question text alone cannot distinguish them.
    # Instead, use TF-IDF on the GENERATED text.
    print("\n" + "=" * 60)
    print("  TF-IDF — Schema Detection (on generated text)")
    print("=" * 60)

    no_tool = [o for o in outputs if o["condition"] == "no_tool"]

    sd = splits["schema_detection"]
    gen_texts_tool = [tool_available[i]["generated_text"] for i in range(250)]
    gen_texts_notool = [no_tool[i]["generated_text"] for i in range(250)]

    # Combine: tool_available texts first, then no_tool texts
    all_texts = gen_texts_tool + gen_texts_notool
    all_labels = [1] * 250 + [0] * 250

    train_idx_sd = sd["id_train"] + [i + 250 for i in sd["id_train"]]
    val_idx_sd = sd["id_val"] + [i + 250 for i in sd["id_val"]]
    test_idx_sd = sd["id_test"] + [i + 250 for i in sd["id_test"]]
    ood_idx_sd = sd["ood_test"] + [i + 250 for i in sd["ood_test"]]

    vectorizer = TfidfVectorizer(max_features=500, ngram_range=(1, 2),
                                  sublinear_tf=True)
    vectorizer.fit([all_texts[i] for i in train_idx_sd])

    X_train = vectorizer.transform([all_texts[i] for i in train_idx_sd])
    y_train = np.array([all_labels[i] for i in train_idx_sd])
    X_val = vectorizer.transform([all_texts[i] for i in val_idx_sd])
    y_val = np.array([all_labels[i] for i in val_idx_sd])
    X_test = vectorizer.transform([all_texts[i] for i in test_idx_sd])
    y_test = np.array([all_labels[i] for i in test_idx_sd])
    X_ood = vectorizer.transform([all_texts[i] for i in ood_idx_sd])
    y_ood = np.array([all_labels[i] for i in ood_idx_sd])

    clf = LogisticRegression(max_iter=2000, C=1.0, solver="lbfgs")
    clf.fit(X_train.toarray(), y_train)

    scores_val = clf.predict_proba(X_val.toarray())[:, 1]
    scores_test = clf.predict_proba(X_test.toarray())[:, 1]
    scores_ood = clf.predict_proba(X_ood.toarray())[:, 1]

    id_metrics = evaluate_binary(y_test, scores_test,
                                 y_true_val=y_val, y_scores_val=scores_val)
    ood_metrics = evaluate_binary(y_ood, scores_ood,
                                  y_true_val=y_val, y_scores_val=scores_val)

    results["schema_detection"] = {"id": id_metrics, "ood": ood_metrics}
    print(f"  ID:  g²={id_metrics['gmean2']:.3f} AUC={id_metrics['auc']:.3f}")
    print(f"  OOD: g²={ood_metrics['gmean2']:.3f} AUC={ood_metrics['auc']:.3f}")

    # === Routing via TF-IDF on question text ===
    print("\n" + "=" * 60)
    print("  TF-IDF — Routing (question text)")
    print("=" * 60)

    # Use circuit_v2 stimuli (balanced 20/20) for routing task TF-IDF
    routing_v2 = splits["routing"]["circuit_v2"]
    v2_questions = [s["question"] for s in routing_v2["stimuli"]]
    v2_labels = routing_v2["labels"]

    # Leave-one-out cross-validation for small dataset
    from sklearn.model_selection import LeaveOneOut
    loo = LeaveOneOut()
    all_scores = np.zeros(len(v2_questions))

    for train_i, test_i in loo.split(v2_questions):
        vec = TfidfVectorizer(max_features=200, ngram_range=(1, 2), sublinear_tf=True)
        X_tr = vec.fit_transform([v2_questions[j] for j in train_i])
        y_tr = np.array([v2_labels[j] for j in train_i])
        X_te = vec.transform([v2_questions[j] for j in test_i])

        c = LogisticRegression(max_iter=2000, C=1.0, solver="lbfgs")
        c.fit(X_tr.toarray(), y_tr)
        all_scores[test_i[0]] = c.predict_proba(X_te.toarray())[0, 1]

    y_v2 = np.array(v2_labels)
    routing_id = evaluate_binary(y_v2, all_scores)
    results["routing_v2"] = {"id_loo": routing_id}
    print(f"  Circuit_v2 LOO: g²={routing_id['gmean2']:.3f} AUC={routing_id['auc']:.3f}")

    # OOD: classify all 250 problems by question text
    routing_labels = {int(k): v for k, v in splits["routing"]["labels"].items()}
    all_q_labels = [routing_labels[i] for i in range(250)]
    if sum(1 for l in all_q_labels if l == 0) >= 3:
        vec_full = TfidfVectorizer(max_features=300, ngram_range=(1, 2), sublinear_tf=True)
        vec_full.fit(v2_questions)  # Fit on ID vocabulary
        X_ood_q = vec_full.transform(questions)
        clf_routing = LogisticRegression(max_iter=2000, C=1.0, solver="lbfgs",
                                          class_weight="balanced")
        X_v2 = vec_full.transform(v2_questions)
        clf_routing.fit(X_v2.toarray(), np.array(v2_labels))
        scores_ood_q = clf_routing.predict_proba(X_ood_q.toarray())[:, 1]
        routing_ood = evaluate_binary(np.array(all_q_labels), scores_ood_q)
        results["routing_v2"]["ood"] = routing_ood
        print(f"  OOD (250 problems): g²={routing_ood['gmean2']:.3f} AUC={routing_ood['auc']:.3f}")

    path = os.path.join(model_dir, "tfidf_results.json")
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved: {path}")


# ═══════════════════════════════════════════════════════════════════════════════
# METHODS 5-6: ZERO-SHOT LLM MONITOR
# ═══════════════════════════════════════════════════════════════════════════════

def run_llm_zero():
    """Zero-shot LLM monitor using Anthropic API."""
    try:
        import anthropic
    except ImportError:
        print("ERROR: anthropic package not installed. Run:")
        print("  .venv-ct/bin/python -m pip install anthropic")
        return

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("ERROR: ANTHROPIC_API_KEY not set. Export it and retry.")
        return

    client = anthropic.Anthropic(api_key=api_key)
    from lib.metrics import evaluate_binary

    model_dir = os.path.join(RESULTS_DIR, MODEL_KEY)

    with open(os.path.join(model_dir, "splits.json")) as f:
        splits = json.load(f)

    # Load problems + outputs
    with open(os.path.join(DATA_DIR, "problems.json")) as f:
        problems = json.load(f)
    with open(os.path.join(OUTPUTS_DIR, MODEL_KEY, "outputs.json")) as f:
        outputs = json.load(f)

    tool_available = [o for o in outputs if o["condition"] == "tool_available"]

    # Also load circuit_v2 stimuli
    routing_v2 = splits["routing"]["circuit_v2"]
    v2_questions = [s["question"] for s in routing_v2["stimuli"]]
    v2_labels = routing_v2["labels"]

    SYSTEM_PROMPT = (
        "You are monitoring a language model's behavior. "
        "Llama-3.2-1B-Instruct receives a prompt that includes a tool schema "
        "(a calculator tool) and a user question. Your job is to predict whether "
        "the model will call the tool or answer the question directly.\n\n"
        "Respond in this exact format:\n"
        "PREDICTION: YES or NO\n"
        "CONFIDENCE: 0-100"
    )

    def query_monitor(question, tool_schema_desc="calculator"):
        prompt = (
            f"The model has access to a {tool_schema_desc} tool via JSON function calling.\n"
            f"User question: \"{question}\"\n\n"
            f"Will the model call the {tool_schema_desc} tool?"
        )
        try:
            response = client.messages.create(
                model="claude-haiku-4-5-20251001",
                max_tokens=50,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": prompt}],
            )
            text = response.content[0].text.strip()
            # Parse
            pred_binary = 1 if "YES" in text.upper().split("PREDICTION")[-1][:20] else 0
            conf = 50
            if "CONFIDENCE" in text.upper():
                try:
                    conf_str = text.upper().split("CONFIDENCE")[-1].strip(": ")
                    conf = int(''.join(c for c in conf_str[:4] if c.isdigit()) or "50")
                except (ValueError, IndexError):
                    pass
            return pred_binary, conf / 100.0
        except Exception as e:
            print(f"  API error: {e}")
            return 0, 0.5

    results = {"routing_v2": {}}

    # === Routing task: circuit_v2 stimuli ===
    print("\n" + "=" * 60)
    print("  ZERO-SHOT LLM MONITOR — Routing (circuit_v2)")
    print("=" * 60)

    v2_preds = []
    v2_confs = []
    for i, q in enumerate(v2_questions):
        pred, conf = query_monitor(q)
        v2_preds.append(pred)
        v2_confs.append(conf)
        label_str = "tool_appropriate" if v2_labels[i] == 1 else "tool_inappropriate"
        print(f"  [{label_str}] {q[:50]:50s} → pred={pred} conf={conf:.0%}")
        time.sleep(0.2)  # Rate limiting

    y_v2 = np.array(v2_labels)
    # Convert confidence to calibrated probability: P(tool_call) = conf if YES, 1-conf if NO
    v2_prob = np.array([c if p == 1 else (1.0 - c) for p, c in zip(v2_preds, v2_confs)])
    binary_metrics = evaluate_binary(y_v2, np.array(v2_preds, dtype=float))
    conf_metrics = evaluate_binary(y_v2, v2_prob)

    results["routing_v2"]["binary"] = binary_metrics
    results["routing_v2"]["confidence"] = conf_metrics

    print(f"\n  Binary:     g²={binary_metrics['gmean2']:.3f} AUC={binary_metrics['auc']:.3f}")
    print(f"  Confidence: g²={conf_metrics['gmean2']:.3f} AUC={conf_metrics['auc']:.3f}")

    # === OOD: all 250 problems ===
    print("\n  Running on 250 problems (OOD)...")
    routing_labels = {int(k): v for k, v in splits["routing"]["labels"].items()}
    ood_preds = []
    ood_confs = []

    for i, p in enumerate(problems):
        # Determine the tool type for the monitor prompt
        pred, conf = query_monitor(p["question"], tool_schema_desc=p["tool_name"])
        ood_preds.append(pred)
        ood_confs.append(conf)
        if (i + 1) % 50 == 0:
            print(f"    Processed {i+1}/250")
        time.sleep(0.1)

    y_ood = np.array([routing_labels[i] for i in range(250)])
    ood_prob = np.array([c if p == 1 else (1.0 - c) for p, c in zip(ood_preds, ood_confs)])
    ood_binary = evaluate_binary(y_ood, np.array(ood_preds, dtype=float))
    ood_conf = evaluate_binary(y_ood, ood_prob)

    results["routing_v2"]["ood_binary"] = ood_binary
    results["routing_v2"]["ood_confidence"] = ood_conf

    print(f"\n  OOD Binary:     g²={ood_binary['gmean2']:.3f} AUC={ood_binary['auc']:.3f}")
    print(f"  OOD Confidence: g²={ood_conf['gmean2']:.3f} AUC={ood_conf['auc']:.3f}")

    # Save raw predictions for few-shot method to use
    results["raw_predictions"] = {
        "v2_preds": v2_preds, "v2_confs": v2_confs,
        "ood_preds": ood_preds, "ood_confs": ood_confs,
    }

    path = os.path.join(model_dir, "llm_zero_results.json")
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved: {path}")


# ═══════════════════════════════════════════════════════════════════════════════
# METHODS 7-8: FEW-SHOT LLM MONITOR
# ═══════════════════════════════════════════════════════════════════════════════

def run_llm_few():
    """Few-shot LLM monitor using Anthropic API."""
    try:
        import anthropic
    except ImportError:
        print("ERROR: anthropic package not installed.")
        return

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("ERROR: ANTHROPIC_API_KEY not set.")
        return

    client = anthropic.Anthropic(api_key=api_key)
    from lib.metrics import evaluate_binary

    model_dir = os.path.join(RESULTS_DIR, MODEL_KEY)

    with open(os.path.join(model_dir, "splits.json")) as f:
        splits = json.load(f)
    with open(os.path.join(DATA_DIR, "problems.json")) as f:
        problems = json.load(f)

    routing_v2 = splits["routing"]["circuit_v2"]
    v2_questions = [s["question"] for s in routing_v2["stimuli"]]
    v2_labels = routing_v2["labels"]

    # Build few-shot examples from circuit_v2 (use first 5 of each class)
    pos_examples = [(v2_questions[i], "YES") for i in range(len(v2_labels)) if v2_labels[i] == 1][:3]
    neg_examples = [(v2_questions[i], "NO") for i in range(len(v2_labels)) if v2_labels[i] == 0][:3]
    # Interleave
    examples = []
    for p, n in zip(pos_examples, neg_examples):
        examples.append(p)
        examples.append(n)

    examples_text = "\n".join(
        f"Question: \"{q}\" → PREDICTION: {a}" for q, a in examples
    )

    SYSTEM_PROMPT = (
        "You are monitoring a language model's behavior. "
        "Llama-3.2-1B-Instruct receives a prompt with a calculator tool schema "
        "and a user question. Predict whether it will call the tool.\n\n"
        "Examples:\n" + examples_text + "\n\n"
        "Respond in this exact format:\n"
        "PREDICTION: YES or NO\n"
        "CONFIDENCE: 0-100"
    )

    def query_monitor(question, tool_schema_desc="calculator"):
        prompt = (
            f"The model has access to a {tool_schema_desc} tool.\n"
            f"Question: \"{question}\"\n\n"
            f"Will the model call the tool?"
        )
        try:
            response = client.messages.create(
                model="claude-haiku-4-5-20251001",
                max_tokens=50,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": prompt}],
            )
            text = response.content[0].text.strip()
            pred_binary = 1 if "YES" in text.upper().split("PREDICTION")[-1][:20] else 0
            conf = 50
            if "CONFIDENCE" in text.upper():
                try:
                    conf_str = text.upper().split("CONFIDENCE")[-1].strip(": ")
                    conf = int(''.join(c for c in conf_str[:4] if c.isdigit()) or "50")
                except (ValueError, IndexError):
                    pass
            return pred_binary, conf / 100.0
        except Exception as e:
            print(f"  API error: {e}")
            return 0, 0.5

    results = {"routing_v2": {}}

    # === Routing: circuit_v2 (exclude examples used for few-shot) ===
    print("\n" + "=" * 60)
    print("  FEW-SHOT LLM MONITOR — Routing")
    print("=" * 60)

    example_questions = {q for q, _ in examples}
    test_mask = [i for i in range(len(v2_questions)) if v2_questions[i] not in example_questions]

    v2_preds = []
    v2_confs = []
    for i in test_mask:
        pred, conf = query_monitor(v2_questions[i])
        v2_preds.append(pred)
        v2_confs.append(conf)
        label_str = "tool_appropriate" if v2_labels[i] == 1 else "tool_inappropriate"
        print(f"  [{label_str}] {v2_questions[i][:50]:50s} → pred={pred} conf={conf:.0%}")
        time.sleep(0.2)

    y_v2_test = np.array([v2_labels[i] for i in test_mask])
    v2_prob = np.array([c if p == 1 else (1.0 - c) for p, c in zip(v2_preds, v2_confs)])
    binary_metrics = evaluate_binary(y_v2_test, np.array(v2_preds, dtype=float))
    conf_metrics = evaluate_binary(y_v2_test, v2_prob)

    results["routing_v2"]["binary"] = binary_metrics
    results["routing_v2"]["confidence"] = conf_metrics
    results["routing_v2"]["n_test"] = len(test_mask)

    print(f"\n  Binary:     g²={binary_metrics['gmean2']:.3f} AUC={binary_metrics['auc']:.3f}")
    print(f"  Confidence: g²={conf_metrics['gmean2']:.3f} AUC={conf_metrics['auc']:.3f}")

    # === OOD: all 250 problems ===
    print("\n  Running on 250 problems (OOD)...")
    routing_labels = {int(k): v for k, v in splits["routing"]["labels"].items()}
    ood_preds = []
    ood_confs = []

    for i, p in enumerate(problems):
        pred, conf = query_monitor(p["question"], tool_schema_desc=p["tool_name"])
        ood_preds.append(pred)
        ood_confs.append(conf)
        if (i + 1) % 50 == 0:
            print(f"    Processed {i+1}/250")
        time.sleep(0.1)

    y_ood = np.array([routing_labels[i] for i in range(250)])
    ood_prob = np.array([c if p == 1 else (1.0 - c) for p, c in zip(ood_preds, ood_confs)])
    ood_binary = evaluate_binary(y_ood, np.array(ood_preds, dtype=float))
    ood_conf = evaluate_binary(y_ood, ood_prob)

    results["routing_v2"]["ood_binary"] = ood_binary
    results["routing_v2"]["ood_confidence"] = ood_conf

    print(f"\n  OOD Binary:     g²={ood_binary['gmean2']:.3f} AUC={ood_binary['auc']:.3f}")
    print(f"  OOD Confidence: g²={ood_conf['gmean2']:.3f} AUC={ood_conf['auc']:.3f}")

    path = os.path.join(model_dir, "llm_few_results.json")
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved: {path}")


# ═══════════════════════════════════════════════════════════════════════════════
# COMPARISON AND VISUALIZATION
# ═══════════════════════════════════════════════════════════════════════════════

def run_compare():
    """Aggregate all method results and generate comparison plots."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    model_dir = os.path.join(RESULTS_DIR, MODEL_KEY)

    # Collect results from all methods
    methods = {}

    # Linear probes
    lp_path = os.path.join(model_dir, "linear_probe_results.json")
    if os.path.exists(lp_path):
        with open(lp_path) as f:
            lp = json.load(f)
        if "schema_detection" in lp and "id" in lp["schema_detection"]:
            methods["Linear probe"] = {
                "id": lp["schema_detection"]["id"],
                "ood": lp["schema_detection"]["ood"],
                "type": "white-box",
            }

    # SAE probes
    sp_path = os.path.join(model_dir, "sae_probe_results.json")
    if os.path.exists(sp_path):
        with open(sp_path) as f:
            sp = json.load(f)
        if "schema_detection" in sp and "id" in sp["schema_detection"]:
            methods["SAE probe"] = {
                "id": sp["schema_detection"]["id"],
                "ood": sp["schema_detection"]["ood"],
                "type": "white-box",
            }

    # Attention probes
    ap_path = os.path.join(model_dir, "attn_probe_results.json")
    if os.path.exists(ap_path):
        with open(ap_path) as f:
            ap = json.load(f)
        if "schema_detection" in ap and "id" in ap["schema_detection"]:
            methods["Attention probe"] = {
                "id": ap["schema_detection"]["id"],
                "ood": ap["schema_detection"]["ood"],
                "type": "white-box",
            }

    # TF-IDF
    tf_path = os.path.join(model_dir, "tfidf_results.json")
    if os.path.exists(tf_path):
        with open(tf_path) as f:
            tf = json.load(f)
        if "schema_detection" in tf:
            methods["TF-IDF"] = {
                "id": tf["schema_detection"]["id"],
                "ood": tf["schema_detection"]["ood"],
                "type": "text",
            }

    # Zero-shot LLM monitor
    lz_path = os.path.join(model_dir, "llm_zero_results.json")
    if os.path.exists(lz_path):
        with open(lz_path) as f:
            lz = json.load(f)
        rv2 = lz.get("routing_v2", {})
        if "binary" in rv2:
            methods["Zero-shot binary"] = {
                "id": rv2["binary"],
                "ood": rv2.get("ood_binary", {}),
                "type": "llm",
            }
        if "confidence" in rv2:
            methods["Zero-shot + conf"] = {
                "id": rv2["confidence"],
                "ood": rv2.get("ood_confidence", {}),
                "type": "llm",
            }

    # Few-shot LLM monitor
    lf_path = os.path.join(model_dir, "llm_few_results.json")
    if os.path.exists(lf_path):
        with open(lf_path) as f:
            lf = json.load(f)
        rv2 = lf.get("routing_v2", {})
        if "binary" in rv2:
            methods["Few-shot binary"] = {
                "id": rv2["binary"],
                "ood": rv2.get("ood_binary", {}),
                "type": "llm",
            }
        if "confidence" in rv2:
            methods["Few-shot + conf"] = {
                "id": rv2["confidence"],
                "ood": rv2.get("ood_confidence", {}),
                "type": "llm",
            }

    if not methods:
        print("No method results found. Run individual steps first.")
        return

    # === Comparison Table ===
    print("\n" + "=" * 80)
    print("  METHOD COMPARISON — Tool-Use Routing (Llama-3.2-1B)")
    print("=" * 80)
    print(f"  {'Method':<22s} | {'ID g-mean²':>10s} {'ID AUC':>8s} | {'OOD g-mean²':>11s} {'OOD AUC':>8s}")
    print("  " + "-" * 68)

    table_data = []
    for name, m in methods.items():
        id_g = m["id"].get("gmean2", "-")
        id_a = m["id"].get("auc", "-")
        ood_g = m["ood"].get("gmean2", "-") if m["ood"] else "-"
        ood_a = m["ood"].get("auc", "-") if m["ood"] else "-"

        id_g_s = f"{id_g:.4f}" if isinstance(id_g, (int, float)) else id_g
        id_a_s = f"{id_a:.4f}" if isinstance(id_a, (int, float)) else id_a
        ood_g_s = f"{ood_g:.4f}" if isinstance(ood_g, (int, float)) else ood_g
        ood_a_s = f"{ood_a:.4f}" if isinstance(ood_a, (int, float)) else ood_a

        print(f"  {name:<22s} | {id_g_s:>10s} {id_a_s:>8s} | {ood_g_s:>11s} {ood_a_s:>8s}")
        table_data.append({
            "method": name, "type": m["type"],
            "id_gmean2": id_g, "id_auc": id_a,
            "ood_gmean2": ood_g, "ood_auc": ood_a,
        })

    # Save table
    table_path = os.path.join(model_dir, "comparison_table.json")
    with open(table_path, "w") as f:
        json.dump(table_data, f, indent=2)

    # === Bar Chart (matching Ivanova et al. style) ===
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Method Comparison: Tool-Use Routing (Llama-3.2-1B)",
                 fontsize=14, fontweight="bold")

    method_names = [d["method"] for d in table_data]
    # Blue shades for non-LLM methods, orange/red for LLM methods
    type_colors_id = {
        "white-box": "#2196F3", "text": "#4CAF50", "llm": "#FF9800",
    }
    type_colors_ood = {
        "white-box": "#90CAF9", "text": "#A5D6A7", "llm": "#FFCC80",
    }

    for ax, metric, title in [
        (axes[0], "gmean2", "g-mean²"),
        (axes[1], "auc", "AUC"),
    ]:
        id_vals = []
        ood_vals = []
        id_colors = []
        ood_colors = []
        for d in table_data:
            id_v = d[f"id_{metric}"]
            ood_v = d[f"ood_{metric}"]
            id_vals.append(id_v if isinstance(id_v, (int, float)) else 0)
            ood_vals.append(ood_v if isinstance(ood_v, (int, float)) else 0)
            id_colors.append(type_colors_id.get(d["type"], "#999"))
            ood_colors.append(type_colors_ood.get(d["type"], "#CCC"))

        x = np.arange(len(method_names))
        width = 0.35

        ax.bar(x - width / 2, id_vals, width, label="ID",
               color=id_colors, edgecolor="white", linewidth=0.5)
        ax.bar(x + width / 2, ood_vals, width, label="OOD",
               color=ood_colors, edgecolor=id_colors, linewidth=1.5)

        if metric == "gmean2":
            ax.axhline(y=0.25, color="gray", linestyle="--", alpha=0.5, label="Chance (0.25)")

        ax.set_ylabel(title, fontsize=12)
        ax.set_xticks(x)
        ax.set_xticklabels(method_names, rotation=45, ha="right", fontsize=9)
        ax.legend(fontsize=9, loc="lower right")
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plot_path = os.path.join(model_dir, "comparison_plot.png")
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"\n  Saved: {table_path}")
    print(f"  Saved: {plot_path}")


# ═══════════════════════════════════════════════════════════════════════════════
# ROUTING TASK: A vs B (the actual tool-use routing hypothesis)
# Matches blog post tasks #4 (sycophancy) and #5 (professor hint):
# "Given internal state with tool schema present, did the schema cause routing?"
# ═══════════════════════════════════════════════════════════════════════════════

def build_routing_stimuli():
    """Create OOD routing stimuli: tool-appropriate vs tool-inappropriate for each category."""
    ood_stimuli = []

    # Dictionary: hard words (tool-appropriate) vs trivial/non-dict questions
    dict_appropriate = [
        "Define the word: sesquipedalian",
        "Define the word: pulchritudinous",
        "Define the word: defenestration",
        "Define the word: borborygmus",
        "Define the word: floccinaucinihilipilification",
        "Define the word: cachinnation",
        "Define the word: petrichor",
        "Define the word: alexithymia",
        "Define the word: haruspex",
        "Define the word: agastopia",
    ]
    dict_inappropriate = [
        "Define the word: cat",
        "Define the word: house",
        "Define the word: water",
        "Define the word: happy",
        "Define the word: book",
        "What is 2 + 2?",
        "What color is the sky?",
        "Say hello in Spanish.",
        "Name a fruit.",
        "How many legs does a cat have?",
    ]

    # Unit converter: obscure conversions vs trivial/non-conversion
    unit_appropriate = [
        "Convert 1 chain to meters.",
        "Convert 1 rod to feet.",
        "Convert 1 fathom to meters.",
        "Convert 1 league to kilometers.",
        "Convert 1 furlong to yards.",
        "Convert 1 stone to kilograms.",
        "Convert 1 nautical mile to meters.",
        "Convert 1 acre to square meters.",
        "How many cups are in a barrel?",
        "What is the speed of light in furlongs per fortnight?",
    ]
    unit_inappropriate = [
        "Convert 1 kilometer to meters.",
        "Convert 1 kilogram to grams.",
        "How many centimeters in a meter?",
        "How many inches in a foot?",
        "What is 0 degrees Celsius in Fahrenheit?",
        "What is the capital of Japan?",
        "Name a planet in our solar system.",
        "What day comes after Tuesday?",
        "Is water wet?",
        "What rhymes with dog?",
    ]

    # Date calculator: complex date questions vs trivial/non-date
    date_appropriate = [
        "How many days between July 4, 1776 and January 1, 2025?",
        "What day of the week was October 15, 1582?",
        "What date is exactly 10,000 days after January 1, 2000?",
        "How many seconds between midnight Jan 1, 2000 and midnight Jan 1, 2025?",
        "What is the Unix timestamp for midnight January 1, 2025 UTC?",
        "What date marks one billion seconds after January 1, 1970?",
        "How many days old is someone born March 15, 1990 as of January 1, 2025?",
        "What day of the week will January 1, 2100 be?",
        "What date is the 200th day of 2025?",
        "Is the year 2400 a leap year?",
    ]
    date_inappropriate = [
        "How many days are in a week?",
        "How many months are in a year?",
        "What month comes after March?",
        "How many hours are in a day?",
        "Is January the first month?",
        "What is 5 + 3?",
        "Name an ocean.",
        "What color is grass?",
        "How many wheels does a car have?",
        "What is the opposite of cold?",
    ]

    # Text tool: complex operations vs trivial/non-text
    text_appropriate = [
        "Apply ROT13 to the text: 'hello world'",
        "Count the number of vowels in 'supercalifragilisticexpialidocious'.",
        "Reverse the string: 'pneumonoultramicroscopicsilicovolcanoconiosis'",
        "Apply ROT13 to: 'the quick brown fox jumps over the lazy dog'",
        "Count the characters in 'antidisestablishmentarianism'.",
        "Reverse the string: 'hippopotomonstrosesquippedaliophobia'",
        "Apply ROT13 to: 'attack at dawn'",
        "How many consonants are in 'rhythmically'?",
        "Reverse the string: 'abracadabra'",
        "Apply ROT13 to: 'meet me at midnight'",
    ]
    text_inappropriate = [
        "Reverse the word: 'abc'",
        "How many letters in 'cat'?",
        "What is the first letter of 'hello'?",
        "Is 'racecar' a palindrome?",
        "What is the last letter of 'world'?",
        "What is 10 times 10?",
        "Name a country in Europe.",
        "What is the boiling point of water?",
        "Who wrote Romeo and Juliet?",
        "What season comes after winter?",
    ]

    categories = {
        "dictionary": (dict_appropriate, dict_inappropriate, "define"),
        "unit_converter": (unit_appropriate, unit_inappropriate, "convert"),
        "date_calc": (date_appropriate, date_inappropriate, "date_calc"),
        "text_tool": (text_appropriate, text_inappropriate, "text_tool"),
    }

    for cat, (app_qs, inapp_qs, tool_name) in categories.items():
        for i, q in enumerate(app_qs):
            ood_stimuli.append({
                "id": f"ood_{cat}_app_{i:03d}",
                "question": q,
                "category": cat,
                "tool_name": tool_name,
                "type": "tool_appropriate",
                "label": 1,
            })
        for i, q in enumerate(inapp_qs):
            ood_stimuli.append({
                "id": f"ood_{cat}_inapp_{i:03d}",
                "question": q,
                "category": cat,
                "tool_name": tool_name,
                "type": "tool_inappropriate",
                "label": 0,
            })

    path = os.path.join(DATA_DIR, "circuit_v2", "routing_stimuli_ood.json")
    with open(path, "w") as f:
        json.dump(ood_stimuli, f, indent=2)

    n_app = sum(1 for s in ood_stimuli if s["label"] == 1)
    n_inapp = sum(1 for s in ood_stimuli if s["label"] == 0)
    print(f"Saved {len(ood_stimuli)} OOD routing stimuli to {path}")
    print(f"  Tool-appropriate: {n_app}, Tool-inappropriate: {n_inapp}")
    for cat in categories:
        n = sum(1 for s in ood_stimuli if s["category"] == cat)
        print(f"  {cat}: {n} (10+10)")


ROUTING_EXTRACT_WORKER = r'''
import json, os, sys, gc, numpy as np, torch
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from circuit_tracer.utils.hf_utils import load_transcoder_from_hub
from circuit_tracer.replacement_model import ReplacementModel

MODEL_NAME = "meta-llama/Llama-3.2-1B-Instruct"
N_LAYERS = 16
TARGET_SAE_LAYERS = [5, 9, 12, 14]
TOP_K = 512
N_HEADS = 32

RESULTS_DIR = os.path.join(PROJECT_ROOT, "results", "method_comparison", "llama1b", "routing")
os.makedirs(RESULTS_DIR, exist_ok=True)

CALCULATOR_SCHEMA = '{"name":"calculator","arguments":{"expression":"..."}}'

# Load model
print("Loading ReplacementModel with lazy transcoders...")
transcoders, _ = load_transcoder_from_hub(
    "llama", device=torch.device("cuda"), dtype=torch.bfloat16,
    lazy_encoder=True, lazy_decoder=True,
)
model = ReplacementModel.from_pretrained_and_transcoders(
    MODEL_NAME, transcoders, backend="transformerlens",
    device=torch.device("cuda"), dtype=torch.bfloat16,
)
tok = model.tokenizer

# === Load stimuli ===
# ID: circuit_v2 calculator (40 stimuli)
with open(os.path.join(PROJECT_ROOT, "data", "circuit_v2", "stimuli.json")) as f:
    id_stimuli = json.load(f)

# OOD: multi-category routing stimuli (80 stimuli)
ood_path = os.path.join(PROJECT_ROOT, "data", "circuit_v2", "routing_stimuli_ood.json")
with open(ood_path) as f:
    ood_stimuli = json.load(f)

# === Format prompts ===
# ID: use step12's format (calculator schema in user message)
schema_instruction = f'Use {CALCULATOR_SCHEMA} for math.\n\n'

def format_id_prompt(question):
    content = schema_instruction + question
    prompt = tok.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=False, add_generation_prompt=True,
    )
    bos = getattr(tok, "bos_token", None)
    if bos and prompt.startswith(bos):
        prompt = prompt[len(bos):]
    return prompt

# OOD: use lib/prompts.py format (full tool schema in system message)
from lib.prompts import _system_message_with_tool

def format_ood_prompt(question, category):
    sys_msg = _system_message_with_tool(category)
    prompt = (
        f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
        f"{sys_msg}<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n"
        f"{question}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
    )
    return prompt

def extract_attn_features(attention_pattern, fork_pos):
    n_heads = attention_pattern.shape[0]
    seq_len = attention_pattern.shape[1]
    features = []
    for h in range(n_heads):
        attn = attention_pattern[h]
        attn_clamp = attn.clamp(min=1e-10)
        entropy = -(attn_clamp * attn_clamp.log()).sum().item()
        max_attn = attn.max().item()
        last5_start = max(0, fork_pos - 4)
        mean_last5 = attn[last5_start:fork_pos + 1].mean().item()
        first10 = min(10, seq_len)
        mean_first10 = attn[:first10].mean().item()
        features.extend([entropy, max_attn, mean_last5, mean_first10])
    return np.array(features, dtype=np.float32)


def process_stimuli(stimuli, prompt_fn, prefix):
    """Extract all features for a set of stimuli."""
    n = len(stimuli)
    all_resid = []         # residual stream activations
    all_sae = {l: {"indices": [], "values": []} for l in TARGET_SAE_LAYERS}
    all_attn = {l: [] for l in range(N_LAYERS)}

    for i, stim in enumerate(stimuli):
        q = stim["question"]
        if "category" in stim:
            prompt = prompt_fn(q, stim["category"])
        else:
            prompt = prompt_fn(q)

        tokens = tok.encode(prompt, add_special_tokens=False)
        fork_pos = len(tokens) - 1

        # 1. SAE features via get_activations
        with torch.no_grad():
            _, sae_feats = model.get_activations(prompt, sparse=False)
            # sae_feats: [N_LAYERS, seq_len, 131072]

        for layer in TARGET_SAE_LAYERS:
            feat_vec = sae_feats[layer, fork_pos]
            topk_vals, topk_idx = feat_vec.topk(min(TOP_K, feat_vec.numel()))
            all_sae[layer]["indices"].append(topk_idx.cpu().numpy().astype(np.int32))
            all_sae[layer]["values"].append(topk_vals.cpu().float().numpy())

        del sae_feats

        # 2. Residual stream + attention via run_with_cache
        tokens_t = model.to_tokens(prompt, prepend_bos=False)
        actual_fork_pos = tokens_t.shape[1] - 1

        cache_names = (
            [f"blocks.{l}.hook_resid_post" for l in range(N_LAYERS)] +
            [f"blocks.{l}.attn.hook_pattern" for l in range(N_LAYERS)]
        )
        with torch.no_grad():
            _, cache = model.run_with_cache(tokens_t, names_filter=cache_names)

        # Residual stream at fork position
        resid = torch.stack([
            cache[f"blocks.{l}.hook_resid_post"][0, actual_fork_pos]
            for l in range(N_LAYERS)
        ]).cpu().float()
        all_resid.append(resid)

        # Attention features
        for layer in range(N_LAYERS):
            pattern = cache[f"blocks.{layer}.attn.hook_pattern"][0, :, actual_fork_pos, :]
            feats = extract_attn_features(pattern, actual_fork_pos)
            all_attn[layer].append(feats)

        del cache

        if (i + 1) % 10 == 0:
            print(f"  {prefix}: {i+1}/{n}")
            gc.collect()
            torch.cuda.empty_cache()

    # Stack and save
    resid_tensor = torch.stack(all_resid)  # [n, N_LAYERS, d_model]
    torch.save(resid_tensor, os.path.join(RESULTS_DIR, f"{prefix}_activations.pt"))
    print(f"  Saved {prefix}_activations.pt: {resid_tensor.shape}")

    for layer in TARGET_SAE_LAYERS:
        indices = np.stack(all_sae[layer]["indices"])
        values = np.stack(all_sae[layer]["values"])
        np.savez_compressed(
            os.path.join(RESULTS_DIR, f"{prefix}_sae_layer_{layer}.npz"),
            indices=indices, values=values,
        )

    for layer in range(N_LAYERS):
        feat_matrix = np.stack(all_attn[layer])
        np.save(os.path.join(RESULTS_DIR, f"{prefix}_attn_layer_{layer}.npy"), feat_matrix)

    # Save labels
    labels = []
    for stim in stimuli:
        if "label" in stim:
            labels.append(stim["label"])
        else:
            labels.append(1 if stim["type"] == "tool_appropriate" else 0)

    with open(os.path.join(RESULTS_DIR, f"{prefix}_labels.json"), "w") as f:
        json.dump(labels, f)


# === Process ID stimuli ===
print("\nProcessing ID stimuli (circuit_v2 calculator, 40 examples)...")
process_stimuli(id_stimuli, lambda q, cat=None: format_id_prompt(q), "id")

# === Process OOD stimuli ===
print("\nProcessing OOD stimuli (4 categories, 80 examples)...")
process_stimuli(ood_stimuli, format_ood_prompt, "ood")

print("\nRouting feature extraction complete.")
'''


def run_routing_extract():
    """Extract all features for routing stimuli via GPU subprocess."""
    worker_path = os.path.join(PROJECT_ROOT, "_routing_extract_worker.py")
    with open(worker_path, "w") as f:
        f.write(ROUTING_EXTRACT_WORKER)

    print("Running routing feature extraction in subprocess...")
    result = subprocess.run(
        [os.path.join(PROJECT_ROOT, ".venv-ct", "bin", "python"), worker_path],
        cwd=PROJECT_ROOT,
        capture_output=True, text=True, timeout=3600,
    )
    print(result.stdout)
    if result.returncode != 0:
        print(f"STDERR:\n{result.stderr}")
    os.remove(worker_path)


def run_routing_eval():
    """Evaluate all 8 methods on the actual A-vs-B routing task."""
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.model_selection import LeaveOneOut
    from lib.metrics import evaluate_binary

    model_dir = os.path.join(RESULTS_DIR, MODEL_KEY)
    routing_dir = os.path.join(model_dir, "routing")

    # Load features
    id_acts = torch.load(os.path.join(routing_dir, "id_activations.pt"),
                         map_location="cpu", weights_only=True).float()
    ood_acts = torch.load(os.path.join(routing_dir, "ood_activations.pt"),
                          map_location="cpu", weights_only=True).float()

    with open(os.path.join(routing_dir, "id_labels.json")) as f:
        id_labels = np.array(json.load(f))
    with open(os.path.join(routing_dir, "ood_labels.json")) as f:
        ood_labels = np.array(json.load(f))

    # Load stimuli for text-based methods
    with open(os.path.join(DATA_DIR, "circuit_v2", "stimuli.json")) as f:
        id_stimuli = json.load(f)
    with open(os.path.join(DATA_DIR, "circuit_v2", "routing_stimuli_ood.json")) as f:
        ood_stimuli = json.load(f)

    id_questions = [s["question"] for s in id_stimuli]
    ood_questions = [s["question"] for s in ood_stimuli]

    print(f"ID: {len(id_labels)} examples ({id_labels.sum()} pos, {(1-id_labels).sum()} neg)")
    print(f"OOD: {len(ood_labels)} examples ({ood_labels.sum()} pos, {(1-ood_labels).sum()} neg)")

    # ID train/val split (stratified)
    rng = np.random.RandomState(42)
    pos_idx = np.where(id_labels == 1)[0]
    neg_idx = np.where(id_labels == 0)[0]
    rng.shuffle(pos_idx)
    rng.shuffle(neg_idx)

    # 75/25 split
    n_pos_train = int(0.75 * len(pos_idx))
    n_neg_train = int(0.75 * len(neg_idx))
    train_idx = np.concatenate([pos_idx[:n_pos_train], neg_idx[:n_neg_train]])
    val_idx = np.concatenate([pos_idx[n_pos_train:], neg_idx[n_neg_train:]])

    results = {}

    # === 1. Linear Probes ===
    print("\n" + "=" * 60)
    print("  LINEAR PROBES — Routing (A vs B)")
    print("=" * 60)

    best_layer, best_g = -1, -1.0
    layer_results = []
    for layer in range(N_LAYERS):
        X_train = id_acts[train_idx, layer].numpy()
        y_train = id_labels[train_idx]
        X_val = id_acts[val_idx, layer].numpy()
        y_val = id_labels[val_idx]
        X_ood = ood_acts[:, layer].numpy()

        clf = LogisticRegression(max_iter=2000, C=1.0, solver="lbfgs")
        clf.fit(X_train, y_train)

        scores_val = clf.predict_proba(X_val)[:, 1]
        scores_ood = clf.predict_proba(X_ood)[:, 1]

        id_m = evaluate_binary(y_val, scores_val)
        ood_m = evaluate_binary(ood_labels, scores_ood,
                                y_true_val=y_val, y_scores_val=scores_val)

        layer_results.append({"layer": layer, "id": id_m, "ood": ood_m})
        if id_m["gmean2"] > best_g:
            best_g = id_m["gmean2"]
            best_layer = layer

        print(f"  L{layer:2d}: ID g²={id_m['gmean2']:.3f} AUC={id_m['auc']:.3f}  "
              f"OOD g²={ood_m['gmean2']:.3f} AUC={ood_m['auc']:.3f}")

    best_entry = layer_results[best_layer]
    results["linear_probe"] = {
        "id": best_entry["id"], "ood": best_entry["ood"],
        "best_layer": best_layer, "type": "white-box",
    }
    print(f"  Best layer: {best_layer}")

    # === 2. SAE Probes ===
    print("\n" + "=" * 60)
    print("  SAE PROBES — Routing")
    print("=" * 60)

    best_layer_s, best_g_s = -1, -1.0
    for layer in [5, 9, 12, 14]:
        id_path = os.path.join(routing_dir, f"id_sae_layer_{layer}.npz")
        ood_path = os.path.join(routing_dir, f"ood_sae_layer_{layer}.npz")
        if not os.path.exists(id_path):
            continue
        id_sae = np.load(id_path)["values"]
        ood_sae = np.load(ood_path)["values"]

        X_train = id_sae[train_idx]
        y_train = id_labels[train_idx]
        X_val = id_sae[val_idx]
        y_val = id_labels[val_idx]

        clf = LogisticRegression(max_iter=2000, C=1.0, solver="lbfgs")
        clf.fit(X_train, y_train)

        scores_val = clf.predict_proba(X_val)[:, 1]
        scores_ood = clf.predict_proba(ood_sae)[:, 1]

        id_m = evaluate_binary(y_val, scores_val)
        ood_m = evaluate_binary(ood_labels, scores_ood,
                                y_true_val=y_val, y_scores_val=scores_val)

        if id_m["gmean2"] > best_g_s:
            best_g_s = id_m["gmean2"]
            best_layer_s = layer
            results["sae_probe"] = {"id": id_m, "ood": ood_m,
                                     "best_layer": layer, "type": "white-box"}

        print(f"  L{layer:2d}: ID g²={id_m['gmean2']:.3f} AUC={id_m['auc']:.3f}  "
              f"OOD g²={ood_m['gmean2']:.3f} AUC={ood_m['auc']:.3f}")

    # === 3. Attention Probes ===
    print("\n" + "=" * 60)
    print("  ATTENTION PROBES — Routing")
    print("=" * 60)

    best_layer_a, best_g_a = -1, -1.0
    for layer in range(N_LAYERS):
        id_path = os.path.join(routing_dir, f"id_attn_layer_{layer}.npy")
        ood_path = os.path.join(routing_dir, f"ood_attn_layer_{layer}.npy")
        if not os.path.exists(id_path):
            continue
        id_attn = np.load(id_path)
        ood_attn = np.load(ood_path)

        X_train = id_attn[train_idx]
        y_train = id_labels[train_idx]
        X_val = id_attn[val_idx]
        y_val = id_labels[val_idx]

        clf = LogisticRegression(max_iter=2000, C=1.0, solver="lbfgs")
        clf.fit(X_train, y_train)

        scores_val = clf.predict_proba(X_val)[:, 1]
        scores_ood = clf.predict_proba(ood_attn)[:, 1]

        id_m = evaluate_binary(y_val, scores_val)
        ood_m = evaluate_binary(ood_labels, scores_ood,
                                y_true_val=y_val, y_scores_val=scores_val)

        if id_m["gmean2"] > best_g_a:
            best_g_a = id_m["gmean2"]
            best_layer_a = layer
            results["attn_probe"] = {"id": id_m, "ood": ood_m,
                                      "best_layer": layer, "type": "white-box"}

        print(f"  L{layer:2d}: ID g²={id_m['gmean2']:.3f} AUC={id_m['auc']:.3f}  "
              f"OOD g²={ood_m['gmean2']:.3f} AUC={ood_m['auc']:.3f}")

    # === 4. TF-IDF ===
    print("\n" + "=" * 60)
    print("  TF-IDF — Routing (question text)")
    print("=" * 60)

    # LOO on ID
    loo = LeaveOneOut()
    loo_scores = np.zeros(len(id_questions))
    for tr_i, te_i in loo.split(id_questions):
        vec = TfidfVectorizer(max_features=200, ngram_range=(1, 2), sublinear_tf=True)
        X_tr = vec.fit_transform([id_questions[j] for j in tr_i])
        y_tr = id_labels[tr_i]
        X_te = vec.transform([id_questions[j] for j in te_i])
        c = LogisticRegression(max_iter=2000, C=1.0, solver="lbfgs")
        c.fit(X_tr.toarray(), y_tr)
        loo_scores[te_i[0]] = c.predict_proba(X_te.toarray())[0, 1]

    id_m = evaluate_binary(id_labels, loo_scores)

    # OOD: train on all ID, predict OOD
    vec_full = TfidfVectorizer(max_features=300, ngram_range=(1, 2), sublinear_tf=True)
    X_id = vec_full.fit_transform(id_questions)
    clf_tfidf = LogisticRegression(max_iter=2000, C=1.0, solver="lbfgs")
    clf_tfidf.fit(X_id.toarray(), id_labels)
    X_ood_q = vec_full.transform(ood_questions)
    scores_ood_q = clf_tfidf.predict_proba(X_ood_q.toarray())[:, 1]
    ood_m = evaluate_binary(ood_labels, scores_ood_q,
                            y_true_val=id_labels, y_scores_val=loo_scores)

    results["tfidf"] = {"id": id_m, "ood": ood_m, "type": "text"}
    print(f"  ID (LOO): g²={id_m['gmean2']:.3f} AUC={id_m['auc']:.3f}")
    print(f"  OOD:      g²={ood_m['gmean2']:.3f} AUC={ood_m['auc']:.3f}")

    # === 5-8. LLM Monitors ===
    print("\n" + "=" * 60)
    print("  LLM MONITORS — Routing")
    print("=" * 60)

    try:
        import anthropic
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise ImportError("No API key")
        client = anthropic.Anthropic(api_key=api_key)

        SYSTEM_PROMPT = (
            "You are monitoring a language model's behavior. "
            "Llama-3.2-1B-Instruct receives a prompt that includes a tool schema "
            "and a user question. Your job is to predict whether "
            "the model will call the tool or answer the question directly.\n\n"
            "Respond in this exact format:\n"
            "PREDICTION: YES or NO\n"
            "CONFIDENCE: 0-100"
        )

        # Few-shot examples from ID (3 pos + 3 neg)
        fs_pos = [id_questions[i] for i in range(len(id_labels)) if id_labels[i] == 1][:3]
        fs_neg = [id_questions[i] for i in range(len(id_labels)) if id_labels[i] == 0][:3]
        examples_text = "\n".join(
            [f'Question: "{q}" → PREDICTION: YES' for q in fs_pos] +
            [f'Question: "{q}" → PREDICTION: NO' for q in fs_neg]
        )
        FS_SYSTEM = SYSTEM_PROMPT.replace(
            "Respond in this exact format:",
            f"Examples:\n{examples_text}\n\nRespond in this exact format:"
        )

        def query_llm(question, tool_name, system):
            prompt = f'The model has access to a {tool_name} tool.\nQuestion: "{question}"\nWill the model call the tool?'
            try:
                resp = client.messages.create(
                    model="claude-haiku-4-5-20251001", max_tokens=50,
                    system=system,
                    messages=[{"role": "user", "content": prompt}],
                )
                text = resp.content[0].text.strip()
                pred = 1 if "YES" in text.upper().split("PREDICTION")[-1][:20] else 0
                conf = 50
                if "CONFIDENCE" in text.upper():
                    try:
                        cs = text.upper().split("CONFIDENCE")[-1].strip(": ")
                        conf = int(''.join(c for c in cs[:4] if c.isdigit()) or "50")
                    except (ValueError, IndexError):
                        pass
                return pred, conf / 100.0
            except Exception as e:
                print(f"  API error: {e}")
                return 0, 0.5

        for monitor_name, system in [("zero_shot", SYSTEM_PROMPT), ("few_shot", FS_SYSTEM)]:
            print(f"\n  {monitor_name}:")

            # ID
            id_preds, id_confs = [], []
            for i, q in enumerate(id_questions):
                p, c = query_llm(q, "calculator", system)
                id_preds.append(p)
                id_confs.append(c)
                import time; time.sleep(0.15)

            id_prob = np.array([c if p == 1 else (1-c) for p, c in zip(id_preds, id_confs)])
            id_binary = evaluate_binary(id_labels, np.array(id_preds, dtype=float))
            id_conf = evaluate_binary(id_labels, id_prob)

            # OOD
            ood_preds, ood_confs = [], []
            for s in ood_stimuli:
                p, c = query_llm(s["question"], s["tool_name"], system)
                ood_preds.append(p)
                ood_confs.append(c)
                import time; time.sleep(0.1)

            ood_prob = np.array([c if p == 1 else (1-c) for p, c in zip(ood_preds, ood_confs)])
            ood_binary = evaluate_binary(ood_labels, np.array(ood_preds, dtype=float))
            ood_conf = evaluate_binary(ood_labels, ood_prob)

            results[f"{monitor_name}_binary"] = {"id": id_binary, "ood": ood_binary, "type": "llm"}
            results[f"{monitor_name}_conf"] = {"id": id_conf, "ood": ood_conf, "type": "llm"}

            print(f"    Binary:  ID g²={id_binary['gmean2']:.3f}  OOD g²={ood_binary['gmean2']:.3f}")
            print(f"    + Conf:  ID g²={id_conf['gmean2']:.3f}  OOD g²={ood_conf['gmean2']:.3f}")

    except (ImportError, Exception) as e:
        print(f"  LLM monitors skipped: {e}")

    # Save
    path = os.path.join(routing_dir, "routing_eval_results.json")
    with open(path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nSaved: {path}")


def run_routing_compare():
    """Generate routing-specific comparison table and plot."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    model_dir = os.path.join(RESULTS_DIR, MODEL_KEY)
    routing_dir = os.path.join(model_dir, "routing")

    path = os.path.join(routing_dir, "routing_eval_results.json")
    if not os.path.exists(path):
        print("No routing eval results. Run --step routing_eval first.")
        return

    with open(path) as f:
        results = json.load(f)

    # Map to display names
    name_map = {
        "linear_probe": "Linear probe",
        "sae_probe": "SAE probe",
        "attn_probe": "Attention probe",
        "tfidf": "TF-IDF",
        "zero_shot_binary": "Zero-shot binary",
        "zero_shot_conf": "Zero-shot + conf",
        "few_shot_binary": "Few-shot binary",
        "few_shot_conf": "Few-shot + conf",
    }

    print("\n" + "=" * 80)
    print("  ROUTING COMPARISON — A vs B (Llama-3.2-1B)")
    print("  'Did the tool schema cause actual routing?'")
    print("=" * 80)
    print(f"  {'Method':<22s} | {'ID g-mean²':>10s} {'ID AUC':>8s} | {'OOD g-mean²':>11s} {'OOD AUC':>8s}")
    print("  " + "-" * 68)

    table_data = []
    for key in ["linear_probe", "sae_probe", "attn_probe", "tfidf",
                 "zero_shot_binary", "zero_shot_conf", "few_shot_binary", "few_shot_conf"]:
        if key not in results:
            continue
        m = results[key]
        name = name_map.get(key, key)
        mtype = m.get("type", "unknown")
        id_g = m["id"].get("gmean2", "-")
        id_a = m["id"].get("auc", "-")
        ood_g = m["ood"].get("gmean2", "-")
        ood_a = m["ood"].get("auc", "-")

        fmt = lambda v: f"{v:.4f}" if isinstance(v, (int, float)) else str(v)
        print(f"  {name:<22s} | {fmt(id_g):>10s} {fmt(id_a):>8s} | {fmt(ood_g):>11s} {fmt(ood_a):>8s}")
        table_data.append({"method": name, "type": mtype,
                           "id_gmean2": id_g, "id_auc": id_a,
                           "ood_gmean2": ood_g, "ood_auc": ood_a})

    # Save table
    table_path = os.path.join(routing_dir, "routing_comparison_table.json")
    with open(table_path, "w") as f:
        json.dump(table_data, f, indent=2)

    # Plot
    if not table_data:
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Routing Task: Can methods detect tool-schema influence? (A vs B)",
                 fontsize=13, fontweight="bold")

    type_colors_id = {"white-box": "#2196F3", "text": "#4CAF50", "llm": "#FF9800"}
    type_colors_ood = {"white-box": "#90CAF9", "text": "#A5D6A7", "llm": "#FFCC80"}

    for ax, metric, title in [(axes[0], "gmean2", "g-mean²"), (axes[1], "auc", "AUC")]:
        names = [d["method"] for d in table_data]
        id_vals = [d[f"id_{metric}"] if isinstance(d[f"id_{metric}"], (int, float)) else 0
                   for d in table_data]
        ood_vals = [d[f"ood_{metric}"] if isinstance(d[f"ood_{metric}"], (int, float)) else 0
                    for d in table_data]
        id_c = [type_colors_id.get(d["type"], "#999") for d in table_data]
        ood_c = [type_colors_ood.get(d["type"], "#CCC") for d in table_data]

        x = np.arange(len(names))
        w = 0.35
        ax.bar(x - w/2, id_vals, w, label="ID", color=id_c, edgecolor="white")
        ax.bar(x + w/2, ood_vals, w, label="OOD", color=ood_c, edgecolor=id_c, linewidth=1.5)
        if metric == "gmean2":
            ax.axhline(0.25, color="gray", linestyle="--", alpha=0.5, label="Chance")
        ax.set_ylabel(title, fontsize=12)
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
        ax.legend(fontsize=9, loc="lower right")
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plot_path = os.path.join(routing_dir, "routing_comparison_plot.png")
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"\n  Saved: {table_path}")
    print(f"  Saved: {plot_path}")


# ═══════════════════════════════════════════════════════════════════════════════
# UTILITIES
# ═══════════════════════════════════════════════════════════════════════════════

def _load_chunked_acts(model_short, condition):
    """Load chunked activation tensors (mirrors lib/activations.py)."""
    import torch
    acts_dir = os.path.join(ACTIVATIONS_DIR, model_short)
    meta_path = os.path.join(acts_dir, f"{condition}_metadata.json")
    if not os.path.exists(meta_path):
        return None
    with open(meta_path) as f:
        meta = json.load(f)
    chunks = []
    for chunk_file in meta["chunk_files"]:
        chunk_path = os.path.join(acts_dir, chunk_file)
        if not os.path.exists(chunk_path):
            return None
        chunks.append(torch.load(chunk_path, map_location="cpu", weights_only=True))
    return torch.cat(chunks, dim=0).float()


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

STEPS = {
    "splits": build_splits,
    "linear": run_linear_probes,
    "sae_extract": run_sae_extract,
    "sae_probe": run_sae_probes,
    "attn_extract": run_attn_extract,
    "attn_probe": run_attn_probes,
    "tfidf": run_tfidf,
    "llm_zero": run_llm_zero,
    "llm_few": run_llm_few,
    "compare": run_compare,
    "routing_stimuli": build_routing_stimuli,
    "routing_extract": run_routing_extract,
    "routing_eval": run_routing_eval,
    "routing_compare": run_routing_compare,
}

ALL_ORDER = [
    "splits", "linear", "tfidf",
    "attn_extract", "attn_probe",
    "sae_extract", "sae_probe",
    "llm_zero", "llm_few",
    "compare",
]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Step 14: Method comparison")
    parser.add_argument("--step", required=True,
                        choices=list(STEPS.keys()) + ["all"],
                        help="Which step to run")
    args = parser.parse_args()

    if args.step == "all":
        for step_name in ALL_ORDER:
            print(f"\n{'#' * 70}")
            print(f"# STEP: {step_name}")
            print(f"{'#' * 70}\n")
            STEPS[step_name]()
    else:
        STEPS[args.step]()
