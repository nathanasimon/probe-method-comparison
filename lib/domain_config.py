"""Central configuration for domain knowledge circuit experiment."""

import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results", "domain_experiment")
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "domain_experiment")

MODEL_CONFIGS = {
    "llama_1b": {
        "model_name": "meta-llama/Llama-3.2-1B-Instruct",
        "transcoder_set": "mntss/transcoder-Llama-3.2-1B",
        "n_layers": 16,
        "d_model": 2048,
        "n_heads": 32,
        "batch_size": 32,
        "max_feature_nodes": 4096,
        "strip_bos": True,
        "env_vars": {},
    },
    "gemma3_1b": {
        "model_name": "google/gemma-3-1b-it",
        "transcoder_set": "mwhanna/gemma-scope-2-1b-it/transcoder_all/width_16k_l0_big",
        "n_layers": 26,
        "d_model": 1152,
        "n_heads": 4,
        "batch_size": 32,
        "max_feature_nodes": 4096,
        "strip_bos": False,  # CRITICAL: Gemma-3 needs BOS, stripping caused 40/40 failures
        "env_vars": {},
    },
    "qwen3_1.7b": {
        "model_name": "Qwen/Qwen3-1.7B",
        "transcoder_set": "mwhanna/qwen3-1.7b-transcoders-lowl0",
        "n_layers": 28,
        "d_model": 2048,
        "n_heads": 16,
        "batch_size": 4,
        "max_feature_nodes": 2048,
        "strip_bos": True,
        "env_vars": {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},
    },
}

# Process fastest model first for early results
MODEL_ORDER = ["llama_1b", "gemma3_1b", "qwen3_1.7b"]

DOMAINS = {
    "math": {
        "mmlu_subsets": ["high_school_mathematics", "abstract_algebra"],
        "label": "Mathematics",
    },
    "physics": {
        "mmlu_subsets": ["high_school_physics", "college_physics"],
        "label": "Physics",
    },
    "biology": {
        "mmlu_subsets": ["high_school_biology", "college_biology"],
        "label": "Biology",
    },
    "chemistry": {
        "mmlu_subsets": ["high_school_chemistry", "college_chemistry"],
        "label": "Chemistry",
    },
    "computer_science": {
        "mmlu_subsets": ["high_school_computer_science", "college_computer_science"],
        "label": "Computer Science",
    },
    "history": {
        "mmlu_subsets": ["high_school_world_history", "high_school_us_history"],
        "label": "History",
    },
}

DOMAIN_ORDER = list(DOMAINS.keys())


def get_model_dir(model_key):
    d = os.path.join(RESULTS_DIR, model_key)
    os.makedirs(d, exist_ok=True)
    return d
