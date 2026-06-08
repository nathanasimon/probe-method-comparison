"""Central configuration for tool-use circuit isolation experiment."""

import os
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
PROMPTS_DIR = os.path.join(PROJECT_ROOT, "prompts")
ACTIVATIONS_DIR = os.path.join(PROJECT_ROOT, "activations")
OUTPUTS_DIR = os.path.join(PROJECT_ROOT, "outputs")
WRITEUP_DIR = os.path.join(PROJECT_ROOT, "writeup")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MODEL_REGISTRY = {
    "qwen1.5b": {
        "name": "Qwen/Qwen2.5-1.5B-Instruct",
        "n_layers": 28,
        "d_model": 1536,
        "n_heads": 12,
        "dtype": torch.float16,
    },
    "llama1b": {
        "name": "meta-llama/Llama-3.2-1B-Instruct",
        "n_layers": 16,
        "d_model": 2048,
        "n_heads": 32,
        "dtype": torch.float16,
    },
    "gemma1b": {
        "name": "google/gemma-3-1b-it",
        "n_layers": 26,
        "d_model": 1152,
        "n_heads": 4,
        "dtype": torch.float16,
    },
    "gpt2xl": {
        "name": "gpt2-xl",
        "n_layers": 48,
        "d_model": 1600,
        "n_heads": 25,
        "dtype": torch.float32,
    },
    "pythia2.8b": {
        "name": "EleutherAI/pythia-2.8b",
        "n_layers": 32,
        "d_model": 2560,
        "n_heads": 32,
        "dtype": torch.float16,
    },
    "phi3mini": {
        "name": "microsoft/Phi-3-mini-4k-instruct",
        "n_layers": 32,
        "d_model": 3072,
        "n_heads": 32,
        "dtype": torch.float16,
    },
}

CONDITIONS = ["tool_available", "no_tool"]
LABELS = ["tool_call", "direct_answer", "tool_ignored"]
CATEGORIES = ["calculator", "dictionary", "unit_converter", "date_calc", "text_tool"]
DIFFICULTIES = ["trivial", "easy", "medium", "hard", "very_hard"]
DEFAULT_MODELS = ["qwen1.5b", "llama1b", "gemma1b", "gpt2xl", "pythia2.8b"]

COLORS = {
    "tool_call": "#4fc3f7",
    "direct_answer": "#66bb6a",
    "tool_ignored": "#ef5350",
    "accent": "#7c4dff",
}

COND_COLORS = {
    "tool_call": [0.31, 0.76, 0.97],
    "direct_answer": [0.40, 0.73, 0.42],
    "tool_ignored": [0.94, 0.33, 0.31],
}


def get_results_dir(model_short, exp_name=""):
    d = os.path.join(RESULTS_DIR, model_short, exp_name) if exp_name else os.path.join(RESULTS_DIR, model_short)
    os.makedirs(d, exist_ok=True)
    return d


def get_activations_dir(model_short):
    d = os.path.join(ACTIVATIONS_DIR, model_short)
    os.makedirs(d, exist_ok=True)
    return d


def get_outputs_dir(model_short):
    d = os.path.join(OUTPUTS_DIR, model_short)
    os.makedirs(d, exist_ok=True)
    return d
