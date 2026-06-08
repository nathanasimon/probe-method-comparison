"""Model loading and lifecycle management."""

import torch
import gc
from transformer_lens import HookedTransformer
from .config import MODEL_REGISTRY, DEVICE


def load_model(short_name):
    """Load a model from the registry."""
    cfg = MODEL_REGISTRY[short_name]
    print(f"Loading {cfg['name']}...")
    model = HookedTransformer.from_pretrained(
        cfg["name"],
        device=DEVICE,
        dtype=cfg["dtype"],
    )
    model.eval()
    n_layers = model.cfg.n_layers
    d_model = model.cfg.d_model
    n_heads = model.cfg.n_heads
    print(f"  Loaded: {n_layers} layers, d_model={d_model}, n_heads={n_heads}")
    return model


def unload_model(model):
    """Free GPU memory."""
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print("  Model unloaded, GPU memory freed.")


class ModelContext:
    """Context manager for safe model loading/unloading."""

    def __init__(self, short_name):
        self.short_name = short_name
        self.model = None

    def __enter__(self):
        self.model = load_model(self.short_name)
        return self.model

    def __exit__(self, *args):
        if self.model is not None:
            unload_model(self.model)
            self.model = None
