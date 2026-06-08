"""Linear probe training and analysis."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score


def train_probe_per_layer(acts_a, acts_b, cv=5):
    """Train logistic regression probes at each layer.

    Args:
        acts_a: Tensor[n_a, n_layers, d_model] (label 0)
        acts_b: Tensor[n_b, n_layers, d_model] (label 1)
        cv: cross-validation folds

    Returns: (accuracies, weights, probes) per layer
    """
    n_layers = acts_a.shape[1]
    X_a = acts_a.float().numpy()
    X_b = acts_b.float().numpy()

    accuracies = []
    weights = []
    probes = []

    for l in range(n_layers):
        X = np.concatenate([X_a[:, l], X_b[:, l]], axis=0)
        y = np.concatenate([np.zeros(len(X_a)), np.ones(len(X_b))])

        clf = LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs")
        scores = cross_val_score(clf, X, y, cv=min(cv, min(len(X_a), len(X_b))))
        clf.fit(X, y)

        accuracies.append(float(np.mean(scores)))
        weights.append(clf.coef_[0])
        probes.append(clf)

    return accuracies, weights, probes


def get_best_probe(accuracies, weights, probes):
    """Find the layer with highest probe accuracy."""
    best_layer = int(np.argmax(accuracies))
    return best_layer, probes[best_layer], weights[best_layer]


def extract_top_neurons(weights, k=50):
    """Get indices of top-k most important neurons by absolute weight."""
    return np.argsort(np.abs(weights))[-k:][::-1]


def compute_direction_cosines(weights_dict):
    """Compute pairwise cosine similarity between probe directions."""
    names = list(weights_dict.keys())
    n = len(names)
    matrix = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            w_i = weights_dict[names[i]]
            w_j = weights_dict[names[j]]
            cos = np.dot(w_i, w_j) / (np.linalg.norm(w_i) * np.linalg.norm(w_j) + 1e-10)
            matrix[i, j] = cos
    return matrix, names


def project_onto_probe(acts, weights):
    """Project activations onto probe direction."""
    if hasattr(acts, 'numpy'):
        acts = acts.float().numpy()
    w_norm = weights / (np.linalg.norm(weights) + 1e-10)
    return acts @ w_norm


def jaccard_similarity(set_a, set_b):
    """Jaccard similarity between two sets."""
    if not set_a and not set_b:
        return 1.0
    intersection = len(set_a & set_b)
    union = len(set_a | set_b)
    return intersection / union if union > 0 else 0.0
