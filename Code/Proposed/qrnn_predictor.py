from typing import Dict, Tuple
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from Main.hahoa_optimizer import optimize_with_hahoa


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=1, keepdims=True)


def _qrnn_forward(
    X: np.ndarray,
    weights: np.ndarray,
    num_classes: int = 4,
) -> np.ndarray:
    """
    Quasi-Recurrent Neural Network (QRNN) forward pass:
      1) Parallel filter/gate linear projections across input channels
      2) Lightweight fo-pooling (forget-gate recurrent pooling) along sample sequence
      3) Class probability output
    """
    n_samples, n_features = X.shape
    hidden_dim = 16

    idx = 0
    W_z = weights[idx: idx + n_features * hidden_dim].reshape(n_features, hidden_dim)
    idx += n_features * hidden_dim
    W_f = weights[idx: idx + n_features * hidden_dim].reshape(n_features, hidden_dim)
    idx += n_features * hidden_dim
    W_o = weights[idx: idx + n_features * hidden_dim].reshape(n_features, hidden_dim)
    idx += n_features * hidden_dim
    W_cls = weights[idx: idx + hidden_dim * num_classes].reshape(hidden_dim, num_classes)
    idx += hidden_dim * num_classes
    b_cls = weights[idx: idx + num_classes]

    # Parallel convolution/projection step
    Z = np.tanh(X @ W_z)
    F_gate = 1.0 / (1.0 + np.exp(-np.clip(X @ W_f, -20.0, 20.0)))
    O_gate = 1.0 / (1.0 + np.exp(-np.clip(X @ W_o, -20.0, 20.0)))

    # Recurrent pooling step (fo-pooling)
    H = np.zeros((n_samples, hidden_dim), dtype=np.float64)
    prev_c = np.zeros(hidden_dim, dtype=np.float64)
    for t in range(n_samples):
        c_t = F_gate[t] * prev_c + (1.0 - F_gate[t]) * Z[t]
        H[t] = O_gate[t] * c_t
        prev_c = c_t

    logits = H @ W_cls + b_cls
    return _softmax(logits)


def train_qrnn_with_hahoa(
    X_train: np.ndarray,
    y_train: np.ndarray,
    num_classes: int = 4,
    pop_size: int = 10,
    max_iter: int = 12,
    seed: int = 42,
) -> Tuple[np.ndarray, float]:
    """Optimizes QRNN parameters using HaHOA minimizing cross-entropy loss."""
    n_features = X_train.shape[1]
    hidden_dim = 16
    total_params = (
        3 * n_features * hidden_dim
        + hidden_dim * num_classes
        + num_classes
    )

    # Subsample training rows during metaheuristic search for fast iteration
    sub_n = min(len(X_train), 800)
    X_sub = X_train[:sub_n]
    y_sub = y_train[:sub_n]

    def loss_fn(w: np.ndarray) -> float:
        probs = _qrnn_forward(X_sub, w, num_classes=num_classes)
        clipped = np.clip(probs[np.arange(sub_n), y_sub], 1e-12, 1.0)
        ce_loss = float(-np.mean(np.log(clipped)))
        l2_reg = 1e-4 * float(np.mean(w ** 2))
        return ce_loss + l2_reg

    best_weights, best_loss = optimize_with_hahoa(
        objective_fn=loss_fn,
        dim=total_params,
        bounds=(-1.5, 1.5),
        pop_size=pop_size,
        max_iter=max_iter,
        seed=seed,
    )
    return best_weights, best_loss


def predict_qrnn(
    X: np.ndarray,
    weights: np.ndarray,
    num_classes: int = 4,
) -> Tuple[np.ndarray, np.ndarray]:
    """Returns predicted class indices and probability distribution."""
    probs = _qrnn_forward(X, weights, num_classes=num_classes)
    preds = np.argmax(probs, axis=1)
    return preds, probs


def evaluate_network_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, float]:
    """
    Calculates Accuracy, macro True Positive Rate (TPR),
    macro True Negative Rate (TNR), and macro F1-Score.
    """
    acc = float(accuracy_score(y_true, y_pred))
    f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    labels = np.unique(np.concatenate([y_true, y_pred]))
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    tpr_list = []
    tnr_list = []
    total = np.sum(cm)

    for i in range(len(labels)):
        tp = float(cm[i, i])
        fn = float(np.sum(cm[i, :]) - tp)
        fp = float(np.sum(cm[:, i]) - tp)
        tn = float(total - tp - fn - fp)

        tpr_i = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        tnr_i = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        tpr_list.append(tpr_i)
        tnr_list.append(tnr_i)

    return {
        "Accuracy": acc,
        "TPR": float(np.mean(tpr_list)),
        "TNR": float(np.mean(tnr_list)),
        "F1-Score": f1,
    }