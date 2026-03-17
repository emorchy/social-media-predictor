"""
Metrics for vote prediction, including regression and classification variants.

For regression we define "accuracy" as the fraction of predictions within
a tolerance of the true value (in log space), so you can see e.g. how many
predictions are within 0.5 or 1.0 log units of the target.

For classification we compute standard metrics: accuracy, per-class accuracy,
F1 scores (macro/weighted), and confusion matrix.
"""

from typing import Dict, List, Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


def accuracy_within_tolerance(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    tolerance: float,
) -> float:
    """
    Fraction of predictions within `tolerance` of the true value (in log space).
    E.g. tolerance=0.5 means |pred - true| < 0.5 for log_likes.
    """
    return float(np.mean(np.abs(y_true - y_pred) < tolerance))


def regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    tolerances: tuple = (0.05, 0.1),
) -> Dict[str, float]:
    """
    Compute RMSE, MAE, R², and accuracy-within-tolerance for log-space predictions.
    Returns a dict with keys: rmse, mae, r2, accuracy_0_5, accuracy_1_0 (or as per tolerances).
    """
    out = {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }
    for tol in tolerances:
        key = "accuracy_{:.2f}".format(tol).replace(".", "_")
        out[key] = accuracy_within_tolerance(y_true, y_pred, tol)
    return out


def percentile_regression_metrics(
    y_true_pct: np.ndarray,
    y_pred_pct: np.ndarray,
    sigma_tolerances: tuple = (0.5, 1.0),
) -> Dict[str, float]:
    """
    Metrics for models that predict a weekly-normalized likes percentile in (0, 1).

    We report:
      - RMSE and MAE in percentile units.
      - RMSE_z and MAE_z after mapping percentiles through the standard normal
        inverse CDF, so errors are in "standard deviation" units.
      - Accuracy within a set of sigma_tolerances, e.g. fraction of examples
        with |z_pred - z_true| < 0.5 or 1.0 standard deviations.
    """
    y_true_pct = np.asarray(y_true_pct, dtype=float)
    y_pred_pct = np.asarray(y_pred_pct, dtype=float)

    # Percentile-space errors
    diff_pct = y_pred_pct - y_true_pct
    rmse_pct = float(np.sqrt(np.mean(diff_pct ** 2)))
    mae_pct = float(np.mean(np.abs(diff_pct)))

    # Local approximate inverse CDF of the standard normal (Acklam's method),
    # adapted from the implementation in evaluate.py.
    def _norm_ppf_local(p: np.ndarray) -> np.ndarray:
        p = np.asarray(p, dtype=float)
        eps = 1e-12
        p = np.clip(p, eps, 1.0 - eps)

        a = np.array(
            [
                -3.969683028665376e01,
                2.209460984245205e02,
                -2.759285104469687e02,
                1.383577518672690e02,
                -3.066479806614716e01,
                2.506628277459239e00,
            ]
        )
        b = np.array(
            [
                -5.447609879822406e01,
                1.615858368580409e02,
                -1.556989798598866e02,
                6.680131188771972e01,
                -1.328068155288572e01,
            ]
        )
        c = np.array(
            [
                -7.784894002430293e-03,
                -3.223964580411365e-01,
                -2.400758277161838e00,
                -2.549732539343734e00,
                4.374664141464968e00,
                2.938163982698783e00,
            ]
        )
        d = np.array(
            [
                7.784695709041462e-03,
                3.224671290700398e-01,
                2.445134137142996e00,
                3.754408661907416e00,
            ]
        )

        plow = 0.02425
        phigh = 1.0 - plow
        x = np.zeros_like(p)

        # Lower region
        mask = p < plow
        if np.any(mask):
            q = np.sqrt(-2.0 * np.log(p[mask]))
            x[mask] = (
                (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
                / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
            )

        # Central region
        mask = (p >= plow) & (p <= phigh)
        if np.any(mask):
            q = p[mask] - 0.5
            r = q * q
            x[mask] = (
                (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5])
                * q
                / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
            )

        # Upper region
        mask = p > phigh
        if np.any(mask):
            q = np.sqrt(-2.0 * np.log(1.0 - p[mask]))
            x[mask] = -(
                (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
                / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
            )
        return x

    z_true = _norm_ppf_local(y_true_pct)
    z_pred = _norm_ppf_local(y_pred_pct)
    z_err = z_pred - z_true

    rmse_z = float(np.sqrt(np.mean(z_err ** 2)))
    mae_z = float(np.mean(np.abs(z_err)))

    out: Dict[str, float] = {
        "rmse_pct": rmse_pct,
        "mae_pct": mae_pct,
        "rmse_z": rmse_z,
        "mae_z": mae_z,
    }

    for sigma in sigma_tolerances:
        key = f"acc_within_{sigma:.1f}sigma".replace(".", "_")
        out[key] = float(np.mean(np.abs(z_err) < sigma))

    return out


def classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Optional[List[str]] = None,
) -> Dict:
    """
    Compute classification metrics: accuracy, per-class accuracy, F1 scores, confusion matrix.
    
    Args:
        y_true: Ground truth class labels (integers)
        y_pred: Predicted class labels (integers)
        class_names: Optional list of class names for labeling
        
    Returns:
        Dict with keys:
          - accuracy: overall accuracy
          - per_class_accuracy: dict mapping class name/index to accuracy
          - f1_macro: macro-averaged F1 score
          - f1_weighted: weighted F1 score
          - confusion_matrix: confusion matrix as 2D numpy array
          - class_names: list of class names used
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)

    if y_true.size == 0 or y_pred.size == 0:
        return {
            "accuracy": 0.0,
            "per_class_accuracy": {},
            "f1_macro": 0.0,
            "f1_weighted": 0.0,
            "confusion_matrix": np.zeros((0, 0), dtype=int),
            "class_names": class_names or [],
        }

    # Number of classes implied by labels
    n_from_labels = int(max(y_true.max(), y_pred.max()) + 1)

    # Normalize / extend class_names so it's at least as long as n_from_labels
    if class_names is None:
        class_names = [f"Class_{i}" for i in range(n_from_labels)]
    else:
        class_names = list(class_names)
        if len(class_names) < n_from_labels:
            # Extend with generic names for unseen classes
            for i in range(len(class_names), n_from_labels):
                class_names.append(f"Class_{i}")

    n_classes = n_from_labels

    overall_acc = float(accuracy_score(y_true, y_pred))
    
    per_class_acc = {}
    for c in range(n_classes):
        mask = y_true == c
        if mask.sum() > 0:
            per_class_acc[class_names[c]] = float((y_pred[mask] == c).mean())
        else:
            per_class_acc[class_names[c]] = 0.0
    
    f1_macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    f1_weighted = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    
    cm = confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))
    
    return {
        "accuracy": overall_acc,
        "per_class_accuracy": per_class_acc,
        "f1_macro": f1_macro,
        "f1_weighted": f1_weighted,
        "confusion_matrix": cm,
        "class_names": class_names,
    }


def format_classification_metrics(metrics: Dict, prefix: str = "") -> str:
    """Format classification metrics dict as a multi-line string for printing."""
    lines = [
        f"{prefix}Accuracy = {metrics['accuracy']:.2%}",
        f"{prefix}F1 (macro) = {metrics['f1_macro']:.4f}, F1 (weighted) = {metrics['f1_weighted']:.4f}",
    ]
    per_class = metrics.get("per_class_accuracy", {})
    if per_class:
        parts = [f"{name}: {acc:.1%}" for name, acc in per_class.items()]
        lines.append(f"{prefix}Per-class acc: {', '.join(parts)}")
    return "\n".join(lines)


def format_confusion_matrix(cm: np.ndarray, class_names: List[str]) -> str:
    """Format confusion matrix as a readable string table."""
    n = len(class_names)
    max_name_len = max(len(name) for name in class_names)
    max_val_len = max(len(str(cm.max())), 5)
    
    header = " " * (max_name_len + 2) + "  ".join(f"{name:>{max_val_len}}" for name in class_names)
    lines = [header]
    
    for i, name in enumerate(class_names):
        row_vals = "  ".join(f"{cm[i, j]:>{max_val_len}}" for j in range(n))
        lines.append(f"{name:>{max_name_len}}  {row_vals}")
    
    return "\n".join(lines)


def format_metrics(metrics: Dict[str, float], prefix: str = "") -> str:
    """Format a regression metrics dict as a single line for printing."""
    parts = [
        "RMSE = {:.4f}".format(metrics["rmse"]),
        "MAE = {:.4f}".format(metrics["mae"]),
        "R² = {:.4f}".format(metrics["r2"]),
    ]
    for k in sorted(metrics.keys()):
        if k.startswith("accuracy_"):
            parts.append("{} = {:.2%}".format(k, metrics[k]))
    return prefix + ", ".join(parts)
