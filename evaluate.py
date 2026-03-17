#!/usr/bin/env python3
"""
Evaluation and interpretability helpers for the MLP vote predictor.

Loads the best saved model, evaluates on the test set using the normalized
weekly percentile target (RMSE, MAE, R²), converts predictions back to raw
likes using per-week log(1+likes) statistics to report MAE on raw likes, and
prints the top test posts with the highest absolute error for qualitative
error analysis.
"""

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error

try:
    from predictor.model import BERTPipeline, get_device, get_model_class_for_checkpoint
    from predictor.metrics import (
        regression_metrics,
        percentile_regression_metrics,
        classification_metrics,
        format_classification_metrics,
        format_confusion_matrix,
    )
    from predictor.data_prep import CLASS_LABELS, DEFAULT_CLASS_BOUNDARIES, votes_to_class
except ImportError:
    from model import BERTPipeline, get_device, get_model_class_for_checkpoint
    from metrics import (
        regression_metrics,
        percentile_regression_metrics,
        classification_metrics,
        format_classification_metrics,
        format_confusion_matrix,
    )
    from data_prep import CLASS_LABELS, DEFAULT_CLASS_BOUNDARIES, votes_to_class

PREDICTOR_DIR = Path(__file__).resolve().parent
DEFAULT_EMBED_DIR = PREDICTOR_DIR / "embedded_data"
DEFAULT_PREPARED_DIR = PREDICTOR_DIR / "prepared_data"
DEFAULT_CKPT_PATH = PREDICTOR_DIR / "best_mlp_model.pt"


def _norm_ppf(p: np.ndarray) -> np.ndarray:
    """
    Approximate inverse CDF of the standard normal distribution (vectorized).
    Based on a rational approximation by Peter J. Acklam.
    """
    p = np.asarray(p, dtype=float)
    # Clip to avoid infinities
    eps = 1e-12
    p = np.clip(p, eps, 1.0 - eps)

    # Coefficients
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


def _percentile_to_log_and_raw(
    y_percentile: np.ndarray,
    week_log_means: np.ndarray,
    week_log_stds: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert normalized percentiles back to log(1+likes) and raw likes using
    per-week log_likes mean and std.
    """
    z = _norm_ppf(y_percentile)
    log_vals = week_log_means + z * week_log_stds
    raw_vals = np.expm1(log_vals)
    return log_vals, raw_vals


def load_model_and_checkpoint(
    ckpt_path: Path = DEFAULT_CKPT_PATH,
    device: Optional[torch.device] = None,
) -> tuple:
    """
    Load checkpoint and build model on device.
    Returns (model, device, model_type) for regression or
    (model, device, model_type, class_names) for classification.
    Supports mlp, twotower, transformer, end2end, bert_pipeline, and
    bert_pipeline_classification checkpoints.
    """
    if device is None:
        device = get_device()
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model_type = ckpt.get("model_type", "mlp")

    # Check for stage checkpoints FIRST (they have "stage" key but may also have model_type)
    state = ckpt.get("model_state_dict") or ckpt.get("best_state_dict")
    if "stage" in ckpt and state is not None:
        # Check if it's a classification or regression checkpoint
        if "classification_head.1.weight" in state:
            # use_best_state=False loads actual epoch weights, not best-so-far
            model, _, device, class_names = BERTPipeline.load_stage_checkpoint_classification(
                ckpt_path, device, use_best_state=False
            )
            return model, device, "bert_pipeline_classification", class_names
        elif "regression_head.1.weight" in state:
            model, _, device = BERTPipeline.load_stage_checkpoint(
                ckpt_path, device, use_best_state=False
            )
            return model, device, "bert_pipeline"

    # Final pipeline checkpoints (have model_type and n_aux)
    if model_type == "bert_pipeline_classification":
        model, _, device, class_names = BERTPipeline.load_checkpoint_classification(ckpt_path, device)
        return model, device, model_type, class_names

    if model_type == "bert_pipeline":
        model, _, device = BERTPipeline.load_checkpoint(ckpt_path, device)
        return model, device, model_type

    input_dim = ckpt["input_dim"]
    model_cls = get_model_class_for_checkpoint(model_type)
    if model_type == "end2end":
        model = model_cls(n_aux=input_dim)
    else:
        model = model_cls(input_dim=input_dim)
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device)
    model.eval()
    return model, device, model_type


def predict_log_likes(model: torch.nn.Module, X: np.ndarray, device: torch.device, batch_size: int = 256) -> np.ndarray:
    """Run embedding-based model on X and return predicted normalized targets as a 1d array."""
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            batch = torch.from_numpy(X[i : i + batch_size].astype(np.float32)).to(device)
            out = model(batch)
            preds.append(out.cpu().numpy().ravel())
    return np.concatenate(preds, axis=0)


def predict_end2end(
    model: torch.nn.Module,
    texts: list,
    aux_features: np.ndarray,
    device: torch.device,
    batch_size: int = 16,
    tokenizer_name: str = "distilbert-base-uncased",
    max_length: int = 128,
) -> np.ndarray:
    """Run EndToEndTransformerRegressor or BERTRegressionModel on raw texts + aux."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    model.eval()
    preds = []
    aux_t = torch.from_numpy(aux_features.astype(np.float32))

    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i : i + batch_size]
            enc = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            input_ids = enc["input_ids"].to(device)
            attention_mask = enc["attention_mask"].to(device)
            aux_batch = aux_t[i : i + batch_size].to(device)
            out = model(input_ids, attention_mask, aux_batch)
            preds.append(out.cpu().numpy().ravel())
    return np.concatenate(preds, axis=0)


def predict_classification(
    model: torch.nn.Module,
    texts: list,
    aux_features: np.ndarray,
    device: torch.device,
    batch_size: int = 16,
    tokenizer_name: str = "bert-base-uncased",
    max_length: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    """Run classification model on raw texts + aux. Returns (predicted_classes, logits)."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    model.eval()
    all_preds = []
    all_logits = []
    aux_t = torch.from_numpy(aux_features.astype(np.float32))

    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i : i + batch_size]
            enc = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            input_ids = enc["input_ids"].to(device)
            attention_mask = enc["attention_mask"].to(device)
            aux_batch = aux_t[i : i + batch_size].to(device)
            logits = model(input_ids, attention_mask, aux_batch)
            if logits.dim() == 2 and logits.size(-1) == 1:
                # Binary output: single logit -> sigmoid -> 0 or 1
                preds = (torch.sigmoid(logits.squeeze(1)) >= 0.5).long().cpu().numpy()
            else:
                preds = logits.argmax(dim=1).cpu().numpy()
            all_preds.append(preds)
            all_logits.append(logits.cpu().numpy())
    return np.concatenate(all_preds), np.concatenate(all_logits)


def mae_raw_likes(
    y_true_pct: np.ndarray,
    y_pred_pct: np.ndarray,
    week_log_means: np.ndarray,
    week_log_stds: np.ndarray,
) -> float:
    """
    Convert percentile-space predictions back to raw likes using weekly
    log_likes mean/std and compute MAE. Useful for reporting interpretable
    error in vote counts.
    """
    _, raw_true = _percentile_to_log_and_raw(y_true_pct, week_log_means, week_log_stds)
    _, raw_pred = _percentile_to_log_and_raw(y_pred_pct, week_log_means, week_log_stds)
    return float(mean_absolute_error(raw_true, raw_pred))


def run(
    ckpt_path: Path = DEFAULT_CKPT_PATH,
    embed_dir: Path = DEFAULT_EMBED_DIR,
    prepared_dir: Path = DEFAULT_PREPARED_DIR,
    device: Optional[torch.device] = None,
    top_k_errors: int = 5,
) -> None:
    """
    Load best model and test data, compute and print Test RMSE, MAE, R² on the
    normalized weekly percentile target, MAE on raw likes (via inversion of the
    weekly normalization), and print the top_k_errors test posts with highest
    absolute error.
    """
    embed_dir = Path(embed_dir)
    prepared_dir = Path(prepared_dir)
    ckpt_path = Path(ckpt_path)

    model, device, model_type = load_model_and_checkpoint(ckpt_path, device)
    test_df = pd.read_pickle(prepared_dir / "test_df.pkl")

    if model_type in ("end2end", "bert_pipeline"):
        X_aux_test = np.load(prepared_dir / "X_aux_test.npy")
        test_texts = test_df["text"].astype(str).tolist()
        y_test = test_df["likes_percentile"].values
        if model_type == "bert_pipeline":
            ckpt_data = torch.load(ckpt_path, map_location="cpu")
            _tok_name = ckpt_data.get("pipeline_config", {}).get(
                "base_model_name", "bert-base-uncased"
            )
        else:
            _tok_name = "distilbert-base-uncased"
        y_pred = predict_end2end(
            model, test_texts, X_aux_test, device, tokenizer_name=_tok_name
        )
    else:
        X_test = np.load(embed_dir / "X_test.npy")
        y_test = np.load(embed_dir / "y_test.npy")
        y_pred = predict_log_likes(model, X_test, device)

    week_log_means = test_df["week_log_like_mean"].to_numpy()
    week_log_stds = test_df["week_log_like_std"].to_numpy()

    # Percentile-centric metrics: work directly in percentile and z-score space.
    pct_metrics = percentile_regression_metrics(y_test, y_pred, sigma_tolerances=(0.5, 1.0))
    mae_raw = mae_raw_likes(y_test, y_pred, week_log_means, week_log_stds)

    print(
        "Test set — likes percentile: "
        "RMSE_pct = {rmse_pct:.4f}, MAE_pct = {mae_pct:.4f}, "
        "RMSE_z = {rmse_z:.4f}, MAE_z = {mae_z:.4f}".format(**pct_metrics)
    )
    print(
        "Test set — within 0.5σ: {acc_within_0_5sigma:.2%}, "
        "within 1.0σ: {acc_within_1_0sigma:.2%}".format(**pct_metrics)
    )
    print("Test set — raw likes (via inversion): MAE = {:.2f}".format(mae_raw))

    print_top_k_errors(test_df, y_test, y_pred, week_log_means, week_log_stds, k=top_k_errors)


def run_classification(
    ckpt_path: Path = DEFAULT_CKPT_PATH,
    prepared_dir: Path = DEFAULT_PREPARED_DIR,
    device: Optional[torch.device] = None,
    top_k_errors: int = 5,
    num_classes: Optional[int] = None,
    class_boundaries: Optional[list] = None,
) -> None:
    """
    Load classification model and test data, compute and print accuracy,
    per-class accuracy, F1 scores, confusion matrix, and top misclassifications.
    
    Args:
        num_classes: Number of classes (auto-detected from checkpoint if None)
        class_boundaries: Custom class boundaries for recomputing labels from raw votes.
                         If None, uses checkpoint's boundaries or defaults.
    """
    prepared_dir = Path(prepared_dir)
    ckpt_path = Path(ckpt_path)

    result = load_model_and_checkpoint(ckpt_path, device)
    if len(result) == 4:
        model, device, model_type, class_names = result
    else:
        model, device, model_type = result
        class_names = CLASS_LABELS

    if "classification" not in model_type:
        print(f"Warning: Checkpoint is type '{model_type}', not classification. Running regression eval.")
        return run(ckpt_path, prepared_dir=prepared_dir, device=device, top_k_errors=top_k_errors)

    # Load checkpoint config for boundaries
    ckpt_data = torch.load(ckpt_path, map_location="cpu")
    pipeline_config = ckpt_data.get("pipeline_config", {})
    
    # Determine class boundaries: CLI override > checkpoint config > default
    if class_boundaries is None:
        class_boundaries = list(pipeline_config.get("class_boundaries", DEFAULT_CLASS_BOUNDARIES))
    
    # Determine num_classes: CLI override > checkpoint config > infer from boundaries
    if num_classes is None:
        num_classes = pipeline_config.get("num_classes", len(class_boundaries) + 1)
    
    # Generate class names based on num_classes
    if num_classes == 2:
        class_names = ["Negative", "Non-negative"]
    elif num_classes == 3:
        class_names = ["Negative", "Low", "High"]
    else:
        class_names = CLASS_LABELS[:num_classes]

    test_df = pd.read_pickle(prepared_dir / "test_df.pkl")
    X_aux_test = np.load(prepared_dir / "X_aux_test.npy")
    test_texts = test_df["text"].astype(str).tolist()
    
    # Recompute class labels from raw votes using the specified boundaries
    y_test = votes_to_class(test_df["likes"].values, class_boundaries).astype(np.int64)

    tok_name = pipeline_config.get("base_model_name", "bert-base-uncased")
    max_length = pipeline_config.get("max_length", 128)

    y_pred, logits = predict_classification(
        model, test_texts, X_aux_test, device,
        tokenizer_name=tok_name, max_length=max_length,
    )

    metrics = classification_metrics(y_test, y_pred, class_names=class_names)

    print("\n" + "=" * 60)
    print("CLASSIFICATION EVALUATION RESULTS")
    print("=" * 60)
    print(format_classification_metrics(metrics))
    print("\nConfusion Matrix (rows=true, cols=predicted):")
    print(format_confusion_matrix(metrics["confusion_matrix"], class_names))
    print("=" * 60)

    print_top_k_classification_errors(
        test_df, y_test, y_pred, logits, class_names, k=top_k_errors
    )


def run_percentile_classification(
    ckpt_path: Path = DEFAULT_CKPT_PATH,
    prepared_dir: Path = DEFAULT_PREPARED_DIR,
    device: Optional[torch.device] = None,
    top_k_errors: int = 5,
    num_classes: Optional[int] = None,
) -> None:
    """
    Classification evaluation where the target is percentile bands of the
    weekly-normalized likes percentile (percentile_class), not vote totals.

    This is completely separate from vote-based classification; it assumes
    data_prep has created a 'percentile_class' column and that the model
    was trained with --percentile-classes.
    """
    prepared_dir = Path(prepared_dir)
    ckpt_path = Path(ckpt_path)

    result = load_model_and_checkpoint(ckpt_path, device)
    if len(result) == 4:
        model, device, model_type, class_names = result
    else:
        model, device, model_type = result
        class_names = None

    if "classification" not in model_type:
        print(f"Warning: Checkpoint is type '{model_type}', not classification. Running regression eval.")
        return run(ckpt_path, prepared_dir=prepared_dir, device=device, top_k_errors=top_k_errors)

    ckpt_data = torch.load(ckpt_path, map_location="cpu")
    pipeline_config = ckpt_data.get("pipeline_config", {})

    # Infer num_classes from checkpoint if not provided
    if num_classes is None:
        num_classes = pipeline_config.get("num_classes", None)
        if num_classes is None:
            # Fallback: infer from class_names or logits later
            num_classes = len(class_names) if class_names is not None else None

    test_df = pd.read_pickle(prepared_dir / "test_df.pkl")
    if "percentile_class" not in test_df.columns:
        raise ValueError(
            "percentile_class column not found in test_df. "
            "Make sure data_prep was run with a version that creates percentile_class."
        )

    X_aux_test = np.load(prepared_dir / "X_aux_test.npy")
    test_texts = test_df["text"].astype(str).tolist()
    y_test = test_df["percentile_class"].values.astype(np.int64)

    # Default class names if not present in checkpoint
    if class_names is None:
        if num_classes is None:
            num_classes = int(y_test.max()) + 1
        step = int(100 / num_classes)
        class_names = [f"{i*step}-{(i+1)*step}%" for i in range(num_classes)]

    tok_name = pipeline_config.get("base_model_name", "bert-base-uncased")
    max_length = pipeline_config.get("max_length", 128)

    y_pred, logits = predict_classification(
        model, test_texts, X_aux_test, device,
        tokenizer_name=tok_name, max_length=max_length,
    )

    metrics = classification_metrics(y_test, y_pred, class_names=class_names)

    print("\n" + "=" * 60)
    print("PERCENTILE CLASSIFICATION EVALUATION RESULTS")
    print("=" * 60)
    print(format_classification_metrics(metrics))
    print("\nConfusion Matrix (rows=true, cols=predicted):")
    print(format_confusion_matrix(metrics["confusion_matrix"], class_names))
    print("=" * 60)

    print_top_k_classification_errors(
        test_df, y_test, y_pred, logits, class_names, k=top_k_errors
    )


def print_top_k_classification_errors(
    test_df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    logits: np.ndarray,
    class_names: list,
    k: int = 5,
) -> None:
    """
    Print the top k test examples where the model was most confidently wrong.
    Confidence is measured by the softmax probability of the predicted class.
    """
    import torch.nn.functional as F
    logits_t = torch.from_numpy(logits)
    if logits_t.dim() == 2 and logits_t.size(-1) == 1:
        # Binary: single logit -> [1-p, p]
        p = torch.sigmoid(logits_t.squeeze(1))
        probs = torch.stack([1 - p, p], dim=1).numpy()
    else:
        probs = F.softmax(logits_t, dim=1).numpy()

    # Misclassified examples
    wrong_mask = y_true != y_pred
    if not np.any(wrong_mask):
        print("\nNo misclassifications found.")
        return

    wrong_indices = np.where(wrong_mask)[0]
    wrong_confidences = probs[wrong_indices, y_pred[wrong_indices]]
    order = np.argsort(wrong_confidences)[::-1][:k]

    print(f"\nTop {k} most confident misclassifications:")
    print("-" * 60)
    for i, idx in enumerate(wrong_indices[order], 1):
        row = test_df.iloc[idx]
        text = (row["text"] or "")[:200]
        if len(str(row["text"])) > 200:
            text += "..."
        date_str = str(row.get("date", row.get("datetime", "")))
        true_cls = class_names[y_true[idx]]
        pred_cls = class_names[y_pred[idx]]
        conf = probs[idx, y_pred[idx]]
        actual_votes = row.get("likes", "?")

        print(f"  [{i}] date: {date_str}")
        print(f"      text: {repr(text)}")
        print(f"      actual: {true_cls} (votes={actual_votes})")
        print(f"      predicted: {pred_cls} (confidence={conf:.2%})")
        prob_str = ", ".join(f"{name}: {probs[idx, j]:.1%}" for j, name in enumerate(class_names))
        print(f"      probabilities: {prob_str}")
        print("-" * 60)


def print_top_k_errors(
    test_df: pd.DataFrame,
    y_true_pct: np.ndarray,
    y_pred_pct: np.ndarray,
    week_log_means: np.ndarray,
    week_log_stds: np.ndarray,
    k: int = 5,
) -> None:
    """
    Print the top k test examples with the highest absolute error (in normalized
    percentile space), with text snippet, date, and actual vs predicted
    (percentile, log, and raw) for qualitative analysis.
    """
    err = np.abs(y_true_pct - y_pred_pct)
    order = np.argsort(err)[::-1][:k]
    log_true, raw_true = _percentile_to_log_and_raw(y_true_pct, week_log_means, week_log_stds)
    log_pred, raw_pred = _percentile_to_log_and_raw(y_pred_pct, week_log_means, week_log_stds)

    print("\nTop {} test posts by absolute error (normalized space):".format(k))
    print("-" * 60)
    for i, idx in enumerate(order, 1):
        row = test_df.iloc[idx]
        text = (row["text"] or "")[:200]
        if len(str(row["text"])) > 200:
            text += "..."
        date_str = str(row.get("date", row.get("datetime", "")))
        print("  [{}] date: {}".format(i, date_str))
        print("      text: {}".format(repr(text)))
        print(
            "      actual: pct = {:.4f}, log = {:.4f}, raw likes = {:.0f}".format(
                y_true_pct[idx], log_true[idx], raw_true[idx]
            )
        )
        print(
            "      pred  : pct = {:.4f}, log = {:.4f}, raw likes = {:.0f}".format(
                y_pred_pct[idx], log_pred[idx], raw_pred[idx]
            )
        )
        print("      abs err (pct): {:.4f}".format(err[idx]))
        print("-" * 60)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Evaluate model and print top error examples")
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT_PATH, help="Path to model checkpoint")
    parser.add_argument("--embed-dir", type=Path, default=DEFAULT_EMBED_DIR)
    parser.add_argument("--prepared", type=Path, default=DEFAULT_PREPARED_DIR)
    parser.add_argument("--top-k", type=int, default=5, help="Number of top error posts to print")
    parser.add_argument(
        "--classification",
        action="store_true",
        help="Force vote-based classification evaluation (auto-detected from checkpoint if not set)",
    )
    parser.add_argument(
        "--percentile-classification",
        action="store_true",
        help="Evaluate percentile_class bands instead of vote-based classes (does not affect vote classification).",
    )
    parser.add_argument(
        "--num-classes",
        type=int,
        default=None,
        help="Number of classes for classification (auto-detected from checkpoint if not set)",
    )
    parser.add_argument(
        "--class-boundaries",
        type=str,
        default=None,
        help="Comma-separated class boundaries (e.g., '0' for 2 classes, '0,10,27,63' for 5 classes)",
    )
    args = parser.parse_args()

    # Parse class boundaries if provided (vote-based classification only)
    class_boundaries = None
    if args.class_boundaries:
        class_boundaries = [int(x.strip()) for x in args.class_boundaries.split(",")]

    # Auto-detect classification vs regression from checkpoint
    ckpt = torch.load(args.ckpt, map_location="cpu")
    model_type = ckpt.get("model_type", "mlp")
    state = ckpt.get("best_state_dict") or ckpt.get("model_state_dict")
    is_classification = (
        model_type == "bert_pipeline_classification"
        or (state is not None and "classification_head.1.weight" in state)
    )

    # Dispatch:
    if args.percentile_classification:
        # Explicit request for percentile-based classification; do not interfere with vote-based path.
        run_percentile_classification(
            ckpt_path=args.ckpt,
            prepared_dir=args.prepared,
            top_k_errors=args.top_k,
            num_classes=args.num_classes,
        )
    elif args.classification or is_classification:
        # Vote-based classification using vote totals / boundaries.
        run_classification(
            ckpt_path=args.ckpt,
            prepared_dir=args.prepared,
            top_k_errors=args.top_k,
            num_classes=args.num_classes,
            class_boundaries=class_boundaries,
        )
    else:
        # Percentile regression (default path).
        run(
            ckpt_path=args.ckpt,
            embed_dir=args.embed_dir,
            prepared_dir=args.prepared,
            top_k_errors=args.top_k,
        )
