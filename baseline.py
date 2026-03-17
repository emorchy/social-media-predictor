#!/usr/bin/env python3
"""
Baseline model for YikYak vote prediction: TF-IDF + Ridge regression.

Uses only the post text (no temporal or auxiliary features) to establish a
simple baseline. This demonstrates that the neural pipeline (embeddings + MLP)
adds value over a classic linear text model. Evaluation is on log_likes (RMSE, MAE, R^2).
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

try:
    from predictor.metrics import regression_metrics
except ImportError:
    from metrics import regression_metrics

PREDICTOR_DIR = Path(__file__).resolve().parent
DEFAULT_PREPARED_DIR = PREDICTOR_DIR / "prepared_data"


def run(prepared_dir: Path = DEFAULT_PREPARED_DIR) -> None:
    """
    Load prepared train/val/test, fit TF-IDF on train text and Ridge on the
    weekly-normalized percentile target, then report Validation and Test RMSE,
    MAE, and R² on that normalized scale.
    """
    prepared_dir = Path(prepared_dir)
    train_df = pd.read_pickle(prepared_dir / "train_df.pkl")
    val_df = pd.read_pickle(prepared_dir / "val_df.pkl")
    test_df = pd.read_pickle(prepared_dir / "test_df.pkl")

    # Fill possible NaN in text for vectorizer
    X_train_text = train_df["text"].astype(str).fillna("")
    X_val_text = val_df["text"].astype(str).fillna("")
    X_test_text = test_df["text"].astype(str).fillna("")

    y_train = train_df["likes_percentile"].values
    y_val = val_df["likes_percentile"].values
    y_test = test_df["likes_percentile"].values

    # TF-IDF: unigrams and bigrams, cap vocabulary size for speed and regularization
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=10_000)
    X_train_tfidf = vectorizer.fit_transform(X_train_text)
    X_val_tfidf = vectorizer.transform(X_val_text)
    X_test_tfidf = vectorizer.transform(X_test_text)

    # Ridge regression on log_likes (L2 regularization, default alpha=1.0)
    model = Ridge()
    model.fit(X_train_tfidf, y_train)

    y_val_pred = model.predict(X_val_tfidf)
    y_test_pred = model.predict(X_test_tfidf)

    val_metrics = regression_metrics(y_val, y_val_pred, tolerances=(0.05, 0.10))
    test_metrics = regression_metrics(y_test, y_test_pred, tolerances=(0.05, 0.10))

    print("Baseline (TF-IDF + Ridge) — normalized weekly percentile target")
    print("  Validation: RMSE = {:.4f}, MAE = {:.4f}, R² = {:.4f}, acc(0.05) = {:.2%}, acc(0.10) = {:.2%}".format(
            val_metrics["rmse"], val_metrics["mae"], val_metrics["r2"],
            val_metrics["accuracy_0_05"], val_metrics["accuracy_0_10"]
        ))
    print("  Test:       RMSE = {:.4f}, MAE = {:.4f}, R² = {:.4f}, acc(0.05) = {:.2%}, acc(0.10) = {:.2%}".format(
            test_metrics["rmse"], test_metrics["mae"], test_metrics["r2"],
            test_metrics["accuracy_0_05"], test_metrics["accuracy_0_10"]
        ))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run baseline TF-IDF + Ridge")
    parser.add_argument("--prepared", type=Path, default=DEFAULT_PREPARED_DIR, help="Path to prepared_data directory")
    args = parser.parse_args()
    run(prepared_dir=args.prepared)
