#!/usr/bin/env python3
"""
Embedding extraction for YikYak vote prediction.

Uses the sentence-transformers library with the all-MiniLM-L6-v2 model (frozen)
to convert post text into 384-dimensional dense vectors. Encodes in batches for
efficiency, then concatenates with the pre-scaled auxiliary features from
data_prep to produce the final feature matrices for the MLP.
"""

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

PREDICTOR_DIR = Path(__file__).resolve().parent
DEFAULT_PREPARED_DIR = PREDICTOR_DIR / "prepared_data"
DEFAULT_EMBED_DIR = PREDICTOR_DIR / "embedded_data"
BATCH_SIZE = 64
MODEL_NAME = "all-MiniLM-L6-v2"


def load_prepared(prepared_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Load train/val/test DataFrames and scaled auxiliary feature arrays."""
    prepared_dir = Path(prepared_dir)
    train_df = pd.read_pickle(prepared_dir / "train_df.pkl")
    val_df = pd.read_pickle(prepared_dir / "val_df.pkl")
    test_df = pd.read_pickle(prepared_dir / "test_df.pkl")
    X_aux_train = np.load(prepared_dir / "X_aux_train.npy")
    X_aux_val = np.load(prepared_dir / "X_aux_val.npy")
    X_aux_test = np.load(prepared_dir / "X_aux_test.npy")
    return train_df, val_df, test_df, X_aux_train, X_aux_val, X_aux_test


def encode_texts(model: SentenceTransformer, texts: list, batch_size: int = BATCH_SIZE) -> np.ndarray:
    """
    Encode a list of text strings into 384-dim vectors in batches.
    Model is used in eval mode (frozen); no gradient needed.
    """
    # Ensure list of strings for the API
    texts = [str(t) if pd.notna(t) else "" for t in texts]
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=len(texts) > 500,
        convert_to_numpy=True,
    )
    return embeddings


def run(
    prepared_dir: Path = DEFAULT_PREPARED_DIR,
    out_dir: Path = DEFAULT_EMBED_DIR,
    model_name: str = MODEL_NAME,
    batch_size: int = BATCH_SIZE,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Load prepared data, compute text embeddings with all-MiniLM-L6-v2 (frozen),
    concatenate with scaled auxiliary features, and save X_train, X_val, X_test,
    y_train, y_val, y_test to out_dir. Returns those arrays.
    """
    prepared_dir = Path(prepared_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_df, val_df, test_df, X_aux_train, X_aux_val, X_aux_test = load_prepared(prepared_dir)

    # Load transformer and keep it frozen (eval mode)
    model = SentenceTransformer(model_name)
    model.eval()

    X_train_text = train_df["text"].tolist()
    X_val_text = val_df["text"].tolist()
    X_test_text = test_df["text"].tolist()

    emb_train = encode_texts(model, X_train_text, batch_size=batch_size)
    emb_val = encode_texts(model, X_val_text, batch_size=batch_size)
    emb_test = encode_texts(model, X_test_text, batch_size=batch_size)

    # Concatenate 384-dim embedding with auxiliary features (same order as data_prep)
    X_train = np.hstack([emb_train, X_aux_train]).astype(np.float32)
    X_val = np.hstack([emb_val, X_aux_val]).astype(np.float32)
    X_test = np.hstack([emb_test, X_aux_test]).astype(np.float32)

    # Target: weekly-normalized percentile (0-1) from data_prep
    y_train = train_df["likes_percentile"].values.astype(np.float32)
    y_val = val_df["likes_percentile"].values.astype(np.float32)
    y_test = test_df["likes_percentile"].values.astype(np.float32)

    np.save(out_dir / "X_train.npy", X_train)
    np.save(out_dir / "X_val.npy", X_val)
    np.save(out_dir / "X_test.npy", X_test)
    np.save(out_dir / "y_train.npy", y_train)
    np.save(out_dir / "y_val.npy", y_val)
    np.save(out_dir / "y_test.npy", y_test)

    print(f"Embeddings done. X_train shape: {X_train.shape}. Saved to {out_dir}")
    return X_train, X_val, X_test, y_train, y_val, y_test


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Extract text embeddings and build feature matrices")
    parser.add_argument("--prepared", type=Path, default=DEFAULT_PREPARED_DIR, help="Path to prepared_data")
    parser.add_argument("--out", type=Path, default=DEFAULT_EMBED_DIR, help="Output directory for embedded data")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="Encode batch size")
    args = parser.parse_args()
    run(prepared_dir=args.prepared, out_dir=args.out, batch_size=args.batch_size)
