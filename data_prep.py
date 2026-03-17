#!/usr/bin/env python3
"""
Data preparation for the YikYak vote prediction pipeline.

Loads posts from the SQLite database, sorts chronologically, builds a normalized
weekly percentile target (using log(1+likes) within each week and a standard
normal CDF), extracts auxiliary features from date and text, performs a strict
temporal train/val/test split, and scales auxiliary features using the training
set only (to avoid data leakage). Saves prepared data and fitted scaler to disk
for downstream steps.
"""

from pathlib import Path
import sqlite3
import string
from typing import List, Optional, Tuple

from math import erf, sqrt
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

# Default class boundaries for classification: <0, 0-9, 10-26, 27-62, 63+
DEFAULT_CLASS_BOUNDARIES = [0, 10, 27, 63]
CLASS_LABELS = ["Negative", "Low", "Medium", "High", "Viral"]

# Default paths relative to this script / predictor directory
PREDICTOR_DIR = Path(__file__).resolve().parent
DEFAULT_DB_PATH = PREDICTOR_DIR.parent / "yikyak.db"
DEFAULT_OUT_DIR = PREDICTOR_DIR / "prepared_data"

_INV_SQRT2 = 1.0 / sqrt(2.0)


def _count_emoji(s: str) -> int:
    """Count emoji code points in common Unicode ranges (no external deps)."""
    n = 0
    for c in s:
        o = ord(c)
        if (
            (0x2600 <= o <= 0x26FF)
            or (0x2700 <= o <= 0x27BF)
            or (0x1F300 <= o <= 0x1F9FF)
            or (0x1F600 <= o <= 0x1F64F)
            or (0x1F900 <= o <= 0x1F9FF)
        ):
            n += 1
    return n


def votes_to_class(
    votes: np.ndarray,
    boundaries: List[int] = DEFAULT_CLASS_BOUNDARIES,
) -> np.ndarray:
    """
    Convert raw vote counts to class indices.
    
    Default boundaries [0, 10, 27, 63] produce 5 classes:
        Class 0: votes < 0  (Negative)
        Class 1: 0 <= votes < 10  (Low)
        Class 2: 10 <= votes < 27  (Medium)
        Class 3: 27 <= votes < 63  (High)
        Class 4: votes >= 63  (Viral)
    
    Args:
        votes: Array of vote counts (can be negative)
        boundaries: List of boundary values [b1, b2, b3, ...] where:
                   - Class 0: votes < b1
                   - Class 1: b1 <= votes < b2
                   - Class N: votes >= boundaries[-1]
    
    Returns:
        Array of class indices (0 to len(boundaries))
    """
    votes = np.asarray(votes)
    classes = np.zeros(len(votes), dtype=np.int64)
    
    for i, boundary in enumerate(boundaries):
        classes[votes >= boundary] = i + 1
    
    return classes


def _standard_normal_cdf(z: np.ndarray) -> np.ndarray:
    """
    Standard normal CDF using erf. Accepts a NumPy array or pandas Series and
    returns an array of probabilities in (0, 1).
    """
    z = np.asarray(z, dtype=float)
    vec_erf = np.vectorize(erf)
    return 0.5 * (1.0 + vec_erf(z * _INV_SQRT2))


def load_all_post_texts(db_path: Path = DEFAULT_DB_PATH) -> list:
    """Load all non-null post texts from the database (for MLM pre-training)."""
    conn = sqlite3.connect(db_path)
    df = pd.read_sql_query(
        "SELECT text FROM posts WHERE text IS NOT NULL AND text != ''", conn
    )
    conn.close()
    return df["text"].astype(str).tolist()


def load_all_comment_texts(db_path: Path = DEFAULT_DB_PATH) -> list:
    """Load all non-null comment texts from the database (for MLM pre-training)."""
    conn = sqlite3.connect(db_path)
    df = pd.read_sql_query(
        "SELECT text FROM comments WHERE text IS NOT NULL AND text != ''", conn
    )
    conn.close()
    return df["text"].astype(str).tolist()


def load_and_clean(db_path: Path) -> pd.DataFrame:
    """
    Load posts from the database and keep only rows with valid text, date, and likes.
    Column names are aligned to the project spec: created_at -> date, vote_total -> likes.
    Excludes posts that have attachments (has_assets or has_attachments) so that
    supervised train/val/test use text-only posts; DAPT/TAPT still use all posts
    via load_corpus_from_db in the pipeline.
    """
    conn = sqlite3.connect(db_path)
    df = pd.read_sql_query(
        "SELECT text, created_at AS date, vote_total AS likes, "
        "COALESCE(has_assets, 0) AS has_assets, COALESCE(has_attachments, 0) AS has_attachments "
        "FROM posts",
        conn,
    )
    conn.close()

    # Drop rows with missing values in any key column
    df = df.dropna(subset=["text", "date", "likes"])
    # Ensure numeric likes (can be negative for classification)
    df["likes"] = pd.to_numeric(df["likes"], errors="coerce").fillna(0).astype(int)

    # Exclude posts with attachments for supervised train/val/test
    df = df[(df["has_assets"] == 0) & (df["has_attachments"] == 0)].copy()
    df = df.drop(columns=["has_assets", "has_attachments"], errors="ignore")

    return df


def add_target_and_auxiliary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add normalized weekly-percentile target and auxiliary numeric features.
    - log_likes = log(1 + likes) to handle skew and zeros.
    - Weekly target: for each calendar week, compute mean and std of log_likes;
      each post gets a z-score within its week, which is mapped through the
      standard normal CDF to obtain a percentile in (0, 1). The model trains
      on this percentile target instead of raw likes.
    - Date: day_of_week (0-6), hour_of_day with cyclical encoding (sin/cos).
    - Text: text_length, num_hashtags, num_punctuation (emoji parsing omitted for simplicity).
    """
    df = df.copy()

    # Base target in log space to handle heavy tails and zeros
    # Use signed log transform to handle negative values: sign(x) * log(1 + |x|)
    likes = df["likes"].values
    df["log_likes"] = np.sign(likes) * np.log1p(np.abs(likes))

    # Parse datetimes; coerce errors to NaT and drop later if needed
    df["datetime"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["datetime"])

    df["day_of_week"] = df["datetime"].dt.dayofweek
    df["hour_of_day"] = df["datetime"].dt.hour

    # Cyclical encoding for hour (24-hour cycle)
    df["hour_sin"] = np.sin(2 * np.pi * df["hour_of_day"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour_of_day"] / 24)

    # Text-derived features
    texts = df["text"].astype(str)
    df["text_length"] = texts.str.len()
    df["num_words"] = texts.str.split().str.len().fillna(0).astype(int)
    df["num_hashtags"] = texts.str.count("#")
    df["num_punctuation"] = texts.apply(
        lambda s: sum(1 for c in s if c in string.punctuation)
    )
    # Question / engagement signals
    df["is_question"] = texts.str.contains("?", regex=False).astype(np.int64)
    # Caps ratio: proportion of letters that are uppercase (0 if no letters)
    letters = texts.str.replace(r"[^A-Za-z]", "", regex=True)
    n_upper = letters.str.count(r"[A-Z]")
    n_letters = letters.str.len().replace(0, np.nan)
    df["caps_ratio"] = (n_upper / n_letters).fillna(0.0).astype(np.float32)
    # Emoji
    df["emoji_count"] = texts.apply(_count_emoji).astype(np.int64)
    df["has_emoji"] = (df["emoji_count"] > 0).astype(np.int64)
    df["contains_number"] = texts.str.contains(r"\d", regex=True).astype(np.int64)

    # Time since last post (requires chronological order)
    df = df.sort_values("datetime").reset_index(drop=True)
    time_delta_sec = df["datetime"].diff().dt.total_seconds().fillna(0).clip(lower=0)
    df["time_since_last_post"] = np.log1p(time_delta_sec).astype(np.float32)

    # Weekly normalization for target: compute mean/std of log_likes within each week,
    # then map z-scores through the standard normal CDF to obtain a percentile.
    week_period = df["datetime"].dt.to_period("W")
    df["week_start"] = week_period.apply(lambda p: p.start_time)

    weekly = (
        df.groupby("week_start")["log_likes"]
        .agg(["mean", "std"])
        .rename(columns={"mean": "week_log_like_mean", "std": "week_log_like_std"})
    )
    df = df.join(weekly, on="week_start")

    # Long-term time / volume regime features
    # - week_index: integer index starting at 0 for the earliest week in the corpus
    # - weekly_post_count: number of posts in that week
    # - log_weekly_post_count: log(1 + weekly_post_count) to damp heavy growth
    min_week = df["week_start"].min()
    df["week_index"] = ((df["week_start"] - min_week).dt.days // 7).astype(int)

    weekly_counts = (
        df.groupby("week_start")["text"].size().rename("weekly_post_count")
    )
    df = df.join(weekly_counts, on="week_start")
    df["log_weekly_post_count"] = np.log1p(df["weekly_post_count"].values)

    # Handle weeks with zero/NaN std by falling back to global std or 1.0,
    # then clip to a small epsilon to avoid division by zero.
    global_std = df["log_likes"].std()
    eps = 1e-6
    df["week_log_like_std"] = df["week_log_like_std"].replace(0.0, np.nan)
    fallback_std = (
        global_std
        if (global_std is not None and not np.isnan(global_std) and global_std > 0)
        else 1.0
    )
    df["week_log_like_std"] = df["week_log_like_std"].fillna(fallback_std)
    df["week_log_like_std"] = df["week_log_like_std"].clip(lower=eps)

    z = (df["log_likes"] - df["week_log_like_mean"]) / df["week_log_like_std"]
    df["likes_percentile"] = _standard_normal_cdf(z)
    # Avoid exact 0 or 1 which can cause issues when inverting the transform
    df["likes_percentile"] = df["likes_percentile"].clip(1e-6, 1.0 - 1e-6)

    # Classification target 1: engagement class based on raw vote counts
    df["vote_class"] = votes_to_class(df["likes"].values)

    # Classification target 2: percentile bands (e.g. deciles) based on likes_percentile.
    # This is used for percentile-based classification models that ignore raw votes.
    num_percentile_bins = 10
    pct = df["likes_percentile"].values
    df["percentile_class"] = np.clip(
        (pct * num_percentile_bins).astype(np.int64), 0, num_percentile_bins - 1
    )

    return df


def temporal_split(
    df: pd.DataFrame,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split the dataframe by time: first train_frac for training, next val_frac for
    validation, last test_frac for testing. Ensures no future data leaks into train/val.
    """
    assert abs(train_frac + val_frac + test_frac - 1.0) < 1e-6
    n = len(df)
    t1 = int(n * train_frac)
    t2 = int(n * (train_frac + val_frac))
    train_df = df.iloc[:t1]
    val_df = df.iloc[t1:t2]
    test_df = df.iloc[t2:]
    return train_df, val_df, test_df


def random_split(
    df: pd.DataFrame,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split the dataframe randomly (shuffle then split by fractions).
    Use for non-temporal evaluation where train/val/test should be IID.
    """
    assert abs(train_frac + val_frac + test_frac - 1.0) < 1e-6
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    n = len(df)
    t1 = int(n * train_frac)
    t2 = int(n * (train_frac + val_frac))
    train_df = df.iloc[:t1]
    val_df = df.iloc[t1:t2]
    test_df = df.iloc[t2:]
    return train_df, val_df, test_df


def get_auxiliary_column_names() -> list:
    """Order of auxiliary features used in model input (must match across data_prep and embeddings)."""
    return [
        "day_of_week",
        "hour_sin",
        "hour_cos",
        "text_length",
        "num_words",
        "num_hashtags",
        "num_punctuation",
        "is_question",
        "caps_ratio",
        "emoji_count",
        "has_emoji",
        "contains_number",
        "time_since_last_post",
        # Long-term time / volume regime features
        "week_index",
        "weekly_post_count",
        "log_weekly_post_count",
        # Weekly engagement statistics already computed for the target
        "week_log_like_mean",
        "week_log_like_std",
    ]


def fit_scale_auxiliary(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    aux_columns: list,
) -> Tuple[StandardScaler, np.ndarray, np.ndarray, np.ndarray]:
    """
    Fit StandardScaler on training auxiliary features only; transform train/val/test.
    Returns the fitted scaler and scaled arrays (n_samples, n_aux) for each split.
    """
    scaler = StandardScaler()
    X_aux_train = scaler.fit_transform(train_df[aux_columns].values)
    X_aux_val = scaler.transform(val_df[aux_columns].values)
    X_aux_test = scaler.transform(test_df[aux_columns].values)
    return scaler, X_aux_train, X_aux_val, X_aux_test


def balance_classes(
    df: pd.DataFrame,
    class_col: str = "vote_class",
    seed: int = 42,
) -> pd.DataFrame:
    """
    Undersample each class to match the size of the smallest class.
    
    This ensures equal representation of all classes to prevent model bias
    towards majority classes.
    
    Args:
        df: DataFrame with a class column
        class_col: Name of the column containing class labels
        seed: Random seed for reproducibility
    
    Returns:
        Balanced DataFrame with equal samples per class
    """
    np.random.seed(seed)
    
    # Get class counts
    class_counts = df[class_col].value_counts()
    min_count = class_counts.min()
    
    print(f"Class distribution before balancing:")
    for cls in sorted(class_counts.index):
        print(f"  Class {cls}: {class_counts[cls]:,} samples")
    print(f"Balancing to {min_count:,} samples per class...")
    
    # Sample min_count from each class
    balanced_dfs = []
    for cls in class_counts.index:
        cls_df = df[df[class_col] == cls]
        if len(cls_df) > min_count:
            cls_df = cls_df.sample(n=min_count, random_state=seed)
        balanced_dfs.append(cls_df)
    
    balanced_df = pd.concat(balanced_dfs, ignore_index=True)
    
    # Shuffle the result
    balanced_df = balanced_df.sample(frac=1, random_state=seed).reset_index(drop=True)
    
    print(f"Class distribution after balancing:")
    new_counts = balanced_df[class_col].value_counts()
    for cls in sorted(new_counts.index):
        print(f"  Class {cls}: {new_counts[cls]:,} samples")
    
    return balanced_df


def run(
    db_path: Path = DEFAULT_DB_PATH,
    out_dir: Path = DEFAULT_OUT_DIR,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    use_random_split: bool = False,
    random_seed: int = 42,
    latest_pct: float = 1.0,
    balance: bool = False,
    class_boundaries: Optional[List[int]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, StandardScaler]:
    """
    Full data prep: load, clean, add target and aux, split (temporal or random), scale aux.
    Saves to out_dir: train/val/test DataFrames (with text, date, targets, aux cols),
    auxiliary arrays, and scaler. Returns train_df, val_df, test_df, scaler.
    
    Args:
        latest_pct: Keep only the latest X fraction of data (0 < latest_pct <= 1.0).
                   E.g., 0.8 keeps the 80% most recent posts. Applied after sorting
                   by datetime but before train/val/test split.
        balance: If True, undersample training data so all classes have equal counts.
        class_boundaries: Custom class boundaries for vote_class. If provided,
                         recomputes vote_class using these boundaries instead of defaults.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_and_clean(db_path)
    df = add_target_and_auxiliary(df)

    # Recompute vote_class if custom boundaries provided
    if class_boundaries is not None:
        print(f"Using custom class boundaries: {class_boundaries}")
        df["vote_class"] = votes_to_class(df["likes"].values, class_boundaries)

    # Sort by datetime for latest_pct filtering and temporal split
    df = df.sort_values("datetime").reset_index(drop=True)

    # Filter to keep only the latest X% of data
    if latest_pct < 1.0:
        n_total = len(df)
        n_keep = int(n_total * latest_pct)
        df = df.iloc[-n_keep:].reset_index(drop=True)
        print(f"Keeping latest {latest_pct:.0%} of data: {n_keep:,} of {n_total:,} posts")

    if use_random_split:
        train_df, val_df, test_df = random_split(
            df, train_frac=train_frac, val_frac=val_frac, test_frac=test_frac, seed=random_seed
        )
    else:
        # Already sorted by datetime above
        train_df, val_df, test_df = temporal_split(
            df, train_frac=train_frac, val_frac=val_frac, test_frac=test_frac
        )

    # Balance training classes if requested
    if balance:
        print("\n=== Balancing training set ===")
        train_df = balance_classes(train_df, class_col="vote_class", seed=random_seed)
        train_df = train_df.reset_index(drop=True)

    aux_columns = get_auxiliary_column_names()
    scaler, X_aux_train, X_aux_val, X_aux_test = fit_scale_auxiliary(
        train_df, val_df, test_df, aux_columns
    )

    # Save everything downstream steps need
    train_df.to_pickle(out_dir / "train_df.pkl")
    val_df.to_pickle(out_dir / "val_df.pkl")
    test_df.to_pickle(out_dir / "test_df.pkl")
    np.save(out_dir / "X_aux_train.npy", X_aux_train)
    np.save(out_dir / "X_aux_val.npy", X_aux_val)
    np.save(out_dir / "X_aux_test.npy", X_aux_test)

    import joblib
    joblib.dump(scaler, out_dir / "scaler_aux.joblib")
    # Save aux column names so embeddings/model know the order
    with open(out_dir / "aux_columns.txt", "w") as f:
        f.write("\n".join(aux_columns))

    split_type = "random" if use_random_split else "temporal"
    print(
        f"Data prep done ({split_type} split). Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}. Saved to {out_dir}"
    )
    return train_df, val_df, test_df, scaler


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Prepare YikYak data from SQLite DB")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH, help="Path to yikyak.db")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for prepared data")
    parser.add_argument("--random-split", action="store_true", help="Use random train/val/test split instead of temporal")
    parser.add_argument("--random-seed", type=int, default=42, help="Seed for random split (default 42)")
    parser.add_argument(
        "--latest-pct",
        type=float,
        default=1.0,
        help="Keep only the latest X%% of data (0 < value <= 1.0). E.g., 0.8 keeps 80%% most recent posts.",
    )
    parser.add_argument(
        "--balance-classes",
        action="store_true",
        help="Undersample training data so all classes have equal counts (prevents class imbalance bias).",
    )
    parser.add_argument(
        "--class-boundaries",
        type=str,
        default=None,
        help="Comma-separated class boundaries (e.g., '0' for 2 classes, '0,10,27,63' for 5 classes).",
    )
    args = parser.parse_args()
    
    # Parse class boundaries if provided
    class_boundaries = None
    if args.class_boundaries:
        class_boundaries = [int(x.strip()) for x in args.class_boundaries.split(",")]
    
    run(
        db_path=args.db,
        out_dir=args.out,
        use_random_split=args.random_split,
        random_seed=args.random_seed,
        latest_pct=args.latest_pct,
        balance=args.balance_classes,
        class_boundaries=class_boundaries,
    )