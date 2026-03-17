#!/usr/bin/env python3
"""
Weekly vote statistics visualization.

Computes per-week mean and standard deviation of post vote totals and
log-transformed votes, then plots them over time and prints the latest
week's statistics.

Usage:
    python predictor/weekly_stats.py [db_path]

If db_path is not provided, defaults to 'yikyak_03_05.db' in the project root.
"""

import os
import sys
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def load_weekly_stats(db_path: str) -> pd.DataFrame:
    conn = sqlite3.connect(db_path)
    df = pd.read_sql_query(
        """
        SELECT
            created_at AS date,
            COALESCE(vote_total, 0) AS vote_total
        FROM posts
        WHERE date IS NOT NULL
        """,
        conn,
    )
    conn.close()

    # Parse dates and drop bad rows
    df["datetime"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["datetime"])

    # Signed log transform (consistent with data_prep.log_likes)
    votes = df["vote_total"].astype(int).values
    df["log_likes"] = np.sign(votes) * np.log1p(np.abs(votes))

    # Compute week_start aligned to data_prep: weekly periods starting on Monday
    week_period = df["datetime"].dt.to_period("W")
    df["week_start"] = week_period.apply(lambda p: p.start_time)

    # Aggregate per week: mean/std for raw votes and log_likes, and count
    weekly = (
        df.groupby("week_start")
        .agg(
            mean_votes=("vote_total", "mean"),
            std_votes=("vote_total", "std"),
            mean_log_likes=("log_likes", "mean"),
            std_log_likes=("log_likes", "std"),
            n_posts=("vote_total", "size"),
        )
        .reset_index()
        .sort_values("week_start")
    )

    # Replace NaN std (single post weeks) with 0
    weekly["std_votes"] = weekly["std_votes"].fillna(0.0)
    weekly["std_log_likes"] = weekly["std_log_likes"].fillna(0.0)

    return weekly


def plot_weekly_stats(weekly: pd.DataFrame, db_path: str) -> str:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(
        f"Weekly Vote Statistics  (n={int(weekly['n_posts'].sum()):,} posts) — {os.path.basename(db_path)}",
        fontsize=14,
        fontweight="bold",
    )

    weeks = weekly["week_start"]
    x = np.arange(len(weeks))

    # Panel 1: mean vote_total per week
    ax = axes[0, 0]
    ax.plot(x, weekly["mean_votes"], marker="o", linestyle="-", color="steelblue")
    ax.set_title("Mean Vote Total per Week")
    ax.set_ylabel("Mean votes")
    ax.grid(True, alpha=0.3)

    # Panel 2: std vote_total per week
    ax = axes[0, 1]
    ax.plot(x, weekly["std_votes"], marker="o", linestyle="-", color="darkorange")
    ax.set_title("Std Dev of Vote Total per Week")
    ax.set_ylabel("Std votes")
    ax.grid(True, alpha=0.3)

    # Panel 3: mean log_likes per week
    ax = axes[1, 0]
    ax.plot(x, weekly["mean_log_likes"], marker="o", linestyle="-", color="seagreen")
    ax.set_title("Mean log(1+|votes|) per Week (signed)")
    ax.set_ylabel("Mean log_likes")
    ax.grid(True, alpha=0.3)

    # Panel 4: std log_likes and post counts
    ax = axes[1, 1]
    ax.plot(x, weekly["std_log_likes"], marker="o", linestyle="-", color="purple", label="Std log_likes")
    ax.set_ylabel("Std log_likes", color="purple")
    ax.tick_params(axis="y", labelcolor="purple")
    ax.grid(True, alpha=0.3)
    ax.set_title("Std log_likes and Weekly Volume")

    ax2 = ax.twinx()
    ax2.bar(x, weekly["n_posts"], alpha=0.3, color="gray", label="Post count")
    ax2.set_ylabel("Number of posts", color="gray")
    ax2.tick_params(axis="y", labelcolor="gray")

    # Shared x-axis formatting
    for row_axes in axes:
        for ax in row_axes:
            ax.set_xticks(x[:: max(1, len(x) // 12)])
            ax.set_xticklabels(
                [
                    weeks.iloc[i].strftime("%Y-%m-%d")
                    for i in range(0, len(weeks), max(1, len(x) // 12))
                ],
                rotation=45,
                ha="right",
            )

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "weekly_stats.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved plot to {out_path}")
    return out_path


def main():
    default_db = Path(__file__).resolve().parent.parent / "yikyak_03_05.db"
    db_path = sys.argv[1] if len(sys.argv) > 1 else str(default_db)

    print(f"Using database: {db_path}")
    weekly = load_weekly_stats(db_path)

    # Print summary for latest week
    latest = weekly.iloc[-1]
    ws = latest["week_start"]
    print()
    print(f"Latest week starting {ws:%Y-%m-%d}:")
    print(f"  Posts      : {int(latest['n_posts']):,}")
    print(f"  Mean votes : {latest['mean_votes']:.2f}")
    print(f"  Std votes  : {latest['std_votes']:.2f}")
    print(f"  Mean log   : {latest['mean_log_likes']:.4f}")
    print(f"  Std log    : {latest['std_log_likes']:.4f}")

    # Optional: also print overall mean/std across all weeks
    print()
    print("Overall across all weeks:")
    print(f"  Weeks      : {len(weekly):,}")
    print(f"  Mean of weekly means (votes): {weekly['mean_votes'].mean():.2f}")
    print(f"  Mean of weekly stds  (votes): {weekly['std_votes'].mean():.2f}")

    plot_weekly_stats(weekly, db_path)
    plt.show()


if __name__ == "__main__":
    main()

