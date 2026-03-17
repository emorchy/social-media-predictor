"""
Visualize relationship between BERT token length and vote total.
Helps decide max_length for the BERT pipeline.

Usage:  python predictor/length_plot.py [db_path]
"""
import os
import sys
import sqlite3
import numpy as np
import matplotlib.pyplot as plt
from transformers import AutoTokenizer

db_path = sys.argv[1] if len(sys.argv) > 1 else 'yikyak_03_05.db'

conn = sqlite3.connect(db_path)
rows = conn.execute(
    "SELECT text, COALESCE(vote_total, 0) FROM posts WHERE text IS NOT NULL AND text != ''"
).fetchall()
conn.close()

texts = [r[0] for r in rows]
votes = np.array([r[1] for r in rows])

print(f"Tokenizing {len(texts):,} posts...")
tok = AutoTokenizer.from_pretrained('bert-base-uncased')
token_lens = np.array([len(tok.encode(t, add_special_tokens=True)) for t in texts])

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle(f"Post Token Length vs Vote Total  (n={len(texts):,})", fontsize=14, fontweight='bold')

# --- Panel 1: Scatter plot (token length vs votes) ---
ax = axes[0, 0]
ax.scatter(token_lens, votes, alpha=0.08, s=6, color='steelblue', rasterized=True)
ax.set_xlabel('BERT Token Length')
ax.set_ylabel('Vote Total')
ax.set_title('All Posts')
ax.axhline(y=0, color='gray', linewidth=0.5, linestyle='--')

# --- Panel 2: Binned mean votes by token length ---
ax = axes[0, 1]
bin_edges = np.arange(0, token_lens.max() + 5, 5)
bin_idx = np.digitize(token_lens, bin_edges)
bin_centers, bin_means, bin_counts = [], [], []
for i in range(1, len(bin_edges)):
    mask = bin_idx == i
    if mask.sum() > 0:
        bin_centers.append((bin_edges[i - 1] + bin_edges[i]) / 2)
        bin_means.append(votes[mask].mean())
        bin_counts.append(mask.sum())

bin_centers = np.array(bin_centers)
bin_means = np.array(bin_means)
bin_counts = np.array(bin_counts)

colors = ax.bar(bin_centers, bin_means, width=4.5, color='steelblue', alpha=0.7, edgecolor='white', linewidth=0.3)
ax.set_xlabel('BERT Token Length (5-token bins)')
ax.set_ylabel('Mean Vote Total')
ax.set_title('Mean Votes by Token Length')
ax.axhline(y=votes.mean(), color='tomato', linewidth=1, linestyle='--', label=f'Overall mean ({votes.mean():.1f})')
ax.legend(fontsize=9)

# --- Panel 3: Token length histogram with cumulative % ---
ax = axes[1, 0]
ax.hist(token_lens, bins=50, color='steelblue', alpha=0.7, edgecolor='white', linewidth=0.3)
ax.set_xlabel('BERT Token Length')
ax.set_ylabel('Number of Posts')
ax.set_title('Token Length Distribution')

ax2 = ax.twinx()
sorted_lens = np.sort(token_lens)
cumulative = np.arange(1, len(sorted_lens) + 1) / len(sorted_lens) * 100
ax2.plot(sorted_lens, cumulative, color='tomato', linewidth=1.5, label='Cumulative %')
ax2.set_ylabel('Cumulative %', color='tomato')
ax2.tick_params(axis='y', labelcolor='tomato')

for pct in [90, 95, 99]:
    val = np.percentile(token_lens, pct)
    ax2.axvline(x=val, color='gray', linewidth=0.8, linestyle=':')
    ax.text(val + 0.5, ax.get_ylim()[1] * 0.85, f'{pct}th={int(val)}',
            fontsize=8, color='gray', rotation=90, va='top')

ax2.legend(loc='center right', fontsize=9)

# --- Panel 4: Cumulative vote capture by max_length ---
ax = axes[1, 1]
order = np.argsort(token_lens)
sorted_tl = token_lens[order]
sorted_v = votes[order]
abs_votes = np.abs(sorted_v)
total_abs_votes = abs_votes.sum()

thresholds = np.arange(1, int(token_lens.max()) + 1)
posts_captured = np.searchsorted(sorted_tl, thresholds, side='right')
vote_captured = np.cumsum(abs_votes)[posts_captured - 1]
vote_pct = vote_captured / total_abs_votes * 100
post_pct = posts_captured / len(texts) * 100

ax.plot(thresholds, vote_pct, color='steelblue', linewidth=1.5, label='% of |votes| captured')
ax.plot(thresholds, post_pct, color='seagreen', linewidth=1.5, linestyle='--', label='% of posts captured')
ax.set_xlabel('max_length (tokens)')
ax.set_ylabel('Cumulative %')
ax.set_title('Coverage by max_length')
ax.legend(fontsize=9)
ax.set_xlim(0, min(token_lens.max() + 5, 130))
ax.set_ylim(80, 100.5)
ax.grid(True, alpha=0.3)

for ml in [32, 48, 64, 80, 96, 128]:
    if ml <= token_lens.max():
        vp = vote_pct[ml - 1] if ml - 1 < len(vote_pct) else 100
        pp = post_pct[ml - 1] if ml - 1 < len(post_pct) else 100
        ax.axvline(x=ml, color='gray', linewidth=0.6, linestyle=':')
        ax.annotate(f'{ml}\n{pp:.1f}% posts\n{vp:.1f}% votes',
                    xy=(ml, vp), fontsize=7, ha='center', va='top',
                    bbox=dict(boxstyle='round,pad=0.2', fc='white', alpha=0.8))

plt.tight_layout()
out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'length_distribution.png')
plt.savefig(out_path, dpi=150, bbox_inches='tight')
print(f"Saved to {out_path}")
plt.show()
