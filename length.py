import sys
import sqlite3
import numpy as np

max_tokens = int(sys.argv[1]) if len(sys.argv) > 1 else 128

db_path = 'yikyak_03_05.db'
conn = sqlite3.connect(db_path)
rows = conn.execute(
    "SELECT text, COALESCE(vote_total, 0) FROM posts WHERE text IS NOT NULL AND text != ''"
).fetchall()
comment_votes = [r[0] for r in conn.execute(
    "SELECT COALESCE(vote_total, 0) FROM comments WHERE text IS NOT NULL AND text != ''"
).fetchall()]
conn.close()
texts = [r[0] for r in rows]
votes = [r[1] for r in rows]

# Character lengths
char_lens = [len(t) for t in texts]
# Token-approximate lengths (rough word count)
word_lens = [len(t.split()) for t in texts]

print(f'Total posts: {len(texts):,}')
print()
print('=== Character length ===')
for label, fn in [('Min', np.min), ('25th', lambda x: np.percentile(x, 25)),
                   ('Median', np.median), ('75th', lambda x: np.percentile(x, 75)),
                   ('90th', lambda x: np.percentile(x, 90)),
                   ('95th', lambda x: np.percentile(x, 95)),
                   ('Max', np.max), ('Mean', np.mean)]:
    print(f'  {label:>6s}: {fn(char_lens):>8.1f}')

print()
print('=== Word count ===')
for label, fn in [('Min', np.min), ('25th', lambda x: np.percentile(x, 25)),
                   ('Median', np.median), ('75th', lambda x: np.percentile(x, 75)),
                   ('90th', lambda x: np.percentile(x, 90)),
                   ('95th', lambda x: np.percentile(x, 95)),
                   ('Max', np.max), ('Mean', np.mean)]:
    print(f'  {label:>6s}: {fn(word_lens):>8.1f}')

print()
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('bert-base-uncased')
token_lens = [len(tok.encode(t, add_special_tokens=True)) for t in texts]

truncated = [(tl, v, t) for tl, v, t in zip(token_lens, votes, texts) if tl > max_tokens]
truncated.sort(key=lambda x: x[1], reverse=True)

print(f'=== Posts exceeding {max_tokens} BERT tokens ===')
print(f'  {len(truncated):,} / {len(texts):,} ({100*len(truncated)/len(texts):.1f}%) would be truncated at max_length={max_tokens}')

if truncated:
    show = min(len(truncated), 10)
    print(f'\n  Top {show} by vote total:')
    for i, (tl, v, t) in enumerate(truncated[:show], 1):
        print(f'  {i:>3}. [{tl} tokens | {v:,} votes] {t}')
_stats = [('Min', np.min), ('25th', lambda x: np.percentile(x, 25)),
          ('25th', lambda x: np.percentile(x, 25)),
          ('Median', np.median), ('75th', lambda x: np.percentile(x, 75)),
          ('75th', lambda x: np.percentile(x, 75)),
          ('90th', lambda x: np.percentile(x, 90)),
          ('95th', lambda x: np.percentile(x, 95)),
          ('99th', lambda x: np.percentile(x, 99)),
          ('99.5th', lambda x: np.percentile(x, 99.5)),
          ('Max', np.max), ('Mean', np.mean)]

print()
print('=== Token length ===')
for label, fn in _stats:
    print(f'  {label:>6s}: {fn(token_lens):>8.1f}')

print()
print(f'=== Post votes (n={len(votes):,}) ===')
for label, fn in _stats:
    print(f'  {label:>6s}: {fn(votes):>8.1f}')

print()
print(f'=== Comment votes (n={len(comment_votes):,}) ===')
for label, fn in _stats:
    print(f'  {label:>6s}: {fn(comment_votes):>8.1f}')
