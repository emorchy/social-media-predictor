#!/usr/bin/env python3
"""
Run the full pipeline in order: data_prep -> baseline -> embeddings -> train -> evaluate.
Execute from the repository root: python -m predictor.run_all [--db path/to/yikyak.db]

For end2end mode, the embeddings step is skipped (DistilBERT tokenizes on the fly).
"""

from pathlib import Path
import argparse

PREDICTOR_DIR = Path(__file__).resolve().parent
DEFAULT_DB = PREDICTOR_DIR.parent / "yikyak.db"


def main():
    parser = argparse.ArgumentParser(description="Run full YikYak predictor pipeline")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB, help="Path to yikyak.db")
    parser.add_argument("--prepared", type=Path, default=PREDICTOR_DIR / "prepared_data", help="Prepared data dir")
    parser.add_argument("--embed-dir", type=Path, default=PREDICTOR_DIR / "embedded_data", help="Embedded data dir")
    parser.add_argument("--ckpt", type=Path, default=PREDICTOR_DIR / "best_mlp_model.pt", help="Model checkpoint path")
    parser.add_argument("--model-type", choices=("mlp", "twotower", "transformer", "end2end", "bert_pipeline"), default="mlp", help="Model architecture to train")
    parser.add_argument("--freeze-transformer", action="store_true", help="Freeze DistilBERT (end2end only; fast on CPU)")
    parser.add_argument("--dapt-epochs", type=int, default=3, help="DAPT epochs (bert_pipeline only)")
    parser.add_argument("--tapt-epochs", type=int, default=5, help="TAPT epochs (bert_pipeline only)")
    parser.add_argument("--frozen-epochs", type=int, default=10, help="Stage 3A frozen epochs (bert_pipeline only)")
    parser.add_argument("--unfrozen-epochs", type=int, default=20, help="Stage 3B unfrozen epochs (bert_pipeline only)")
    parser.add_argument("--unfreeze-strategy", choices=("all", "top_k"), default="all", help="Unfreeze strategy (bert_pipeline only)")
    parser.add_argument("--unfreeze-top-k", type=int, default=4, help="Top-K layers to unfreeze (bert_pipeline only)")
    parser.add_argument("--max-length", type=int, default=128, help="Max token sequence length for tokenization (bert_pipeline / end2end)")
    parser.add_argument("--ckpt-dir", type=str, default="", help="Directory for per-stage checkpoints (bert_pipeline only)")
    parser.add_argument("--keep-intermediates", action="store_true", help="Keep per-epoch checkpoint dirs after pipeline completes")
    parser.add_argument("--max-stage-ckpts", type=int, default=0, help="Max epoch checkpoints to keep per stage during training (0=unlimited)")
    parser.add_argument("--random-split", action="store_true", help="Use random train/val/test split instead of temporal")
    parser.add_argument("--pretrained-mlm", type=Path, default=None, help="Path to DAPT+TAPT MLM checkpoint; skip pretraining and run only supervised (bert_pipeline)")
    args = parser.parse_args()

    import data_prep
    import baseline
    import train
    import evaluate

    print("Step 1: Data prep")
    data_prep.run(db_path=args.db, out_dir=args.prepared, use_random_split=args.random_split)

    print("\nStep 2: Baseline")
    baseline.run(prepared_dir=args.prepared)

    skip_embed = args.model_type in ("end2end", "bert_pipeline")

    if not skip_embed:
        import embeddings
        print("\nStep 3: Embeddings")
        embeddings.run(prepared_dir=args.prepared, out_dir=args.embed_dir)
    else:
        print("\nStep 3: Embeddings (skipped — model tokenizes on the fly)")

    print("\nStep 4: Train")
    train.run(
        embed_dir=args.embed_dir,
        prepared_dir=args.prepared,
        ckpt_path=args.ckpt,
        model_type=args.model_type,
        freeze_transformer=args.freeze_transformer,
        db_path=args.db,
        dapt_epochs=args.dapt_epochs,
        tapt_epochs=args.tapt_epochs,
        frozen_epochs=args.frozen_epochs,
        unfrozen_epochs=args.unfrozen_epochs,
        unfreeze_strategy=args.unfreeze_strategy,
        unfreeze_top_k=args.unfreeze_top_k,
        max_length=args.max_length,
        ckpt_dir=args.ckpt_dir,
        keep_intermediates=args.keep_intermediates,
        max_stage_ckpts=args.max_stage_ckpts,
        pretrained_mlm_path=args.pretrained_mlm,
    )

    print("\nStep 5: Evaluate")
    evaluate.run(ckpt_path=args.ckpt, embed_dir=args.embed_dir, prepared_dir=args.prepared)

    print("\nPipeline complete.")


if __name__ == "__main__":
    main()
