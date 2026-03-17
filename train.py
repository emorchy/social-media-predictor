#!/usr/bin/env python3
"""
Training script for the vote predictor.

Supports all model architectures (mlp, twotower, transformer, end2end).
Uses MSE loss with early stopping on validation RMSE. The end2end path
fine-tunes DistilBERT with differential learning rates via AdamW; all
other architectures use Adam on pre-computed embeddings.
"""

from pathlib import Path
from typing import Optional

import numpy as np
import torch

try:
    from predictor.model import (
        BERTPipeline,
        BERTPipelineConfig,
        BERTClassificationPipelineConfig,
        build_dataloaders,
        build_end2end_dataloaders,
        create_end2end_optimizer,
        create_model,
        get_device,
    )
    from predictor.metrics import regression_metrics
    from predictor import data_prep
    from predictor.data_prep import CLASS_LABELS, DEFAULT_CLASS_BOUNDARIES
except ImportError:
    from model import (
        BERTPipeline,
        BERTPipelineConfig,
        BERTClassificationPipelineConfig,
        build_dataloaders,
        build_end2end_dataloaders,
        create_end2end_optimizer,
        create_model,
        get_device,
    )
    from metrics import regression_metrics
    import data_prep
    from data_prep import CLASS_LABELS, DEFAULT_CLASS_BOUNDARIES

PREDICTOR_DIR = Path(__file__).resolve().parent
DEFAULT_EMBED_DIR = PREDICTOR_DIR / "embedded_data"
DEFAULT_PREPARED_DIR = PREDICTOR_DIR / "prepared_data"
DEFAULT_CKPT_PATH = PREDICTOR_DIR / "best_mlp_model.pt"
PATIENCE = 7
LR = 1e-3
BATCH_SIZE = 64
E2E_BATCH_SIZE = 16


def _val_metrics_embedding(
    model: torch.nn.Module,
    val_loader: torch.utils.data.DataLoader,
    device: torch.device,
) -> dict:
    """Validation metrics for embedding-based models (single-tensor forward)."""
    model.eval()
    all_preds, all_y = [], []
    with torch.no_grad():
        for X, y in val_loader:
            X, y = X.to(device), y.to(device)
            pred = model(X)
            all_preds.append(pred.cpu().numpy().ravel())
            all_y.append(y.cpu().numpy().ravel())
    return regression_metrics(np.concatenate(all_y), np.concatenate(all_preds), tolerances=(0.05, 0.10))


def _val_metrics_end2end(
    model: torch.nn.Module,
    val_loader: torch.utils.data.DataLoader,
    device: torch.device,
) -> dict:
    """Validation metrics for EndToEndTransformerRegressor (tokenized forward)."""
    model.eval()
    all_preds, all_y = [], []
    with torch.no_grad():
        for input_ids, attention_mask, aux, y in val_loader:
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            aux, y = aux.to(device), y.to(device)
            pred = model(input_ids, attention_mask, aux)
            all_preds.append(pred.cpu().numpy().ravel())
            all_y.append(y.cpu().numpy().ravel())
    return regression_metrics(np.concatenate(all_y), np.concatenate(all_preds), tolerances=(0.05, 0.10))


def run(
    embed_dir: Path = DEFAULT_EMBED_DIR,
    prepared_dir: Path = DEFAULT_PREPARED_DIR,
    ckpt_path: Path = DEFAULT_CKPT_PATH,
    batch_size: int = BATCH_SIZE,
    lr: float = LR,
    patience: int = PATIENCE,
    max_epochs: int = 200,
    device: Optional[torch.device] = None,
    model_type: str = "mlp",
    freeze_transformer: bool = False,
    verbose: bool = False,
    db_path: Optional[Path] = None,
    dapt_epochs: int = 3,
    tapt_epochs: int = 5,
    frozen_epochs: int = 10,
    unfrozen_epochs: int = 20,
    unfreeze_strategy: str = "all",
    unfreeze_top_k: int = 4,
    max_length: int = 128,
    random_split: bool = False,
    pretrained_mlm_path: Optional[Path] = None,
    classification: bool = False,
    num_classes: int = 5,
    class_boundaries: Optional[list] = None,
    latest_pct: float = 1.0,
    balance_classes: bool = False,
    binary_threshold: Optional[int] = None,
    percentile_classes: bool = False,
    **kwargs,
) -> None:
    """
    Train model with early stopping on validation RMSE.

    For model_type "end2end", loads prepared data from prepared_dir, tokenizes
    once at startup, and uses differential learning rates (AdamW). All other
    types use pre-computed embeddings from embed_dir and a flat Adam optimizer.
    Set freeze_transformer=True to freeze DistilBERT (fast on CPU).

    For model_type "bert_pipeline" with classification=False, runs the full
    3-stage BERT pipeline (DAPT → TAPT → supervised) to train a BERT-based
    likes-percentile regressor (target is likes_percentile in (0, 1), not
    raw vote totals). When classification=True, trains a classification head
    on top of the same backbone (either vote-based classes or percentile
    bands, depending on flags).
    """
    import time

    if device is None:
        device = get_device()
    embed_dir = Path(embed_dir)
    prepared_dir = Path(prepared_dir)
    ckpt_path = Path(ckpt_path)

    # Resolve binary threshold and class boundaries before any data prep
    if classification and binary_threshold is not None:
        num_classes = 2
        class_boundaries = [binary_threshold]
    elif classification and class_boundaries is None:
        class_boundaries = list(DEFAULT_CLASS_BOUNDARIES)

    if random_split or latest_pct < 1.0 or balance_classes:
        _db = Path(db_path) if db_path else PREDICTOR_DIR.parent / "yikyak.db"
        msg_parts = []
        if random_split:
            msg_parts.append("random split")
        if latest_pct < 1.0:
            msg_parts.append(f"latest {latest_pct:.0%} of data")
        if balance_classes:
            msg_parts.append("balanced classes")
        print(f"Regenerating prepared data with {', '.join(msg_parts)}...")
        data_prep.run(
            db_path=_db,
            out_dir=prepared_dir,
            use_random_split=random_split,
            latest_pct=latest_pct,
            balance=balance_classes,
            class_boundaries=class_boundaries,
        )
        print()

    # Set up class names for classification
    if classification:
        if percentile_classes:
            # Classes represent bands of likes_percentile (e.g. 0–10%, 10–20%, ..., 90–100%)
            step = int(100 / num_classes) if num_classes > 0 else 10
            class_names = [f"{i*step}-{(i+1)*step}%" for i in range(num_classes)]
        elif binary_threshold is not None:
            class_names = [f"Below {binary_threshold}", f"{binary_threshold}+"]
        else:
            class_names = CLASS_LABELS[:num_classes]

    # --- BERT Pipeline (completely separate flow) ---
    if model_type == "bert_pipeline":
        _db = Path(db_path) if db_path else PREDICTOR_DIR.parent / "yikyak.db"
        
        # Use classification config if classification mode
        if classification:
            config = BERTClassificationPipelineConfig(
                dapt_epochs=dapt_epochs,
                tapt_epochs=tapt_epochs,
                sup_frozen_epochs=frozen_epochs,
                sup_frozen_lr=lr,
                sup_unfrozen_epochs=unfrozen_epochs,
                sup_unfrozen_lr=1e-5,
                sup_patience=patience,
                sup_frozen_batch_size=batch_size,
                sup_unfrozen_batch_size=batch_size,
                unfreeze_strategy=unfreeze_strategy,
                unfreeze_top_k=unfreeze_top_k,
                max_length=max_length,
                ckpt_dir=kwargs.get("ckpt_dir", ""),
                keep_intermediates=kwargs.get("keep_intermediates", False),
                max_stage_ckpts=kwargs.get("max_stage_ckpts", 0),
                num_classes=num_classes,
                class_boundaries=tuple(class_boundaries),
                binary_threshold=binary_threshold,
            )
        else:
            config = BERTPipelineConfig(
                dapt_epochs=dapt_epochs,
                tapt_epochs=tapt_epochs,
                sup_frozen_epochs=frozen_epochs,
                sup_frozen_lr=lr,
                sup_unfrozen_epochs=unfrozen_epochs,
                sup_unfrozen_lr=1e-5,
                sup_patience=patience,
                sup_frozen_batch_size=batch_size,
                sup_unfrozen_batch_size=batch_size,
                unfreeze_strategy=unfreeze_strategy,
                unfreeze_top_k=unfreeze_top_k,
                max_length=max_length,
                ckpt_dir=kwargs.get("ckpt_dir", ""),
                keep_intermediates=kwargs.get("keep_intermediates", False),
                max_stage_ckpts=kwargs.get("max_stage_ckpts", 0),
            )
        pipeline = BERTPipeline(config=config, device=device)

        if classification:
            pipeline.run_pipeline_classification(
                db_path=_db,
                prepared_dir=prepared_dir,
                num_classes=num_classes,
                class_names=class_names,
                ckpt_path=ckpt_path,
                pretrained_mlm_path=pretrained_mlm_path,
                use_percentile_classes=percentile_classes,
            )
        else:
            pipeline.run_pipeline(
                db_path=_db,
                prepared_dir=prepared_dir,
                ckpt_path=ckpt_path,
                pretrained_mlm_path=pretrained_mlm_path,
            )
        return

    is_e2e = model_type == "end2end"

    if is_e2e:
        e2e_batch = min(batch_size, E2E_BATCH_SIZE)
        train_loader, val_loader, _, n_aux = build_end2end_dataloaders(
            prepared_dir, batch_size=e2e_batch, max_length=max_length,
        )
        input_dim = n_aux
    else:
        train_loader, val_loader, _ = build_dataloaders(embed_dir, batch_size=batch_size)
        X_sample, _ = next(iter(train_loader))
        input_dim = X_sample.shape[1]

    model = create_model(input_dim, device, model_type=model_type, freeze_transformer=freeze_transformer)

    if is_e2e and not freeze_transformer:
        optimizer = create_end2end_optimizer(model, head_lr=lr)
    elif is_e2e and freeze_transformer:
        trainable = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.Adam(trainable, lr=lr)
        print(f"Transformer frozen — training {sum(p.numel() for p in trainable):,} params "
              f"(of {sum(p.numel() for p in model.parameters()):,} total)")
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    criterion = torch.nn.MSELoss()
    val_fn = _val_metrics_end2end if is_e2e else _val_metrics_embedding
    n_batches = len(train_loader)

    best_val_rmse = float("inf")
    best_state = None
    epochs_without_improvement = 0

    try:
        for epoch in range(1, max_epochs + 1):
            model.train()
            train_loss = 0.0
            epoch_start = time.time()

            if is_e2e:
                for batch_idx, (input_ids, attention_mask, aux, y) in enumerate(train_loader, 1):
                    input_ids = input_ids.to(device)
                    attention_mask = attention_mask.to(device)
                    aux, y = aux.to(device), y.to(device)
                    optimizer.zero_grad()
                    pred = model(input_ids, attention_mask, aux)
                    loss = criterion(pred, y)
                    loss.backward()
                    optimizer.step()
                    train_loss += loss.item()
                    if batch_idx % 100 == 0 or batch_idx == 1:
                        elapsed = time.time() - epoch_start
                        eta = elapsed / batch_idx * (n_batches - batch_idx)
                        print(f"  batch {batch_idx}/{n_batches}  loss={loss.item():.4f}  "
                              f"elapsed={elapsed:.0f}s  eta={eta:.0f}s", flush=True)
            else:
                for X, y in train_loader:
                    X, y = X.to(device), y.to(device)
                    optimizer.zero_grad()
                    pred = model(X)
                    loss = criterion(pred, y)
                    loss.backward()
                    optimizer.step()
                    train_loss += loss.item()

            val_metrics = val_fn(model, val_loader, device)
            val_rmse = val_metrics["rmse"]
            if val_rmse < best_val_rmse:
                best_val_rmse = val_rmse
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

            epoch_time = time.time() - epoch_start
            if epoch % 5 == 0 or epoch == 1 or verbose:
                print(
                    f"Epoch {epoch} ({epoch_time:.0f}s): train_loss = {train_loss / n_batches:.4f}, "
                    f"val RMSE = {val_rmse:.4f}, val MAE = {val_metrics['mae']:.4f}, "
                    f"val acc(0.5) = {val_metrics['accuracy_0_05']:.2%}, val acc(1.0) = {val_metrics['accuracy_0_10']:.2%}"
                )

            if epochs_without_improvement >= patience:
                print(f"Early stopping at epoch {epoch} (no improvement for {patience} epochs).")
                break

    except KeyboardInterrupt:
        print("Keyboard Interrupt pressed!")

    if best_state is not None:
        model.load_state_dict(best_state)
    model.cpu()
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "input_dim": input_dim,
            "model_type": model_type,
        },
        ckpt_path,
    )
    print(f"Best validation RMSE: {best_val_rmse:.4f}. Saved best model ({model_type}) to {ckpt_path}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Train vote predictor with early stopping")
    parser.add_argument("--embed-dir", type=Path, default=DEFAULT_EMBED_DIR, help="Path to embedded_data")
    parser.add_argument("--prepared-dir", type=Path, default=DEFAULT_PREPARED_DIR, help="Path to prepared_data (for end2end)")
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT_PATH, help="Path to save best model")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--patience", type=int, default=PATIENCE)
    parser.add_argument("--max-epochs", type=int, default=200)
    parser.add_argument("--model-type", choices=("mlp", "twotower", "transformer", "end2end", "bert_pipeline"), default="mlp", help="Model architecture")
    parser.add_argument("--freeze-transformer", action="store_true", help="Freeze DistilBERT (end2end only; fast on CPU)")
    parser.add_argument("--verbose", action='store_true')
    parser.add_argument("--db", type=Path, default=None, help="Path to yikyak.db (bert_pipeline only)")
    parser.add_argument("--dapt-epochs", type=int, default=3, help="DAPT epochs (bert_pipeline only)")
    parser.add_argument("--tapt-epochs", type=int, default=5, help="TAPT epochs (bert_pipeline only)")
    parser.add_argument("--frozen-epochs", type=int, default=10, help="Stage 3A frozen epochs (bert_pipeline only)")
    parser.add_argument("--unfrozen-epochs", type=int, default=20, help="Stage 3B unfrozen epochs (bert_pipeline only)")
    parser.add_argument("--unfreeze-strategy", choices=("all", "top_k"), default="all", help="Unfreeze strategy for Stage 3B (bert_pipeline only)")
    parser.add_argument("--unfreeze-top-k", type=int, default=4, help="Layers to unfreeze when strategy=top_k (bert_pipeline only)")
    parser.add_argument("--max-length", type=int, default=128, help="Max token sequence length for tokenization (bert_pipeline / end2end)")
    parser.add_argument("--ckpt-dir", type=str, default="", help="Directory for per-stage checkpoints (bert_pipeline only)")
    parser.add_argument("--keep-intermediates", action="store_true", help="Keep per-epoch checkpoint dirs after pipeline completes")
    parser.add_argument("--max-stage-ckpts", type=int, default=0, help="Max epoch checkpoints to keep per stage during training (0=unlimited)")
    parser.add_argument("--random-split", action="store_true", help="Use random train/val/test split (regenerates prepared data with data_prep)")
    parser.add_argument("--pretrained-mlm", type=Path, default=None, help="Path to existing DAPT+TAPT MLM checkpoint; skip pretraining and run only supervised fine-tuning (bert_pipeline)")
    parser.add_argument("--classification", action="store_true", help="Train classification model instead of regression (bert_pipeline only)")
    parser.add_argument("--num-classes", type=int, default=5, help="Number of classes for classification (default: 5)")
    parser.add_argument(
        "--class-boundaries",
        type=str,
        default="0,10,27,63",
        help="Comma-separated vote boundaries for classification classes (default: '0,10,27,63' -> <0, 0-9, 10-26, 27-62, 63+)",
    )
    parser.add_argument(
        "--latest-pct",
        type=float,
        default=1.0,
        help="Use only the latest X%% of data (0 < value <= 1.0). E.g., 0.8 uses 80%% most recent posts.",
    )
    parser.add_argument(
        "--balance-classes",
        action="store_true",
        help="Undersample training data so all classes have equal counts (prevents class imbalance bias).",
    )
    parser.add_argument(
        "--percentile-classes",
        action="store_true",
        help="Use likes_percentile bands (e.g. deciles) as classification target instead of vote-based classes.",
    )
    parser.add_argument(
        "--binary-threshold",
        type=int,
        default=None,
        metavar="N",
        help="Binary classification: predict 1 if vote total >= N, else 0 (implies --classification, 2 classes). E.g. 27",
    )
    args = parser.parse_args()

    # Binary threshold or percentile-classes implies classification
    if args.binary_threshold is not None or args.percentile_classes:
        args.classification = True

    # Parse class boundaries; overridden inside run() when --binary-threshold is set
    class_boundaries = [int(x) for x in args.class_boundaries.split(",")]

    run(
        embed_dir=args.embed_dir,
        prepared_dir=args.prepared_dir,
        ckpt_path=args.ckpt,
        batch_size=args.batch_size,
        lr=args.lr,
        patience=args.patience,
        max_epochs=args.max_epochs,
        model_type=args.model_type,
        freeze_transformer=args.freeze_transformer,
        verbose=args.verbose,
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
        random_split=args.random_split,
        pretrained_mlm_path=args.pretrained_mlm,
        classification=args.classification,
        num_classes=args.num_classes,
        class_boundaries=class_boundaries,
        latest_pct=args.latest_pct,
        balance_classes=args.balance_classes,
        binary_threshold=args.binary_threshold,
        percentile_classes=args.percentile_classes,
    )
