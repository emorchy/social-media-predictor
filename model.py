"""
PyTorch dataset and MLP / Transformer+MLP regressors for YikYak vote prediction.

Provides TensorDataset and DataLoader construction from the embedded feature
matrices, and model architectures:
- MLPRegressor: Linear(384+n_aux, 256) -> ReLU -> Dropout(0.2) -> Linear(256, 64)
  -> ReLU -> Dropout(0.1) -> Linear(64, 1).
- TransformerMLPRegressor: split 384-dim embedding into a short sequence, run a
  small transformer layer, residual connection, concat with aux, then same MLP head.
- EndToEndTransformerRegressor: fine-tunes DistilBERT on raw token IDs, fuses
  [CLS] embedding with auxiliary features, predicts log_likes. Requires tokenized
  input (input_ids, attention_mask) and aux_features; use differential learning
  rates (see create_end2end_optimizer).
Output is interpreted as predicted log_likes; raw likes can be recovered with expm1(prediction).
"""

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Type, Union

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset

try:
    from predictor.data_prep import votes_to_class
except ImportError:
    from data_prep import votes_to_class

try:
    from transformers import (
        AutoTokenizer,
        BertForMaskedLM,
        BertModel,
        DataCollatorForLanguageModeling,
        DistilBertModel,
        DistilBertTokenizer,
    )
except ImportError:
    AutoTokenizer = None  # type: ignore
    BertForMaskedLM = None  # type: ignore
    BertModel = None  # type: ignore
    DataCollatorForLanguageModeling = None  # type: ignore
    DistilBertModel = None  # type: ignore
    DistilBertTokenizer = None  # type: ignore

# Embedding size from sentence-transformers all-MiniLM-L6-v2
EMBED_DIM = 384

PREDICTOR_DIR = Path(__file__).resolve().parent
DEFAULT_EMBED_DIR = PREDICTOR_DIR / "embedded_data"


def get_device() -> torch.device:
    """Hardware-agnostic device selection: CUDA > MPS (Mac) > CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_dataloaders(
    embed_dir: Path = DEFAULT_EMBED_DIR,
    batch_size: int = 64,
    num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Load X/y arrays from embed_dir and build train/val/test DataLoaders.
    Uses TensorDataset; data is already float32 from embeddings.py.
    """
    embed_dir = Path(embed_dir)
    X_train = torch.from_numpy(np.load(embed_dir / "X_train.npy"))
    X_val = torch.from_numpy(np.load(embed_dir / "X_val.npy"))
    X_test = torch.from_numpy(np.load(embed_dir / "X_test.npy"))
    y_train = torch.from_numpy(np.load(embed_dir / "y_train.npy")).unsqueeze(1)
    y_val = torch.from_numpy(np.load(embed_dir / "y_val.npy")).unsqueeze(1)
    y_test = torch.from_numpy(np.load(embed_dir / "y_test.npy")).unsqueeze(1)

    train_ds = TensorDataset(X_train, y_train)
    val_ds = TensorDataset(X_val, y_val)
    test_ds = TensorDataset(X_test, y_test)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(get_device().type == "cuda"),
    )
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return train_loader, val_loader, test_loader


# ---------------------------------------------------------------------------
# End-to-end (DistilBERT) data pipeline
# ---------------------------------------------------------------------------

DEFAULT_PREPARED_DIR = PREDICTOR_DIR / "prepared_data"
E2E_TOKENIZER_NAME = "distilbert-base-uncased"
E2E_MAX_LENGTH = 128


class _TextAuxDatasetBase(Dataset):
    """
    Shared text + aux dataset with pre-tokenized inputs.

    Subclasses control target dtype / shape (regression vs classification).
    """

    def __init__(
        self,
        texts: List[str],
        aux_features: np.ndarray,
        targets: np.ndarray,
        tokenizer_name: str,
        max_length: int,
        target_dtype: torch.dtype,
        add_target_dim: bool,
    ):
        if AutoTokenizer is None:
            raise ImportError("transformers is required. pip install transformers")
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        print(f"  Pre-tokenizing {len(texts)} texts (max_length={max_length})...")
        enc = tokenizer(
            texts,
            padding="max_length",
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        self.input_ids = enc["input_ids"]
        self.attention_mask = enc["attention_mask"]
        self.aux = torch.from_numpy(aux_features.astype(np.float32))
        self.targets = torch.from_numpy(targets.astype(target_dtype))
        if add_target_dim and self.targets.dim() == 1:
            # Regression uses shape (N, 1); classification keeps (N,).
            self.targets = self.targets.unsqueeze(1)

    def __len__(self) -> int:
        return self.input_ids.size(0)

    def __getitem__(self, idx: int):
        return self.input_ids[idx], self.attention_mask[idx], self.aux[idx], self.targets[idx]


class TextAuxDataset(_TextAuxDatasetBase):
    """Text + aux dataset for regression (float targets, shape (N, 1))."""

    def __init__(
        self,
        texts: List[str],
        aux_features: np.ndarray,
        targets: np.ndarray,
        tokenizer_name: str = E2E_TOKENIZER_NAME,
        max_length: int = E2E_MAX_LENGTH,
    ):
        super().__init__(
            texts=texts,
            aux_features=aux_features,
            targets=targets,
            tokenizer_name=tokenizer_name,
            max_length=max_length,
            target_dtype=torch.float32,
            add_target_dim=True,
        )


class TextAuxDatasetClassification(_TextAuxDatasetBase):
    """Text + aux dataset for classification (integer targets, shape (N,))."""

    def __init__(
        self,
        texts: List[str],
        aux_features: np.ndarray,
        targets: np.ndarray,
        tokenizer_name: str = E2E_TOKENIZER_NAME,
        max_length: int = E2E_MAX_LENGTH,
    ):
        super().__init__(
            texts=texts,
            aux_features=aux_features,
            targets=targets,
            tokenizer_name=tokenizer_name,
            max_length=max_length,
            target_dtype=torch.int64,
            add_target_dim=False,
        )


def build_end2end_dataloaders(
    prepared_dir: Path = DEFAULT_PREPARED_DIR,
    batch_size: int = 16,
    num_workers: int = 0,
    tokenizer_name: str = E2E_TOKENIZER_NAME,
    max_length: int = E2E_MAX_LENGTH,
) -> Tuple[DataLoader, DataLoader, DataLoader, int]:
    """
    Build DataLoaders for EndToEndTransformerRegressor from prepared data.

    Returns (train_loader, val_loader, test_loader, n_aux).
    Each batch yields (input_ids, attention_mask, aux_features, y).
    """
    prepared_dir = Path(prepared_dir)
    train_df = pd.read_pickle(prepared_dir / "train_df.pkl")
    val_df = pd.read_pickle(prepared_dir / "val_df.pkl")
    test_df = pd.read_pickle(prepared_dir / "test_df.pkl")
    X_aux_train = np.load(prepared_dir / "X_aux_train.npy")
    X_aux_val = np.load(prepared_dir / "X_aux_val.npy")
    X_aux_test = np.load(prepared_dir / "X_aux_test.npy")

    target_col = "likes_percentile"
    train_texts = train_df["text"].astype(str).tolist()
    val_texts = val_df["text"].astype(str).tolist()
    test_texts = test_df["text"].astype(str).tolist()
    y_train = train_df[target_col].values
    y_val = val_df[target_col].values
    y_test = test_df[target_col].values

    n_aux = X_aux_train.shape[1]
    ds_kwargs = dict(tokenizer_name=tokenizer_name, max_length=max_length)

    train_ds = TextAuxDataset(train_texts, X_aux_train, y_train, **ds_kwargs)
    val_ds = TextAuxDataset(val_texts, X_aux_val, y_val, **ds_kwargs)
    test_ds = TextAuxDataset(test_texts, X_aux_test, y_test, **ds_kwargs)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(get_device().type == "cuda"),
    )
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return train_loader, val_loader, test_loader, n_aux


class MLPRegressor(torch.nn.Module):
    """
    MLP that predicts log_likes from concatenated text embedding (384) + auxiliary features.
    Auxiliary features get per-feature weights and biases (aux_out_i = weight_i * aux_i + bias_i),
    then [embedding, aux_transformed] is passed through the MLP.
    Architecture: per-aux linear -> Linear(input_dim, 256) -> ReLU -> Dropout(0.2) -> Linear(256, 64)
    -> ReLU -> Dropout(0.1) -> Linear(64, 1).
    """

    def __init__(
        self,
        input_dim: int,
        embed_dim: int = EMBED_DIM,
        hidden1: int = 256,
        hidden2: int = 512,
        hidden3: int = 256,
        dropout1: float = 0.2,
        dropout2: float = 0.1,
        dropout3: float = 0.05
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.n_aux = input_dim - embed_dim
        # Per-auxiliary-feature weights and biases (one weight and one bias per aux column)
        if self.n_aux > 0:
            self.aux_weights = torch.nn.Parameter(torch.ones(self.n_aux))
            self.aux_biases = torch.nn.Parameter(torch.zeros(self.n_aux))
        self.fc1 = torch.nn.Linear(input_dim, hidden1)
        self.fc2 = torch.nn.Linear(hidden1, hidden2)
        self.fc3 = torch.nn.Linear(hidden2, hidden3)
        self.fc4 = torch.nn.Linear(hidden3, 1)
        self.drop1 = torch.nn.Dropout(dropout1)
        self.drop2 = torch.nn.Dropout(dropout2)
        self.drop3 = torch.nn.Dropout(dropout3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.n_aux > 0:
            emb = x[:, : self.embed_dim]
            aux = x[:, self.embed_dim :]
            aux = aux * self.aux_weights + self.aux_biases
            x = torch.cat([emb, aux], dim=1)
        x = torch.nn.functional.relu(self.fc1(x))
        x = self.drop1(x)
        x = torch.nn.functional.relu(self.fc2(x))
        x = self.drop2(x)
        x = torch.nn.functional.relu(self.fc3(x))
        x = self.drop3(x)
        return self.fc4(x)

class TwoTowerMLPRegressor(torch.nn.Module):
    """
    Two-Tower MLP that predicts log_likes using Late Fusion.

    Tower 1 (Text): Processes the 384D text embedding to extract deep semantic patterns.
    Tower 2 (Metadata): Processes the auxiliary features (time, length, counts).
    Fusion Head: Concatenates the outputs of both towers to make the final prediction.
    """

    def __init__(
        self,
        input_dim: int,
        embed_dim: int = 384,
        # Tower 1 (Text) Hyperparameters
        text_hidden1: int = 512,
        text_hidden2: int = 256,
        text_out: int = 128,
        # Tower 2 (Auxiliary) Hyperparameters
        aux_hidden: int = 32,
        aux_out: int = 16,
        # Fusion Head Hyperparameters
        head_hidden: int = 64,
        # Regularization
        dropout_high: float = 0.2,
        dropout_low: float = 0.1
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.n_aux = input_dim - embed_dim

        # -----------------------------------------
        # TOWER 1: Text Embedding Processor
        # -----------------------------------------
        self.text_tower = nn.Sequential(
            nn.Linear(self.embed_dim, text_hidden1),
            nn.ReLU(),
            nn.Dropout(dropout_high),
            nn.Linear(text_hidden1, text_hidden2),
            nn.ReLU(),
            nn.Dropout(dropout_high),
            nn.Linear(text_hidden2, text_out),
            nn.ReLU(),
            nn.Dropout(dropout_low)
        )

        # -----------------------------------------
        # TOWER 2: Auxiliary Feature Processor
        # -----------------------------------------
        if self.n_aux > 0:
            self.aux_tower = nn.Sequential(
                nn.Linear(self.n_aux, aux_hidden),
                nn.ReLU(),
                # We use lower dropout for aux features because there are fewer
                # of them and we don't want to drop critical signals like 'time'.
                nn.Dropout(dropout_low),
                nn.Linear(aux_hidden, aux_out),
                nn.ReLU()
            )
            fusion_dim = text_out + aux_out
        else:
            # Fallback just in case no aux features are passed
            fusion_dim = text_out

        # -----------------------------------------
        # FUSION HEAD: Final Predictor
        # -----------------------------------------
        self.fusion_head = nn.Sequential(
            nn.Linear(fusion_dim, head_hidden),
            nn.ReLU(),
            nn.Dropout(dropout_low),
            nn.Linear(head_hidden, 1) # Output layer for log_likes
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Split the input tensor into text embeddings and auxiliary features
        emb = x[:, :self.embed_dim]

        # Pass text through Tower 1
        text_rep = self.text_tower(emb)
        if self.n_aux > 0:
            aux = x[:, self.embed_dim:]
            # Pass aux features through Tower 2
            aux_rep = self.aux_tower(aux)
            # Late Fusion: Concatenate the learned representations
            combined = torch.cat([text_rep, aux_rep], dim=1)
        else:
            combined = text_rep
        # Pass the fused vector through the final head
        return self.fusion_head(combined)


class TransformerMLPRegressor(torch.nn.Module):
    """
    Embedding + small transformer layer + MLP regressor.

    Input is (batch, 384 + n_aux). The first 384 dims are the text embedding, reshaped
    into a sequence and passed through transformer layers. Auxiliary features are
    combined *after* the transformer: each gets its own weight and bias (aux_out_i =
    weight_i * aux_i + bias_i), then [refined_embedding, aux_transformed] is passed
    through the MLP head.
    """

    def __init__(
        self,
        input_dim: int,
        embed_dim: int = EMBED_DIM,
        seq_len: int = 12,
        d_model: int = 32,
        nhead: int = 4,
        dim_feedforward: int = 128,
        transformer_dropout: float = 0.1,
        aux_dropout: float = 0.1,
        aux_hidden: int = 32,
        aux_out: int = 16,
        hidden1: int = 128,
        hidden2: int = 512,
        hidden3: int = 128,
        dropout1: float = 0.2,
        dropout2: float = 0.1,
        dropout3: float = 0.05,
        t_layers: int = 2,
    ):
        super().__init__()
        assert embed_dim == seq_len * d_model, "embed_dim must equal seq_len * d_model"
        n_aux = input_dim - embed_dim
        self.embed_dim = embed_dim
        self.n_aux = n_aux
        self.seq_len = seq_len
        self.d_model = d_model

        encoder_layer = torch.nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=transformer_dropout,
            batch_first=True,
            norm_first=False,
        )
        self.transformer = torch.nn.TransformerEncoder(encoder_layer, num_layers=t_layers)

        # Per-auxiliary-feature weights and biases (used after transformer, before MLP)
        if n_aux > 0:
            self.aux_tower = nn.Sequential(
                nn.Linear(self.n_aux, aux_hidden),
                nn.ReLU(),
                # We use lower dropout for aux features because there are fewer
                # of them and we don't want to drop critical signals like 'time'.
                nn.Dropout(aux_dropout),
                nn.Linear(aux_hidden, aux_out),
                nn.ReLU()
            )

        mlp_input_dim = embed_dim + (aux_out if n_aux > 0 else 0)
        self.fc1 = torch.nn.Linear(mlp_input_dim, hidden1)
        self.fc2 = torch.nn.Linear(hidden1, hidden2)
        self.fc3 = torch.nn.Linear(hidden2, hidden3)
        self.fc4 = torch.nn.Linear(hidden3, 1)
        self.drop1 = torch.nn.Dropout(dropout1)
        self.drop2 = torch.nn.Dropout(dropout2)
        self.drop3 = torch.nn.Dropout(dropout3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Split embedding and auxiliary
        emb = x[:, : self.embed_dim]
        batch = emb.size(0)
        # (batch, embed_dim) -> (batch, seq_len, d_model)
        tokens = emb.view(batch, self.seq_len, self.d_model)
        trans_out = self.transformer(tokens)
        # Flatten back to (batch, embed_dim) and add residual to original embedding
        refined = trans_out.reshape(batch, self.embed_dim)
        # Apply per-aux weights and biases, then concat with refined embedding (aux after transformer)
        if self.n_aux > 0:
            aux = x[:, self.embed_dim :]
            aux_rep = self.aux_tower(aux)
        #combined = torch.cat([emb + refined, aux_rep], dim=1)
            combined = torch.cat([refined, aux_rep], dim=1)
        else:
            combined = refined
        combined = torch.nn.functional.relu(self.fc1(combined))
        combined = self.drop1(combined)
        combined = torch.nn.functional.relu(self.fc2(combined))
        combined = self.drop2(combined)
        combined = torch.nn.functional.relu(self.fc3(combined))
        combined = self.drop3(combined)
        return self.fc4(combined)


class EndToEndTransformerRegressor(nn.Module):
    """
    End-to-end model that fine-tunes DistilBERT on raw text tokens, fuses the
    [CLS] embedding with auxiliary features, and predicts log_likes.

    Takes token IDs (from a tokenizer) instead of pre-computed embeddings.
    Use DistilBertTokenizer to tokenize raw text on the fly. For domain adaptation,
    you can optionally continue pretraining on your 77K comments before fine-tuning
    on the post-like prediction task.
    """

    def __init__(
        self,
        n_aux: int,
        transformer_name: str = "distilbert-base-uncased",
        aux_hidden: int = 32,
        aux_out: int = 16,
        head_hidden: int = 128,
        dropout_rate: float = 0.2,
        freeze_transformer: bool = False,
    ):
        super().__init__()
        if DistilBertModel is None:
            raise ImportError("transformers is required for EndToEndTransformerRegressor. pip install transformers")

        self.transformer = DistilBertModel.from_pretrained(transformer_name)
        transformer_out_dim = self.transformer.config.hidden_size  # 768
        self.n_aux = n_aux

        if freeze_transformer:
            for p in self.transformer.parameters():
                p.requires_grad = False

        if self.n_aux > 0:
            self.aux_tower = nn.Sequential(
                nn.Linear(self.n_aux, aux_hidden),
                nn.ReLU(),
                nn.Linear(aux_hidden, aux_out),
                nn.ReLU(),
            )
            fusion_dim = transformer_out_dim + aux_out
        else:
            self.aux_tower = None
            fusion_dim = transformer_out_dim

        self.fusion_head = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(fusion_dim, head_hidden),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(head_hidden, 1),
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        aux_features: torch.Tensor,
    ) -> torch.Tensor:
        transformer_outputs = self.transformer(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        cls_embedding = transformer_outputs.last_hidden_state[:, 0, :]

        if self.n_aux > 0 and self.aux_tower is not None:
            aux_rep = self.aux_tower(aux_features)
            combined = torch.cat([cls_embedding, aux_rep], dim=1)
        else:
            combined = cls_embedding

        return self.fusion_head(combined)


# ---------------------------------------------------------------------------
# MLM Dataset for DAPT / TAPT
# ---------------------------------------------------------------------------


class MLMTextDataset(Dataset):
    """Pre-tokenized dataset for Masked Language Modeling.

    Tokenizes all texts at init time and stores input_ids + attention_mask.
    Dynamic masking is applied per-batch via DataCollatorForLanguageModeling
    passed as collate_fn to the DataLoader.
    """

    def __init__(self, texts: List[str], tokenizer, max_length: int = 128):
        print(f"  Tokenizing {len(texts)} texts for MLM (max_length={max_length})...")
        enc = tokenizer(
            texts,
            padding="max_length",
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        self.input_ids = enc["input_ids"]
        self.attention_mask = enc["attention_mask"]

    def __len__(self) -> int:
        return self.input_ids.size(0)

    def __getitem__(self, idx: int):
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
        }


# ---------------------------------------------------------------------------
# BERT Regression Model (backbone + optional aux tower + MLP head)
# ---------------------------------------------------------------------------


class BERTRegressionModel(nn.Module):
    """BERT backbone fused with optional auxiliary features and an MLP regression head.

    Used as the supervised model in Stage 3 of BERTPipeline.  The backbone's
    weights come from the domain/task-adapted BertForMaskedLM (.bert attribute)
    after Stages 1-2.  When ``bert_model`` is provided (e.g. from the pipeline),
    it is used directly; otherwise a fresh pretrained BERT is loaded from
    ``bert_model_name``.
    """

    def __init__(
        self,
        n_aux: int = 0,
        head_hidden: int = 256,
        head_hidden2: int = 128,
        head_hidden3: Optional[int] = 64,
        head_dropout: float = 0.2,
        aux_hidden: int = 32,
        aux_out: int = 16,
        bert_model: Optional[nn.Module] = None,
        bert_model_name: str = "bert-base-uncased",
    ):
        super().__init__()
        if BertModel is None:
            raise ImportError("transformers is required. pip install transformers")

        if bert_model is not None:
            self.bert = bert_model
        else:
            self.bert = BertModel.from_pretrained(bert_model_name)

        hidden_size = self.bert.config.hidden_size
        self.n_aux = n_aux

        if n_aux > 0:
            self.aux_tower = nn.Sequential(
                nn.Linear(n_aux, aux_hidden),
                nn.ReLU(),
                nn.Linear(aux_hidden, aux_out),
                nn.ReLU(),
            )
            fusion_dim = hidden_size + aux_out
        else:
            self.aux_tower = None
            fusion_dim = hidden_size

        if head_hidden3 is not None:
            self.regression_head = nn.Sequential(
                nn.Dropout(head_dropout),
                nn.Linear(fusion_dim, head_hidden),
                nn.GELU(),
                nn.Dropout(head_dropout),
                nn.Linear(head_hidden, head_hidden2),
                nn.GELU(),
                nn.Dropout(head_dropout),
                nn.Linear(head_hidden2, head_hidden3),
                nn.GELU(),
                nn.Dropout(head_dropout),
                nn.Linear(head_hidden3, 1),
            )
        else:
            # Legacy two-hidden-layer head
            self.regression_head = nn.Sequential(
                nn.Dropout(head_dropout),
                nn.Linear(fusion_dim, head_hidden),
                nn.GELU(),
                nn.Dropout(head_dropout),
                nn.Linear(head_hidden, head_hidden2),
                nn.GELU(),
                nn.Dropout(head_dropout),
                nn.Linear(head_hidden2, 1),
            )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        aux_features: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)

        token_embeddings = outputs.last_hidden_state
        mask_expanded = attention_mask.unsqueeze(-1).float()
        sum_embeddings = (token_embeddings * mask_expanded).sum(dim=1)
        sum_mask = mask_expanded.sum(dim=1).clamp(min=1e-9)
        pooled = sum_embeddings / sum_mask

        if self.n_aux > 0 and self.aux_tower is not None and aux_features is not None:
            aux_rep = self.aux_tower(aux_features)
            combined = torch.cat([pooled, aux_rep], dim=1)
        else:
            combined = pooled

        return self.regression_head(combined)


class BERTClassificationModel(nn.Module):
    """BERT backbone fused with optional auxiliary features and an MLP classification head.

    When binary_output=False: outputs raw logits for num_classes; apply softmax/argmax externally.
    When binary_output=True: outputs a single logit; apply sigmoid and threshold at 0.5 to get 0 or 1.
    """

    def __init__(
        self,
        num_classes: int = 5,
        n_aux: int = 0,
        head_hidden: int = 256,
        head_hidden2: int = 128,
        head_hidden3: Optional[int] = 64,
        head_dropout: float = 0.2,
        aux_hidden: int = 32,
        aux_out: int = 16,
        bert_model: Optional[nn.Module] = None,
        bert_model_name: str = "bert-base-uncased",
        binary_output: bool = False,
    ):
        super().__init__()
        if BertModel is None:
            raise ImportError("transformers is required. pip install transformers")

        if bert_model is not None:
            self.bert = bert_model
        else:
            self.bert = BertModel.from_pretrained(bert_model_name)

        hidden_size = self.bert.config.hidden_size
        self.n_aux = n_aux
        self.num_classes = num_classes
        self.binary_output = binary_output
        out_dim = 1 if binary_output else num_classes

        if n_aux > 0:
            self.aux_tower = nn.Sequential(
                nn.Linear(n_aux, aux_hidden),
                nn.ReLU(),
                nn.Linear(aux_hidden, aux_out),
                nn.ReLU(),
            )
            fusion_dim = hidden_size + aux_out
        else:
            self.aux_tower = None
            fusion_dim = hidden_size

        if head_hidden3 is not None:
            self.classification_head = nn.Sequential(
                nn.Dropout(head_dropout),
                nn.Linear(fusion_dim, head_hidden),
                nn.GELU(),
                nn.Dropout(head_dropout),
                nn.Linear(head_hidden, head_hidden2),
                nn.GELU(),
                nn.Dropout(head_dropout),
                nn.Linear(head_hidden2, head_hidden3),
                nn.GELU(),
                nn.Dropout(head_dropout),
                nn.Linear(head_hidden3, out_dim),
            )
        else:
            # Legacy two-hidden-layer head
            self.classification_head = nn.Sequential(
                nn.Dropout(head_dropout),
                nn.Linear(fusion_dim, head_hidden),
                nn.GELU(),
                nn.Dropout(head_dropout),
                nn.Linear(head_hidden, head_hidden2),
                nn.GELU(),
                nn.Dropout(head_dropout),
                nn.Linear(head_hidden2, out_dim),
            )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        aux_features: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)

        token_embeddings = outputs.last_hidden_state
        mask_expanded = attention_mask.unsqueeze(-1).float()
        sum_embeddings = (token_embeddings * mask_expanded).sum(dim=1)
        sum_mask = mask_expanded.sum(dim=1).clamp(min=1e-9)
        pooled = sum_embeddings / sum_mask

        if self.n_aux > 0 and self.aux_tower is not None and aux_features is not None:
            aux_rep = self.aux_tower(aux_features)
            combined = torch.cat([pooled, aux_rep], dim=1)
        else:
            combined = pooled

        return self.classification_head(combined)


def create_end2end_optimizer(
    model: EndToEndTransformerRegressor,
    transformer_lr: float = 2e-5,
    head_lr: float = 1e-3,
    weight_decay: float = 0.01,
) -> torch.optim.Optimizer:
    """
    AdamW with differential learning rates for EndToEndTransformerRegressor.

    Use a tiny lr for the pre-trained transformer to avoid catastrophic forgetting;
    use normal lr for the aux_tower and fusion_head. Required for effective fine-tuning.
    """
    param_groups = [
        {"params": model.transformer.parameters(), "lr": transformer_lr},
        {"params": model.fusion_head.parameters(), "lr": head_lr},
    ]
    if model.n_aux > 0 and model.aux_tower is not None:
        param_groups.append({"params": model.aux_tower.parameters(), "lr": head_lr})
    return torch.optim.AdamW(param_groups, weight_decay=weight_decay)


def create_model(
    input_dim: int,
    device: Optional[torch.device] = None,
    model_type: str = "mlp",
    freeze_transformer: bool = False,
) -> Union[MLPRegressor, TwoTowerMLPRegressor, TransformerMLPRegressor, EndToEndTransformerRegressor, BERTRegressionModel]:
    """
    Build model and move to device.

    For model_type "end2end", input_dim is interpreted as n_aux (number of
    auxiliary features); the model expects (input_ids, attention_mask, aux_features).
    Set freeze_transformer=True to use DistilBERT as a frozen feature extractor
    (much faster on CPU; only trains the fusion head and aux tower).

    For model_type "bert_pipeline", use BERTPipeline instead — this factory only
    creates a standalone BERTRegressionModel with a fresh pretrained backbone.
    """
    if device is None:
        device = get_device()
    if model_type == "transformer":
        model = TransformerMLPRegressor(input_dim=input_dim)
    elif model_type == "twotower":
        model = TwoTowerMLPRegressor(input_dim=input_dim)
    elif model_type == "end2end":
        model = EndToEndTransformerRegressor(n_aux=input_dim, freeze_transformer=freeze_transformer)
    elif model_type == "bert_pipeline":
        model = BERTRegressionModel(n_aux=input_dim)
    else:
        model = MLPRegressor(input_dim=input_dim)
    return model.to(device)


def get_model_class_for_checkpoint(
    model_type: str,
) -> Type[Union[MLPRegressor, TwoTowerMLPRegressor, TransformerMLPRegressor, EndToEndTransformerRegressor, BERTRegressionModel]]:
    """Return the model class to load from a checkpoint (for evaluate.py)."""
    if model_type == "transformer":
        return TransformerMLPRegressor
    elif model_type == "twotower":
        return TwoTowerMLPRegressor
    elif model_type == "end2end":
        return EndToEndTransformerRegressor
    elif model_type == "bert_pipeline":
        return BERTRegressionModel
    return MLPRegressor


# ---------------------------------------------------------------------------
# BERT Pipeline: DAPT → TAPT → Supervised Regression
# ---------------------------------------------------------------------------


@dataclass
class BERTPipelineConfig:
    """Config for the three-stage BERT training pipeline."""

    base_model_name: str = "bert-base-uncased"
    max_length: int = 128

    # Stage 1 – DAPT (Domain-Adaptive Pre-Training)
    dapt_epochs: int = 3
    dapt_batch_size: int = 16
    dapt_lr: float = 5e-5
    mlm_probability: float = 0.15

    # Stage 2 – TAPT (Task-Adaptive Pre-Training)
    tapt_epochs: int = 5
    tapt_batch_size: int = 16
    tapt_lr: float = 5e-5

    # Stage 3A – Supervised (frozen backbone)
    sup_frozen_epochs: int = 10
    sup_frozen_batch_size: int = 16
    sup_frozen_lr: float = 1e-3

    # Stage 3B – Supervised (unfrozen backbone)
    sup_unfrozen_epochs: int = 20
    sup_unfrozen_batch_size: int = 16
    sup_unfrozen_lr: float = 1e-5
    sup_patience: int = 7
    unfreeze_strategy: str = "all"   # "all" or "top_k"
    unfreeze_top_k: int = 4

    # Regression head architecture
    n_aux: int = 0
    head_hidden: int = 256
    head_hidden2: int = 128
    head_hidden3: int = 64
    head_dropout: float = 0.2
    aux_hidden: int = 32
    aux_out: int = 16

    # Checkpointing / resume
    ckpt_dir: str = ""
    keep_intermediates: bool = False
    max_stage_ckpts: int = 0


@dataclass
class BERTClassificationPipelineConfig(BERTPipelineConfig):
    """Config for the classification variant of the BERT pipeline."""

    num_classes: int = 5
    class_boundaries: Tuple[int, ...] = (0, 10, 27, 63)
    binary_threshold: Optional[int] = None  # When set, model outputs single logit (sigmoid -> 0 or 1)


class BERTPipeline:
    """Three-stage BERT regression pipeline (DAPT → TAPT → supervised)."""

    def __init__(
        self,
        config: Optional[BERTPipelineConfig] = None,
        device: Optional[torch.device] = None,
    ):
        if AutoTokenizer is None or BertForMaskedLM is None:
            raise ImportError(
                "transformers is required for BERTPipeline. pip install transformers"
            )
        self.config = config or BERTPipelineConfig()
        if not self.config.ckpt_dir:
            self.config.ckpt_dir = str(PREDICTOR_DIR / "checkpoints")
        self.device = device or get_device()
        self.tokenizer = AutoTokenizer.from_pretrained(self.config.base_model_name)
        self._mlm_model: Optional[nn.Module] = None
        self._regression_model: Optional[BERTRegressionModel] = None
        self._classification_model: Optional[BERTClassificationModel] = None

    # ------------------------------------------------------------------
    # Data helpers
    # ------------------------------------------------------------------

    @staticmethod
    def load_corpus_from_db(
        db_path: Union[str, Path],
    ) -> Tuple[List[str], List[str]]:
        """Return (post_texts, comment_texts) from the SQLite database."""
        import sqlite3

        conn = sqlite3.connect(str(db_path))
        posts = pd.read_sql_query(
            "SELECT text FROM posts WHERE text IS NOT NULL AND text != ''", conn
        )
        comments = pd.read_sql_query(
            "SELECT text FROM comments WHERE text IS NOT NULL AND text != ''", conn
        )
        conn.close()
        return (
            posts["text"].astype(str).tolist(),
            comments["text"].astype(str).tolist(),
        )

    def _create_mlm_dataloader(
        self, texts: List[str], batch_size: int
    ) -> DataLoader:
        """Build a DataLoader with dynamic MLM masking."""
        dataset = MLMTextDataset(texts, self.tokenizer, self.config.max_length)
        collator = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm=True,
            mlm_probability=self.config.mlm_probability,
        )
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=collator,
            num_workers=0,
            pin_memory=(self.device.type == "cuda"),
        )

    def _build_supervised_dataloaders(
        self, prepared_dir: Path, batch_size: int
    ) -> Tuple[DataLoader, DataLoader, DataLoader, int]:
        """Build train/val/test DataLoaders for supervised regression."""
        return build_end2end_dataloaders(
            prepared_dir,
            batch_size=batch_size,
            tokenizer_name=self.config.base_model_name,
            max_length=self.config.max_length,
        )

    # ------------------------------------------------------------------
    # Checkpoint helpers
    # ------------------------------------------------------------------

    _STAGE_ORDER = ("dapt", "tapt", "frozen", "unfrozen")

    def _configured_epochs(self, stage_name: str) -> int:
        """Return the configured number of epochs for *stage_name*."""
        return {
            "dapt": self.config.dapt_epochs,
            "tapt": self.config.tapt_epochs,
            "frozen": self.config.sup_frozen_epochs,
            "unfrozen": self.config.sup_unfrozen_epochs,
        }[stage_name]

    def _epoch_dirname(self, stage_name: str, epoch: int) -> str:
        """Directory name for a single epoch checkpoint.

        Encodes the stage, epoch number, and (for unfrozen) the unfreeze
        strategy so different experiments never collide.
        """
        if stage_name == "unfrozen":
            strat = (
                f"topk{self.config.unfreeze_top_k}"
                if self.config.unfreeze_strategy == "top_k"
                else "all"
            )
            return f"unfrozen_e{epoch}_{strat}"
        return f"{stage_name}_e{epoch}"

    @staticmethod
    def _state_dict_is_mlm(state_dict: Optional[dict]) -> bool:
        """True if state_dict is from BertForMaskedLM; False if regression/supervised checkpoint."""
        if not state_dict:
            return False
        if "regression_head.1.weight" in state_dict or "aux_tower.0.weight" in state_dict:
            return False
        if "cls.predictions.bias" in state_dict or "cls.predictions.decoder.weight" in state_dict:
            return True
        return "bert.encoder.layer.0.attention.self.query.weight" in state_dict

    def _stage_parent(self, stage_name: str) -> Path:
        """Parent directory where this stage's per-epoch dirs are created.

        Each upstream stage contributes its *configured* final epoch as a
        level in the path hierarchy::

            checkpoints/                               ← DAPT epochs live here
            checkpoints/dapt_e3/                       ← TAPT epochs live here
            checkpoints/dapt_e3/tapt_e2/               ← frozen epochs live here
            checkpoints/dapt_e3/tapt_e2/frozen_e10/    ← unfrozen epochs live here

        Because every upstream epoch is its own directory, two experiments
        that share the same DAPT epochs reuse the ``dapt_e*`` directories.
        Changing ``--dapt-epochs`` from 3 to 2 redirects TAPT into
        ``dapt_e2/`` without touching ``dapt_e3/``.
        """
        base = Path(self.config.ckpt_dir)
        idx = self._STAGE_ORDER.index(stage_name)
        for i in range(idx):
            upstream = self._STAGE_ORDER[i]
            base = base / self._epoch_dirname(
                upstream, self._configured_epochs(upstream)
            )
        return base

    def _epoch_dir(
        self, stage_name: str, epoch: int, create: bool = False,
    ) -> Path:
        """Full path to the directory for a specific epoch of a stage."""
        d = self._stage_parent(stage_name) / self._epoch_dirname(
            stage_name, epoch
        )
        if create:
            d.mkdir(parents=True, exist_ok=True)
        return d

    def _is_stage_complete(self, stage_name: str) -> bool:
        """True when the final configured epoch's dir is marked done.

        Checks for both ``_completed`` (all epochs ran) and ``_finalized``
        (early stopping saved the best state here for downstream use).
        """
        target = self._configured_epochs(stage_name)
        d = self._epoch_dir(stage_name, target)
        return (d / "_completed").exists() or (d / "_finalized").exists()

    def _latest_completed_epoch(
        self, stage_name: str,
    ) -> Optional[Tuple[int, Path]]:
        """Return ``(epoch, checkpoint_path)`` for the highest completed epoch.

        Scans the stage's parent directory for per-epoch dirs that have a
        ``_completed`` marker and returns the one with the highest epoch
        number.  Only considers epochs up to the current configured count
        so that checkpoints from a *different* experiment (e.g. a previous
        run with more DAPT epochs) are not mistakenly used for resume.

        Returns *None* if no completed epoch exists within the configured
        range.
        """
        import re
        parent = self._stage_parent(stage_name)
        if not parent.exists():
            return None
        target = self._configured_epochs(stage_name)
        best_epoch = 0
        best_path: Optional[Path] = None
        for d in parent.iterdir():
            if not d.is_dir() or not (d / "_completed").exists():
                continue
            m = re.match(
                r"^" + re.escape(stage_name) + r"_e(\d+)", d.name
            )
            if not m:
                continue
            ep = int(m.group(1))
            if ep > target:
                continue
            if d.name != self._epoch_dirname(stage_name, ep):
                continue
            if ep > best_epoch:
                best_epoch = ep
                best_path = d / "checkpoint.pt"
        return (best_epoch, best_path) if best_path else None

    def _save_epoch_ckpt(
        self, stage_name: str, epoch: int, data: dict,
    ) -> None:
        """Save a checkpoint into the epoch's own directory and mark it done."""
        d = self._epoch_dir(stage_name, epoch, create=True)
        path = d / "checkpoint.pt"
        torch.save(data, path)
        (d / "_completed").touch()
        size_mb = path.stat().st_size / (1024 * 1024)
        print(f"    Checkpoint saved: {path} ({size_mb:.0f} MB)")
        self._prune_epoch_dirs(stage_name)

    def _prune_epoch_dirs(self, stage_name: str) -> None:
        """Remove old per-epoch directories if *max_stage_ckpts* > 0.

        Directories that contain downstream sub-experiments (nested
        subdirectories) are never pruned.
        """
        import re
        import shutil

        limit = self.config.max_stage_ckpts
        if limit <= 0:
            return
        parent = self._stage_parent(stage_name)
        epoch_dirs: list = []
        for d in parent.iterdir():
            if not d.is_dir() or not (d / "_completed").exists():
                continue
            m = re.match(
                r"^" + re.escape(stage_name) + r"_e(\d+)", d.name
            )
            if not m:
                continue
            ep = int(m.group(1))
            if d.name != self._epoch_dirname(stage_name, ep):
                continue
            epoch_dirs.append((ep, d))
        epoch_dirs.sort()
        if len(epoch_dirs) > limit:
            for _, stale in epoch_dirs[:-limit]:
                has_nested = any(c.is_dir() for c in stale.iterdir())
                if not has_nested:
                    shutil.rmtree(stale)
                    print(f"    Pruned old checkpoint: {stale}")

    def _finalize_supervised_stage(
        self,
        stage_name: str,
        best_state: Optional[dict],
        best_val_rmse: float,
        last_epoch: int,
    ) -> None:
        """Ensure the target-epoch dir exists with the best model state.

        For supervised stages that early-stop before the configured epoch
        count, this creates the final epoch dir with the best weights so
        that ``_is_stage_complete`` returns *True* and downstream stages
        can locate the output.

        If all configured epochs ran, the last ``_save_epoch_ckpt`` call
        already handled everything, so this is a no-op.
        """
        target = self._configured_epochs(stage_name)
        if last_epoch >= target:
            return
        if best_state is None:
            return
        d = self._epoch_dir(stage_name, target, create=True)
        ckpt_path = d / "checkpoint.pt"
        if not ckpt_path.exists():
            torch.save(
                {
                    "stage": stage_name,
                    "model_state_dict": best_state,
                    "best_state_dict": best_state,
                    "best_val_rmse": best_val_rmse,
                    "early_stopped_at_epoch": last_epoch,
                },
                ckpt_path,
            )
            size_mb = ckpt_path.stat().st_size / (1024 * 1024)
            print(
                f"    Finalized {stage_name} (early stopped at epoch "
                f"{last_epoch}): {ckpt_path} ({size_mb:.0f} MB)"
            )
        if not (d / "_finalized").exists():
            (d / "_finalized").touch()

    def _cleanup_intermediates(self) -> None:
        """Remove per-epoch checkpoint directories for the current config.

        Walks from the leaf stage (unfrozen) to the root (dapt).
        Directories with nested sub-experiments are preserved; only
        checkpoint files and empty directories are removed.
        """
        import shutil

        for stage in reversed(self._STAGE_ORDER):
            parent = self._stage_parent(stage)
            if not parent.exists():
                continue
            prefix = stage + "_e"
            for d in sorted(parent.iterdir()):
                if not d.is_dir() or not d.name.startswith(prefix):
                    continue
                has_nested = any(c.is_dir() for c in d.iterdir())
                if has_nested:
                    for f in d.iterdir():
                        if f.is_file():
                            f.unlink()
                    print(
                        f"  Cleaned up files in {d} "
                        f"(kept dir for nested experiments)"
                    )
                else:
                    shutil.rmtree(d)
                    print(f"  Cleaned up {d}")

    # ------------------------------------------------------------------
    # Stage 1: DAPT
    # ------------------------------------------------------------------

    def run_dapt(
        self,
        post_texts: List[str],
        comment_texts: List[str],
        epochs: Optional[int] = None,
        batch_size: Optional[int] = None,
        lr: Optional[float] = None,
    ) -> None:
        """Stage 1 – Domain-Adaptive Pre-Training via MLM on all posts + comments."""
        cfg = self.config
        epochs = epochs if epochs is not None else cfg.dapt_epochs
        batch_size = batch_size if batch_size is not None else cfg.dapt_batch_size
        lr = lr if lr is not None else cfg.dapt_lr

        if self._mlm_model is None:
            self._mlm_model = BertForMaskedLM.from_pretrained(cfg.base_model_name)
        self._mlm_model.to(self.device)

        if epochs == 0:
            print("=== Stage 1: DAPT — 0 epochs (skipped) ===")
            if not self._is_stage_complete("dapt"):
                self._save_epoch_ckpt("dapt", 0, {
                    "stage": "dapt", "epoch": 0, "total_epochs": 0,
                    "model_state_dict": {
                        k: v.cpu().clone()
                        for k, v in self._mlm_model.state_dict().items()
                    },
                    "optimizer_state_dict": {},
                    "avg_loss": 0.0,
                })
            return

        all_texts = post_texts + comment_texts
        print(
            f"=== Stage 1: DAPT — MLM on {len(post_texts):,} posts + "
            f"{len(comment_texts):,} comments ({len(all_texts):,} total) ==="
        )

        start_epoch = 1
        opt_state: Optional[dict] = None
        sched_state: Optional[dict] = None
        resume = self._latest_completed_epoch("dapt")
        if resume and not self._is_stage_complete("dapt"):
            epoch_num, ckpt_path = resume
            ckpt = torch.load(ckpt_path, map_location=self.device)
            self._mlm_model.load_state_dict(ckpt["model_state_dict"])
            opt_state = ckpt["optimizer_state_dict"]
            sched_state = ckpt.get("scheduler_state_dict")
            start_epoch = epoch_num + 1
            print(f"  Resuming DAPT from epoch {start_epoch}")

        loader = self._create_mlm_dataloader(all_texts, batch_size)
        self._train_mlm(
            loader, epochs, lr, stage_name="DAPT",
            start_epoch=start_epoch, optimizer_state_dict=opt_state,
            scheduler_state_dict=sched_state,
        )
        print("DAPT complete.\n")

    # ------------------------------------------------------------------
    # Stage 2: TAPT
    # ------------------------------------------------------------------

    def run_tapt(
        self,
        post_texts: List[str],
        epochs: Optional[int] = None,
        batch_size: Optional[int] = None,
        lr: Optional[float] = None,
    ) -> None:
        """Stage 2 – Task-Adaptive Pre-Training via MLM on posts only (labels stripped)."""
        cfg = self.config
        epochs = epochs if epochs is not None else cfg.tapt_epochs
        batch_size = batch_size if batch_size is not None else cfg.tapt_batch_size
        lr = lr if lr is not None else cfg.tapt_lr

        if self._mlm_model is None:
            self._mlm_model = BertForMaskedLM.from_pretrained(cfg.base_model_name)
        self._mlm_model.to(self.device)

        if epochs == 0:
            print("=== Stage 2: TAPT — 0 epochs (skipped) ===")
            if not self._is_stage_complete("tapt"):
                self._save_epoch_ckpt("tapt", 0, {
                    "stage": "tapt", "epoch": 0, "total_epochs": 0,
                    "model_state_dict": {
                        k: v.cpu().clone()
                        for k, v in self._mlm_model.state_dict().items()
                    },
                    "optimizer_state_dict": {},
                    "avg_loss": 0.0,
                })
            return

        print(f"=== Stage 2: TAPT — MLM on {len(post_texts):,} posts ===")

        start_epoch = 1
        opt_state: Optional[dict] = None
        sched_state: Optional[dict] = None
        resume = self._latest_completed_epoch("tapt")
        if resume and not self._is_stage_complete("tapt"):
            epoch_num, ckpt_path = resume
            ckpt = torch.load(ckpt_path, map_location=self.device)
            self._mlm_model.load_state_dict(ckpt["model_state_dict"])
            opt_state = ckpt["optimizer_state_dict"]
            sched_state = ckpt.get("scheduler_state_dict")
            start_epoch = epoch_num + 1
            print(f"  Resuming TAPT from epoch {start_epoch}")

        loader = self._create_mlm_dataloader(post_texts, batch_size)
        self._train_mlm(
            loader, epochs, lr, stage_name="TAPT",
            start_epoch=start_epoch, optimizer_state_dict=opt_state,
            scheduler_state_dict=sched_state,
        )
        print("TAPT complete.\n")

    # ------------------------------------------------------------------
    # Shared MLM training loop
    # ------------------------------------------------------------------

    def _train_mlm(
        self,
        dataloader: DataLoader,
        epochs: int,
        lr: float,
        stage_name: str = "MLM",
        start_epoch: int = 1,
        optimizer_state_dict: Optional[dict] = None,
        scheduler_state_dict: Optional[dict] = None,
    ) -> None:
        """AdamW training loop shared by DAPT and TAPT.

        Saves a checkpoint after every epoch to ``<ckpt_dir>/<stage>/epoch_NNN.pt``
        and marks the stage complete when all epochs finish.  If interrupted, the
        stage is left incomplete so the next ``run_pipeline`` call resumes from
        the last saved epoch.
        """
        import time

        stage_key = stage_name.lower()
        model = self._mlm_model
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        if optimizer_state_dict is not None:
            optimizer.load_state_dict(optimizer_state_dict)
        n_batches = len(dataloader)

        total_steps = n_batches * epochs
        warmup_steps = int(0.1 * total_steps)
        scheduler = self._create_scheduler(optimizer, total_steps, warmup_steps)
        if scheduler_state_dict is not None:
            scheduler.load_state_dict(scheduler_state_dict)

        try:
            model.train()
            for epoch in range(start_epoch, epochs + 1):
                total_loss = 0.0
                epoch_start = time.time()
                for batch_idx, batch in enumerate(dataloader, 1):
                    input_ids = batch["input_ids"].to(self.device)
                    attention_mask = batch["attention_mask"].to(self.device)
                    labels = batch["labels"].to(self.device)

                    outputs = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=labels,
                    )
                    loss = outputs.loss

                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    scheduler.step()
                    total_loss += loss.item()

                    if batch_idx % 100 == 0 or batch_idx == 1:
                        elapsed = time.time() - epoch_start
                        eta = elapsed / batch_idx * (n_batches - batch_idx)
                        cur_lr = optimizer.param_groups[0]["lr"]
                        print(
                            f"  [{stage_name}] batch {batch_idx}/{n_batches}  "
                            f"loss={loss.item():.4f}  lr={cur_lr:.2e}  "
                            f"elapsed={elapsed:.0f}s  eta={eta:.0f}s",
                            flush=True,
                        )

                avg_loss = total_loss / n_batches
                epoch_time = time.time() - epoch_start
                print(
                    f"  [{stage_name}] Epoch {epoch}/{epochs} ({epoch_time:.0f}s): "
                    f"avg_loss={avg_loss:.4f}"
                )

                self._save_epoch_ckpt(stage_key, epoch, {
                    "stage": stage_key,
                    "epoch": epoch,
                    "total_epochs": epochs,
                    "model_state_dict": {
                        k: v.cpu().clone() for k, v in model.state_dict().items()
                    },
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "avg_loss": avg_loss,
                })

        except KeyboardInterrupt:
            print(f"  [{stage_name}] Interrupted — resume from last checkpoint.")
            raise

    # ------------------------------------------------------------------
    # Stage 3: Supervised regression (two-phase)
    # ------------------------------------------------------------------

    def _build_regression_model(self) -> None:
        """Transfer the adapted BERT backbone into a BERTRegressionModel."""
        cfg = self.config
        if self._mlm_model is not None:
            backbone = self._mlm_model.bert
        else:
            backbone = BertModel.from_pretrained(cfg.base_model_name)

        self._regression_model = BERTRegressionModel(
            n_aux=cfg.n_aux,
            head_hidden=cfg.head_hidden,
            head_hidden2=cfg.head_hidden2,
            head_hidden3=cfg.head_hidden3,
            head_dropout=cfg.head_dropout,
            aux_hidden=cfg.aux_hidden,
            aux_out=cfg.aux_out,
            bert_model=backbone,
        )
        self._regression_model.to(self.device)

    def _apply_unfreeze_strategy(self, model: BERTRegressionModel) -> None:
        """Unfreeze BERT layers according to ``config.unfreeze_strategy``."""
        cfg = self.config
        if cfg.unfreeze_strategy == "top_k":
            k = cfg.unfreeze_top_k
            encoder_layers = model.bert.encoder.layer
            n_layers = len(encoder_layers)
            for i, layer in enumerate(encoder_layers):
                if i >= n_layers - k:
                    for p in layer.parameters():
                        p.requires_grad = True
            if hasattr(model.bert, "pooler") and model.bert.pooler is not None:
                for p in model.bert.pooler.parameters():
                    p.requires_grad = True
        else:
            for p in model.bert.parameters():
                p.requires_grad = True

    @staticmethod
    def _create_scheduler(
        optimizer: torch.optim.Optimizer,
        total_steps: int,
        warmup_steps: int,
    ):
        """Linear warmup then cosine decay to 0."""
        from torch.optim.lr_scheduler import LambdaLR
        import math

        def lr_lambda(current_step: int) -> float:
            if current_step < warmup_steps:
                return float(current_step) / max(1, warmup_steps)
            progress = float(current_step - warmup_steps) / max(
                1, total_steps - warmup_steps
            )
            return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

        return LambdaLR(optimizer, lr_lambda)

    def _make_unfrozen_optimizer(
        self, model: BERTRegressionModel, unfrozen_lr: float
    ) -> torch.optim.Optimizer:
        """Build AdamW with differential LR for the unfrozen phase."""
        bert_params = [p for p in model.bert.parameters() if p.requires_grad]
        head_params = list(model.regression_head.parameters())
        param_groups: list = [
            {"params": bert_params, "lr": unfrozen_lr},
            {"params": head_params, "lr": unfrozen_lr * 10},
        ]
        if model.n_aux > 0 and model.aux_tower is not None:
            param_groups.append(
                {"params": list(model.aux_tower.parameters()), "lr": unfrozen_lr * 10}
            )
        return torch.optim.AdamW(param_groups, weight_decay=0.01)

    def run_supervised(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        frozen_epochs: Optional[int] = None,
        frozen_lr: Optional[float] = None,
        unfrozen_epochs: Optional[int] = None,
        unfrozen_lr: Optional[float] = None,
        patience: Optional[int] = None,
    ) -> None:
        """Stage 3 – Two-phase supervised regression fine-tuning.

        Phase A freezes BERT and trains the MLP head only.
        Phase B unfreezes BERT (per unfreeze_strategy) and fine-tunes everything.
        Both phases save per-epoch checkpoints and can resume from an interruption.
        """
        cfg = self.config
        frozen_epochs = frozen_epochs if frozen_epochs is not None else cfg.sup_frozen_epochs
        frozen_lr = frozen_lr if frozen_lr is not None else cfg.sup_frozen_lr
        unfrozen_epochs = unfrozen_epochs if unfrozen_epochs is not None else cfg.sup_unfrozen_epochs
        unfrozen_lr = unfrozen_lr if unfrozen_lr is not None else cfg.sup_unfrozen_lr
        patience = patience if patience is not None else cfg.sup_patience

        if self._regression_model is None:
            self._build_regression_model()

        model = self._regression_model
        criterion = nn.MSELoss()
        n_total = sum(p.numel() for p in model.parameters())

        # ---- Phase A: Frozen backbone, train head only ----
        if not self._is_stage_complete("frozen"):
            print(
                f"=== Stage 3A: Frozen BERT — training regression head "
                f"({frozen_epochs} epochs, lr={frozen_lr}) ==="
            )
            for p in model.bert.parameters():
                p.requires_grad = False

            start_epoch = 1
            opt_state: Optional[dict] = None
            best_rmse_init = float("inf")
            best_st_init: Optional[dict] = None
            no_improve_init = 0

            resume = self._latest_completed_epoch("frozen")
            if resume:
                epoch_num, ckpt_path = resume
                ckpt = torch.load(ckpt_path, map_location="cpu")
                model.load_state_dict(ckpt["model_state_dict"])
                model.to(self.device)
                for p in model.bert.parameters():
                    p.requires_grad = False
                opt_state = ckpt["optimizer_state_dict"]
                start_epoch = epoch_num + 1
                best_rmse_init = ckpt.get("best_val_rmse", float("inf"))
                best_st_init = ckpt.get("best_state_dict")
                no_improve_init = ckpt.get("epochs_no_improve", 0)
                print(f"  Resuming Stage 3A from epoch {start_epoch}")

            trainable = [p for p in model.parameters() if p.requires_grad]
            n_trainable = sum(p.numel() for p in trainable)
            print(f"  Training {n_trainable:,} params (of {n_total:,} total)")

            optimizer_a = torch.optim.Adam(trainable, lr=frozen_lr)
            if opt_state is not None:
                optimizer_a.load_state_dict(opt_state)

            total_steps = len(train_loader) * frozen_epochs
            warmup_steps = int(0.1 * total_steps)
            scheduler_a = self._create_scheduler(
                optimizer_a, total_steps, warmup_steps
            )
            if resume and "scheduler_state_dict" in ckpt:
                scheduler_a.load_state_dict(ckpt["scheduler_state_dict"])

            best_state = self._train_supervised_loop(
                model, train_loader, val_loader, optimizer_a, criterion,
                epochs=frozen_epochs, patience=patience, phase_name="3A-Frozen",
                stage_key="frozen", start_epoch=start_epoch,
                best_val_rmse_init=best_rmse_init, best_state_init=best_st_init,
                epochs_no_improve_init=no_improve_init,
                scheduler=scheduler_a,
            )
            if best_state is not None:
                model.load_state_dict(best_state)
        else:
            print("=== Stage 3A: Frozen — already complete, loading best state ===")
            target = self._configured_epochs("frozen")
            ckpt_path = self._epoch_dir("frozen", target) / "checkpoint.pt"
            if ckpt_path.exists():
                ckpt = torch.load(ckpt_path, map_location="cpu")
                best_st = ckpt.get("best_state_dict")
                model.load_state_dict(best_st if best_st else ckpt["model_state_dict"])
                model.to(self.device)

        # ---- Phase B: Unfreeze backbone ----
        if not self._is_stage_complete("unfrozen"):
            self._apply_unfreeze_strategy(model)
            strategy_desc = (
                f"top {cfg.unfreeze_top_k}" if cfg.unfreeze_strategy == "top_k" else "ALL"
            )
            print(
                f"=== Stage 3B: Unfreezing {strategy_desc} BERT layers "
                f"({unfrozen_epochs} epochs, lr={unfrozen_lr}) ==="
            )

            start_epoch = 1
            opt_state = None
            best_rmse_init = float("inf")
            best_st_init = None
            no_improve_init = 0

            resume = self._latest_completed_epoch("unfrozen")
            if resume:
                epoch_num, ckpt_path = resume
                ckpt = torch.load(ckpt_path, map_location="cpu")
                model.load_state_dict(ckpt["model_state_dict"])
                model.to(self.device)
                self._apply_unfreeze_strategy(model)
                opt_state = ckpt["optimizer_state_dict"]
                start_epoch = epoch_num + 1
                best_rmse_init = ckpt.get("best_val_rmse", float("inf"))
                best_st_init = ckpt.get("best_state_dict")
                no_improve_init = ckpt.get("epochs_no_improve", 0)
                print(f"  Resuming Stage 3B from epoch {start_epoch}")

            n_trainable = sum(
                p.numel() for p in model.parameters() if p.requires_grad
            )
            print(f"  Training {n_trainable:,} params (of {n_total:,} total)")

            optimizer_b = self._make_unfrozen_optimizer(model, unfrozen_lr)
            if opt_state is not None:
                optimizer_b.load_state_dict(opt_state)

            total_steps = len(train_loader) * unfrozen_epochs
            warmup_steps = int(0.1 * total_steps)
            scheduler_b = self._create_scheduler(
                optimizer_b, total_steps, warmup_steps
            )
            if resume and "scheduler_state_dict" in ckpt:
                scheduler_b.load_state_dict(ckpt["scheduler_state_dict"])

            best_state = self._train_supervised_loop(
                model, train_loader, val_loader, optimizer_b, criterion,
                epochs=unfrozen_epochs, patience=patience, phase_name="3B-Unfrozen",
                stage_key="unfrozen", start_epoch=start_epoch,
                best_val_rmse_init=best_rmse_init, best_state_init=best_st_init,
                epochs_no_improve_init=no_improve_init,
                scheduler=scheduler_b,
            )
            if best_state is not None:
                model.load_state_dict(best_state)
        else:
            print("=== Stage 3B: Unfrozen — already complete, loading best state ===")
            target = self._configured_epochs("unfrozen")
            ckpt_path = self._epoch_dir("unfrozen", target) / "checkpoint.pt"
            if ckpt_path.exists():
                ckpt = torch.load(ckpt_path, map_location="cpu")
                best_st = ckpt.get("best_state_dict")
                model.load_state_dict(best_st if best_st else ckpt["model_state_dict"])
                model.to(self.device)

        print("Supervised fine-tuning complete.\n")

    def _train_supervised_loop(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        optimizer: torch.optim.Optimizer,
        criterion: nn.Module,
        epochs: int,
        patience: int,
        phase_name: str,
        stage_key: str = "",
        start_epoch: int = 1,
        best_val_rmse_init: float = float("inf"),
        best_state_init: Optional[dict] = None,
        epochs_no_improve_init: int = 0,
        scheduler: Optional[object] = None,
    ) -> Optional[dict]:
        """Training loop with early stopping and per-epoch checkpointing.

        Saves a checkpoint after every epoch to ``<ckpt_dir>/<stage_key>/epoch_NNN.pt``.
        The checkpoint stores the current model & optimizer state together with the
        best-so-far state and early-stopping counters so that training can resume
        seamlessly.  Returns the best model state_dict (or *None*).
        """
        import time

        best_val_rmse = best_val_rmse_init
        best_state = best_state_init
        epochs_no_improve = epochs_no_improve_init
        n_batches = len(train_loader)
        last_epoch = start_epoch - 1

        try:
            for epoch in range(start_epoch, epochs + 1):
                last_epoch = epoch
                model.train()
                total_loss = 0.0
                epoch_start = time.time()

                for batch_idx, (input_ids, attn_mask, aux, y) in enumerate(
                    train_loader, 1
                ):
                    input_ids = input_ids.to(self.device)
                    attn_mask = attn_mask.to(self.device)
                    aux = aux.to(self.device)
                    y = y.to(self.device)

                    optimizer.zero_grad()
                    pred = model(input_ids, attn_mask, aux)
                    loss = criterion(pred, y)
                    loss.backward()
                    optimizer.step()
                    if scheduler is not None:
                        scheduler.step()
                    total_loss += loss.item()

                    if batch_idx % 100 == 0 or batch_idx == 1:
                        elapsed = time.time() - epoch_start
                        eta = elapsed / batch_idx * (n_batches - batch_idx)
                        cur_lr = optimizer.param_groups[0]["lr"]
                        print(
                            f"  [{phase_name}] batch {batch_idx}/{n_batches}  "
                            f"loss={loss.item():.4f}  lr={cur_lr:.2e}  "
                            f"elapsed={elapsed:.0f}s  eta={eta:.0f}s",
                            flush=True,
                        )

                val_metrics = self._validate(model, val_loader)
                val_rmse = val_metrics["rmse"]

                if val_rmse < best_val_rmse:
                    best_val_rmse = val_rmse
                    best_state = {
                        k: v.cpu().clone() for k, v in model.state_dict().items()
                    }
                    epochs_no_improve = 0
                else:
                    epochs_no_improve += 1

                epoch_time = time.time() - epoch_start
                avg_loss = total_loss / n_batches
                print(
                    f"  [{phase_name}] Epoch {epoch}/{epochs} ({epoch_time:.0f}s): "
                    f"train_loss={avg_loss:.4f}, val RMSE={val_rmse:.4f}, "
                    f"val MAE={val_metrics['mae']:.4f}, "
                    f"val acc(0.05)={val_metrics['accuracy_0_05']:.2%}"
                )

                if stage_key:
                    ckpt_data = {
                        "stage": stage_key,
                        "epoch": epoch,
                        "total_epochs": epochs,
                        "model_state_dict": {
                            k: v.cpu().clone()
                            for k, v in model.state_dict().items()
                        },
                        "optimizer_state_dict": optimizer.state_dict(),
                        "best_val_rmse": best_val_rmse,
                        "best_state_dict": best_state,
                        "epochs_no_improve": epochs_no_improve,
                    }
                    if scheduler is not None:
                        ckpt_data["scheduler_state_dict"] = scheduler.state_dict()
                    self._save_epoch_ckpt(stage_key, epoch, ckpt_data)

                if epochs_no_improve >= patience:
                    print(
                        f"  [{phase_name}] Early stopping at epoch {epoch} "
                        f"(no improvement for {patience} epochs)."
                    )
                    break

        except KeyboardInterrupt:
            print(f"  [{phase_name}] Interrupted — resume from last checkpoint.")
            raise

        if stage_key:
            self._finalize_supervised_stage(
                stage_key, best_state, best_val_rmse, last_epoch,
            )

        if best_state is not None:
            print(f"  [{phase_name}] Best val RMSE: {best_val_rmse:.4f}")
        return best_state

    def _validate(
        self, model: nn.Module, val_loader: DataLoader
    ) -> Dict[str, float]:
        """Compute regression metrics on the validation set."""
        try:
            from predictor.metrics import regression_metrics
        except ImportError:
            from metrics import regression_metrics

        model.eval()
        all_preds, all_y = [], []
        with torch.no_grad():
            for input_ids, attn_mask, aux, y in val_loader:
                input_ids = input_ids.to(self.device)
                attn_mask = attn_mask.to(self.device)
                aux = aux.to(self.device)
                pred = model(input_ids, attn_mask, aux)
                all_preds.append(pred.cpu().numpy().ravel())
                all_y.append(y.cpu().numpy().ravel())
        return regression_metrics(
            np.concatenate(all_y),
            np.concatenate(all_preds),
            tolerances=(0.05, 0.10),
        )

    # ------------------------------------------------------------------
    # Classification: dataloaders, model building, training
    # ------------------------------------------------------------------

    def _build_classification_dataloaders(
        self, prepared_dir: Path, batch_size: int, target_col: str = "vote_class"
    ) -> Tuple[DataLoader, DataLoader, DataLoader, int]:
        """Build train/val/test DataLoaders for classification.

        target_col controls which target is used:
          - \"vote_class\": engagement classes based on raw vote counts
          - \"percentile_class\": bands of likes_percentile

        For \"vote_class\", labels are recomputed from raw 'likes' using
        config.class_boundaries to support custom class configurations.
        """
        prepared_dir = Path(prepared_dir)
        train_df = pd.read_pickle(prepared_dir / "train_df.pkl")
        val_df = pd.read_pickle(prepared_dir / "val_df.pkl")
        test_df = pd.read_pickle(prepared_dir / "test_df.pkl")
        X_aux_train = np.load(prepared_dir / "X_aux_train.npy")
        X_aux_val = np.load(prepared_dir / "X_aux_val.npy")
        X_aux_test = np.load(prepared_dir / "X_aux_test.npy")

        train_texts = train_df["text"].astype(str).tolist()
        val_texts = val_df["text"].astype(str).tolist()
        test_texts = test_df["text"].astype(str).tolist()

        if target_col == "vote_class":
            # Recompute class labels from raw votes using config boundaries
            # This allows custom --num-classes and --class-boundaries
            boundaries = list(self.config.class_boundaries)
            y_train = votes_to_class(train_df["likes"].values, boundaries).astype(np.int64)
            y_val = votes_to_class(val_df["likes"].values, boundaries).astype(np.int64)
            y_test = votes_to_class(test_df["likes"].values, boundaries).astype(np.int64)
        else:
            # Use an existing integer target column (e.g. percentile_class)
            y_train = train_df[target_col].values.astype(np.int64)
            y_val = val_df[target_col].values.astype(np.int64)
            y_test = test_df[target_col].values.astype(np.int64)

        n_aux = X_aux_train.shape[1]
        ds_kwargs = dict(
            tokenizer_name=self.config.base_model_name,
            max_length=self.config.max_length,
        )

        train_ds = TextAuxDatasetClassification(
            train_texts, X_aux_train, y_train, **ds_kwargs
        )
        val_ds = TextAuxDatasetClassification(
            val_texts, X_aux_val, y_val, **ds_kwargs
        )
        test_ds = TextAuxDatasetClassification(
            test_texts, X_aux_test, y_test, **ds_kwargs
        )

        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=(self.device.type == "cuda"),
        )
        val_loader = DataLoader(
            val_ds, batch_size=batch_size, shuffle=False, num_workers=0
        )
        test_loader = DataLoader(
            test_ds, batch_size=batch_size, shuffle=False, num_workers=0
        )
        return train_loader, val_loader, test_loader, n_aux

    def _build_classification_model(self, num_classes: int) -> None:
        """Transfer the adapted BERT backbone into a BERTClassificationModel."""
        cfg = self.config
        binary_output = getattr(cfg, "binary_threshold", None) is not None
        if self._mlm_model is not None:
            backbone = self._mlm_model.bert
        else:
            backbone = BertModel.from_pretrained(cfg.base_model_name)

        self._classification_model = BERTClassificationModel(
            num_classes=num_classes,
            n_aux=cfg.n_aux,
            head_hidden=cfg.head_hidden,
            head_hidden2=cfg.head_hidden2,
            head_hidden3=cfg.head_hidden3,
            head_dropout=cfg.head_dropout,
            aux_hidden=cfg.aux_hidden,
            aux_out=cfg.aux_out,
            bert_model=backbone,
            binary_output=binary_output,
        )
        self._classification_model.to(self.device)

    def _validate_classification(
        self,
        model: nn.Module,
        val_loader: DataLoader,
        class_names: Optional[List[str]] = None,
    ) -> Dict:
        """Compute classification metrics on the validation set."""
        try:
            from predictor.metrics import classification_metrics
        except ImportError:
            from metrics import classification_metrics

        model.eval()
        all_preds, all_y = [], []
        binary_mode = getattr(model, "binary_output", False)
        with torch.no_grad():
            for input_ids, attn_mask, aux, y in val_loader:
                input_ids = input_ids.to(self.device)
                attn_mask = attn_mask.to(self.device)
                aux = aux.to(self.device)
                logits = model(input_ids, attn_mask, aux)
                if binary_mode or (logits.dim() == 2 and logits.size(-1) == 1):
                    preds = (torch.sigmoid(logits.squeeze(1)) >= 0.5).long().cpu().numpy()
                else:
                    preds = logits.argmax(dim=1).cpu().numpy()
                all_preds.append(preds)
                all_y.append(y.cpu().numpy().ravel())
        return classification_metrics(
            np.concatenate(all_y),
            np.concatenate(all_preds),
            class_names=class_names,
        )

    def _train_classification_loop(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        optimizer: torch.optim.Optimizer,
        criterion: nn.Module,
        epochs: int,
        patience: int,
        phase_name: str,
        stage_key: str = "",
        start_epoch: int = 1,
        best_val_acc_init: float = 0.0,
        best_state_init: Optional[dict] = None,
        epochs_no_improve_init: int = 0,
        scheduler: Optional[object] = None,
        class_names: Optional[List[str]] = None,
    ) -> Optional[dict]:
        """Classification training loop with early stopping and per-epoch checkpointing.

        Tracks accuracy (higher is better) for early stopping instead of RMSE.
        """
        import time

        best_val_acc = best_val_acc_init
        best_state = best_state_init
        epochs_no_improve = epochs_no_improve_init
        n_batches = len(train_loader)
        last_epoch = start_epoch - 1

        try:
            for epoch in range(start_epoch, epochs + 1):
                last_epoch = epoch
                model.train()
                total_loss = 0.0
                epoch_start = time.time()

                for batch_idx, (input_ids, attn_mask, aux, y) in enumerate(
                    train_loader, 1
                ):
                    input_ids = input_ids.to(self.device)
                    attn_mask = attn_mask.to(self.device)
                    aux = aux.to(self.device)
                    y = y.to(self.device).long()

                    optimizer.zero_grad()
                    logits = model(input_ids, attn_mask, aux)
                    binary_mode = getattr(model, "binary_output", False)
                    if binary_mode:
                        # Single logit: BCEWithLogitsLoss expects (N, 1) and (N, 1) float
                        loss = criterion(logits, y.float().unsqueeze(1))
                    else:
                        loss = criterion(logits, y)
                    loss.backward()
                    optimizer.step()
                    if scheduler is not None:
                        scheduler.step()
                    total_loss += loss.item()

                    if batch_idx % 100 == 0 or batch_idx == 1:
                        elapsed = time.time() - epoch_start
                        eta = elapsed / batch_idx * (n_batches - batch_idx)
                        cur_lr = optimizer.param_groups[0]["lr"]
                        print(
                            f"  [{phase_name}] batch {batch_idx}/{n_batches}  "
                            f"loss={loss.item():.4f}  lr={cur_lr:.2e}  "
                            f"elapsed={elapsed:.0f}s  eta={eta:.0f}s",
                            flush=True,
                        )

                val_metrics = self._validate_classification(
                    model, val_loader, class_names=class_names
                )
                val_acc = val_metrics["accuracy"]
                val_f1 = val_metrics["f1_macro"]

                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    best_state = {
                        k: v.cpu().clone() for k, v in model.state_dict().items()
                    }
                    epochs_no_improve = 0
                else:
                    epochs_no_improve += 1

                epoch_time = time.time() - epoch_start
                avg_loss = total_loss / n_batches

                per_class = val_metrics.get("per_class_accuracy", {})
                per_class_str = ", ".join(
                    f"{name}: {acc:.1%}" for name, acc in per_class.items()
                )

                print(
                    f"  [{phase_name}] Epoch {epoch}/{epochs} ({epoch_time:.0f}s): "
                    f"train_loss={avg_loss:.4f}, val_acc={val_acc:.2%}, val_f1={val_f1:.4f}"
                )
                if per_class_str:
                    print(f"    Per-class acc: {per_class_str}")

                if stage_key:
                    ckpt_data = {
                        "stage": stage_key,
                        "epoch": epoch,
                        "total_epochs": epochs,
                        "model_state_dict": {
                            k: v.cpu().clone()
                            for k, v in model.state_dict().items()
                        },
                        "optimizer_state_dict": optimizer.state_dict(),
                        "best_val_acc": best_val_acc,
                        "best_state_dict": best_state,
                        "epochs_no_improve": epochs_no_improve,
                        "model_type": "bert_pipeline_classification",
                    }
                    if scheduler is not None:
                        ckpt_data["scheduler_state_dict"] = scheduler.state_dict()
                    self._save_epoch_ckpt(stage_key, epoch, ckpt_data)

                if epochs_no_improve >= patience:
                    print(
                        f"  [{phase_name}] Early stopping at epoch {epoch} "
                        f"(no improvement for {patience} epochs)."
                    )
                    break

        except KeyboardInterrupt:
            print(f"  [{phase_name}] Interrupted — resume from last checkpoint.")
            raise

        if stage_key:
            self._finalize_supervised_stage(
                stage_key, best_state, best_val_acc, last_epoch,
            )

        if best_state is not None:
            print(f"  [{phase_name}] Best val accuracy: {best_val_acc:.2%}")
        return best_state

    def run_supervised_classification(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        num_classes: int = 5,
        class_names: Optional[List[str]] = None,
        frozen_epochs: Optional[int] = None,
        frozen_lr: Optional[float] = None,
        unfrozen_epochs: Optional[int] = None,
        unfrozen_lr: Optional[float] = None,
        patience: Optional[int] = None,
    ) -> None:
        """Stage 3 – Two-phase supervised classification fine-tuning.

        Phase A freezes BERT and trains the MLP classification head only.
        Phase B unfreezes BERT (per unfreeze_strategy) and fine-tunes everything.
        """
        cfg = self.config
        frozen_epochs = frozen_epochs if frozen_epochs is not None else cfg.sup_frozen_epochs
        frozen_lr = frozen_lr if frozen_lr is not None else cfg.sup_frozen_lr
        unfrozen_epochs = unfrozen_epochs if unfrozen_epochs is not None else cfg.sup_unfrozen_epochs
        unfrozen_lr = unfrozen_lr if unfrozen_lr is not None else cfg.sup_unfrozen_lr
        patience = patience if patience is not None else cfg.sup_patience

        if self._classification_model is None:
            self._build_classification_model(num_classes)

        model = self._classification_model
        binary_mode = getattr(model, "binary_output", False)
        criterion = nn.BCEWithLogitsLoss() if binary_mode else nn.CrossEntropyLoss()
        n_total = sum(p.numel() for p in model.parameters())

        # ---- Phase A: Frozen backbone, train head only ----
        if not self._is_stage_complete("frozen"):
            print(
                f"=== Stage 3A: Frozen BERT — training classification head "
                f"({frozen_epochs} epochs, lr={frozen_lr}) ==="
            )
            for p in model.bert.parameters():
                p.requires_grad = False

            start_epoch = 1
            opt_state: Optional[dict] = None
            best_acc_init = 0.0
            best_st_init: Optional[dict] = None
            no_improve_init = 0

            resume = self._latest_completed_epoch("frozen")
            if resume:
                epoch_num, ckpt_path = resume
                ckpt = torch.load(ckpt_path, map_location="cpu")
                model.load_state_dict(ckpt["model_state_dict"])
                model.to(self.device)
                for p in model.bert.parameters():
                    p.requires_grad = False
                opt_state = ckpt["optimizer_state_dict"]
                start_epoch = epoch_num + 1
                best_acc_init = ckpt.get("best_val_acc", 0.0)
                best_st_init = ckpt.get("best_state_dict")
                no_improve_init = ckpt.get("epochs_no_improve", 0)
                print(f"  Resuming Stage 3A from epoch {start_epoch}")

            trainable = [p for p in model.parameters() if p.requires_grad]
            n_trainable = sum(p.numel() for p in trainable)
            print(f"  Training {n_trainable:,} params (of {n_total:,} total)")

            optimizer_a = torch.optim.Adam(trainable, lr=frozen_lr)
            if opt_state is not None:
                optimizer_a.load_state_dict(opt_state)

            total_steps = len(train_loader) * frozen_epochs
            warmup_steps = int(0.1 * total_steps)
            scheduler_a = self._create_scheduler(
                optimizer_a, total_steps, warmup_steps
            )
            if resume and "scheduler_state_dict" in ckpt:
                scheduler_a.load_state_dict(ckpt["scheduler_state_dict"])

            best_state = self._train_classification_loop(
                model, train_loader, val_loader, optimizer_a, criterion,
                epochs=frozen_epochs, patience=patience, phase_name="3A-Frozen",
                stage_key="frozen", start_epoch=start_epoch,
                best_val_acc_init=best_acc_init, best_state_init=best_st_init,
                epochs_no_improve_init=no_improve_init, scheduler=scheduler_a,
                class_names=class_names,
            )
            if best_state is not None:
                model.load_state_dict(best_state)
        else:
            print("=== Stage 3A: Frozen — already complete, loading best state ===")
            target = self._configured_epochs("frozen")
            ckpt_path = self._epoch_dir("frozen", target) / "checkpoint.pt"
            if ckpt_path.exists():
                ckpt = torch.load(ckpt_path, map_location="cpu")
                best_st = ckpt.get("best_state_dict")
                model.load_state_dict(best_st if best_st else ckpt["model_state_dict"])
                model.to(self.device)

        # ---- Phase B: Unfreeze backbone ----
        if not self._is_stage_complete("unfrozen"):
            self._apply_unfreeze_strategy(model)
            strategy_desc = (
                f"top {cfg.unfreeze_top_k}" if cfg.unfreeze_strategy == "top_k" else "ALL"
            )
            print(
                f"=== Stage 3B: Unfreezing {strategy_desc} BERT layers "
                f"({unfrozen_epochs} epochs, lr={unfrozen_lr}) ==="
            )

            start_epoch = 1
            opt_state = None
            best_acc_init = 0.0
            best_st_init = None
            no_improve_init = 0

            resume = self._latest_completed_epoch("unfrozen")
            if resume:
                epoch_num, ckpt_path = resume
                ckpt = torch.load(ckpt_path, map_location="cpu")
                model.load_state_dict(ckpt["model_state_dict"])
                model.to(self.device)
                self._apply_unfreeze_strategy(model)
                opt_state = ckpt["optimizer_state_dict"]
                start_epoch = epoch_num + 1
                best_acc_init = ckpt.get("best_val_acc", 0.0)
                best_st_init = ckpt.get("best_state_dict")
                no_improve_init = ckpt.get("epochs_no_improve", 0)
                print(f"  Resuming Stage 3B from epoch {start_epoch}")

            n_trainable = sum(
                p.numel() for p in model.parameters() if p.requires_grad
            )
            print(f"  Training {n_trainable:,} params (of {n_total:,} total)")

            optimizer_b = self._make_unfrozen_optimizer_classification(model, unfrozen_lr)
            if opt_state is not None:
                optimizer_b.load_state_dict(opt_state)

            total_steps = len(train_loader) * unfrozen_epochs
            warmup_steps = int(0.1 * total_steps)
            scheduler_b = self._create_scheduler(
                optimizer_b, total_steps, warmup_steps
            )
            if resume and "scheduler_state_dict" in ckpt:
                scheduler_b.load_state_dict(ckpt["scheduler_state_dict"])

            best_state = self._train_classification_loop(
                model, train_loader, val_loader, optimizer_b, criterion,
                epochs=unfrozen_epochs, patience=patience, phase_name="3B-Unfrozen",
                stage_key="unfrozen", start_epoch=start_epoch,
                best_val_acc_init=best_acc_init, best_state_init=best_st_init,
                epochs_no_improve_init=no_improve_init, scheduler=scheduler_b,
                class_names=class_names,
            )
            if best_state is not None:
                model.load_state_dict(best_state)
        else:
            print("=== Stage 3B: Unfrozen — already complete, loading best state ===")
            target = self._configured_epochs("unfrozen")
            ckpt_path = self._epoch_dir("unfrozen", target) / "checkpoint.pt"
            if ckpt_path.exists():
                ckpt = torch.load(ckpt_path, map_location="cpu")
                best_st = ckpt.get("best_state_dict")
                model.load_state_dict(best_st if best_st else ckpt["model_state_dict"])
                model.to(self.device)

        print("Supervised classification fine-tuning complete.\n")

    def _make_unfrozen_optimizer_classification(
        self, model: BERTClassificationModel, unfrozen_lr: float
    ) -> torch.optim.Optimizer:
        """Build AdamW with differential LR for the unfrozen classification phase."""
        bert_params = [p for p in model.bert.parameters() if p.requires_grad]
        head_params = list(model.classification_head.parameters())
        param_groups: list = [
            {"params": bert_params, "lr": unfrozen_lr},
            {"params": head_params, "lr": unfrozen_lr * 10},
        ]
        if model.n_aux > 0 and model.aux_tower is not None:
            param_groups.append(
                {"params": list(model.aux_tower.parameters()), "lr": unfrozen_lr * 10}
            )
        return torch.optim.AdamW(param_groups, weight_decay=0.01)

    # ------------------------------------------------------------------
    # End-to-end pipeline
    # ------------------------------------------------------------------

    def run_pipeline(
        self,
        db_path: Union[str, Path],
        prepared_dir: Union[str, Path],
        ckpt_path: Optional[Union[str, Path]] = None,
        pretrained_mlm_path: Optional[Union[str, Path]] = None,
    ) -> None:
        """Execute all three stages sequentially with automatic resume.

        If *pretrained_mlm_path* is set, load that BertForMaskedLM checkpoint
        (e.g. DAPT+TAPT already done) and skip straight to supervised fine-tuning.
        *db_path* is ignored in that case.

        Otherwise, on each call the pipeline inspects ``ckpt_dir`` to determine
        which stages are already complete and which have partial checkpoints.
        Completed stages are skipped (their final weights are loaded from the
        latest checkpoint), and interrupted stages resume from the last saved
        epoch.

        After all stages finish the final regression model is saved to
        *ckpt_path* and, unless ``keep_intermediates`` is set, the per-epoch
        checkpoint directories are deleted.

        Every epoch of every stage gets its own directory.  Downstream
        stages nest under the final epoch of their upstream stage, so
        different experiment configurations never collide::

            <ckpt_dir>/
            ├── dapt_e1/
            │   ├── checkpoint.pt
            │   └── _completed
            ├── dapt_e2/
            │   ├── checkpoint.pt
            │   └── _completed
            └── dapt_e3/
                ├── checkpoint.pt
                ├── _completed
                ├── tapt_e1/
                │   ├── checkpoint.pt
                │   └── _completed
                └── tapt_e2/
                    ├── checkpoint.pt
                    ├── _completed
                    └── frozen_e10/
                        ├── checkpoint.pt
                        ├── _completed
                        └── unfrozen_e20_topk4/
                            └── ...

        Changing ``--dapt-epochs`` from 3 to 2 redirects TAPT under
        ``dapt_e2/`` — if that epoch already exists, DAPT is skipped.
        """
        prepared_dir = Path(prepared_dir)

        X_aux_train = np.load(prepared_dir / "X_aux_train.npy")
        self.config.n_aux = X_aux_train.shape[1]

        pretrained_mlm = Path(pretrained_mlm_path) if pretrained_mlm_path else None

        try:
            if pretrained_mlm is not None and pretrained_mlm.exists():
                # Skip DAPT/TAPT: load existing MLM checkpoint and go straight to supervised
                print(f"=== Loading pretrained MLM from {pretrained_mlm} (skipping DAPT & TAPT) ===")
                ckpt = torch.load(pretrained_mlm, map_location="cpu")
                state = ckpt.get("model_state_dict")
                if not self._state_dict_is_mlm(state):
                    raise ValueError(
                        f"Checkpoint {pretrained_mlm} is not a BertForMaskedLM checkpoint "
                        "(has regression_head/aux_tower). Pass a DAPT or TAPT checkpoint."
                    )
                self._mlm_model = BertForMaskedLM.from_pretrained(self.config.base_model_name)
                self._mlm_model.load_state_dict(state, strict=False)
                self._mlm_model.to(self.device)
                print("Pretrained MLM loaded. Starting supervised fine-tuning.\n")
            else:
                # Normal flow: load corpus, run or resume DAPT then TAPT
                post_texts, comment_texts = self.load_corpus_from_db(db_path)

                # --- Stage 1: DAPT ---
                dapt_complete = self._is_stage_complete("dapt")
                dapt_ckpt_path = self._epoch_dir("dapt", self._configured_epochs("dapt")) / "checkpoint.pt"
                if dapt_complete and dapt_ckpt_path.exists():
                    ckpt = torch.load(dapt_ckpt_path, map_location="cpu")
                    if self._state_dict_is_mlm(ckpt.get("model_state_dict")):
                        print("=== Stage 1: DAPT — already complete, loading weights ===")
                        if self._mlm_model is None:
                            self._mlm_model = BertForMaskedLM.from_pretrained(
                                self.config.base_model_name
                            )
                        self._mlm_model.load_state_dict(ckpt["model_state_dict"])
                        self._mlm_model.to(self.device)
                    else:
                        print("=== Stage 1: DAPT — checkpoint is not MLM (wrong file?), re-running DAPT ===")
                        dapt_complete = False
                if not dapt_complete:
                    self.run_dapt(post_texts, comment_texts)

                # --- Stage 2: TAPT ---
                tapt_complete = self._is_stage_complete("tapt")
                tapt_ckpt_path = self._epoch_dir("tapt", self._configured_epochs("tapt")) / "checkpoint.pt"
                if tapt_complete and tapt_ckpt_path.exists():
                    tapt_ckpt = torch.load(tapt_ckpt_path, map_location="cpu")
                    if self._state_dict_is_mlm(tapt_ckpt.get("model_state_dict")):
                        print("=== Stage 2: TAPT — already complete, loading weights ===")
                        self._mlm_model.load_state_dict(tapt_ckpt["model_state_dict"])
                        self._mlm_model.to(self.device)
                    else:
                        print("=== Stage 2: TAPT — checkpoint is not MLM (wrong file?), re-running TAPT ===")
                        tapt_complete = False
                if not tapt_complete:
                    self.run_tapt(post_texts)

            # --- Build regression model & dataloaders ---
            if self._regression_model is None:
                self._build_regression_model()

            train_loader, val_loader, _, _ = self._build_supervised_dataloaders(
                prepared_dir, self.config.sup_frozen_batch_size
            )

            # --- Stage 3: Supervised regression ---
            self.run_supervised(train_loader, val_loader)

        except KeyboardInterrupt:
            print(
                "\nPipeline interrupted. Re-run the same command to resume "
                f"from the last checkpoint in {self.config.ckpt_dir}/"
            )
            return

        # --- Persist final model and clean up ---
        if ckpt_path is not None:
            self.save_checkpoint(ckpt_path)

        if not self.config.keep_intermediates:
            self._cleanup_intermediates()

    def run_pipeline_classification(
        self,
        db_path: Union[str, Path],
        prepared_dir: Union[str, Path],
        num_classes: int = 5,
        class_names: Optional[List[str]] = None,
        ckpt_path: Optional[Union[str, Path]] = None,
        pretrained_mlm_path: Optional[Union[str, Path]] = None,
        use_percentile_classes: bool = False,
    ) -> None:
        """Execute all three stages for classification with automatic resume.

        Similar to run_pipeline but trains a classification head instead of
        regression. The prepared data must contain a 'vote_class' column.

        Args:
            db_path: Path to the SQLite database (for DAPT/TAPT corpus).
            prepared_dir: Path to prepared data directory.
            num_classes: Number of output classes.
            class_names: Optional list of class names for logging.
            ckpt_path: Where to save the final model.
            pretrained_mlm_path: If provided, skip DAPT/TAPT and load this MLM.
        """
        prepared_dir = Path(prepared_dir)

        X_aux_train = np.load(prepared_dir / "X_aux_train.npy")
        self.config.n_aux = X_aux_train.shape[1]

        if class_names is None:
            class_names = ["Negative", "Low", "Medium", "High", "Viral"][:num_classes]

        pretrained_mlm = Path(pretrained_mlm_path) if pretrained_mlm_path else None

        try:
            if pretrained_mlm is not None and pretrained_mlm.exists():
                print(f"=== Loading pretrained MLM from {pretrained_mlm} (skipping DAPT & TAPT) ===")
                ckpt = torch.load(pretrained_mlm, map_location="cpu")
                state = ckpt.get("model_state_dict")
                if not self._state_dict_is_mlm(state):
                    raise ValueError(
                        f"Checkpoint {pretrained_mlm} is not a BertForMaskedLM checkpoint "
                        "(has regression_head/aux_tower). Pass a DAPT or TAPT checkpoint."
                    )
                self._mlm_model = BertForMaskedLM.from_pretrained(self.config.base_model_name)
                self._mlm_model.load_state_dict(state, strict=False)
                self._mlm_model.to(self.device)
                print("Pretrained MLM loaded. Starting supervised classification.\n")
            else:
                post_texts, comment_texts = self.load_corpus_from_db(db_path)

                # --- Stage 1: DAPT ---
                dapt_complete = self._is_stage_complete("dapt")
                dapt_ckpt_path = self._epoch_dir("dapt", self._configured_epochs("dapt")) / "checkpoint.pt"
                if dapt_complete and dapt_ckpt_path.exists():
                    ckpt = torch.load(dapt_ckpt_path, map_location="cpu")
                    if self._state_dict_is_mlm(ckpt.get("model_state_dict")):
                        print("=== Stage 1: DAPT — already complete, loading weights ===")
                        if self._mlm_model is None:
                            self._mlm_model = BertForMaskedLM.from_pretrained(
                                self.config.base_model_name
                            )
                        self._mlm_model.load_state_dict(ckpt["model_state_dict"])
                        self._mlm_model.to(self.device)
                    else:
                        print("=== Stage 1: DAPT — checkpoint is not MLM (wrong file?), re-running DAPT ===")
                        dapt_complete = False
                if not dapt_complete:
                    self.run_dapt(post_texts, comment_texts)

                # --- Stage 2: TAPT ---
                tapt_complete = self._is_stage_complete("tapt")
                tapt_ckpt_path = self._epoch_dir("tapt", self._configured_epochs("tapt")) / "checkpoint.pt"
                if tapt_complete and tapt_ckpt_path.exists():
                    tapt_ckpt = torch.load(tapt_ckpt_path, map_location="cpu")
                    if self._state_dict_is_mlm(tapt_ckpt.get("model_state_dict")):
                        print("=== Stage 2: TAPT — already complete, loading weights ===")
                        self._mlm_model.load_state_dict(tapt_ckpt["model_state_dict"])
                        self._mlm_model.to(self.device)
                    else:
                        print("=== Stage 2: TAPT — checkpoint is not MLM (wrong file?), re-running TAPT ===")
                        tapt_complete = False
                if not tapt_complete:
                    self.run_tapt(post_texts)

            # --- Build classification model & dataloaders ---
            if self._classification_model is None:
                self._build_classification_model(num_classes)

            target_col = "percentile_class" if use_percentile_classes else "vote_class"
            train_loader, val_loader, _, _ = self._build_classification_dataloaders(
                prepared_dir, self.config.sup_frozen_batch_size, target_col=target_col
            )

            # --- Stage 3: Supervised classification ---
            self.run_supervised_classification(
                train_loader, val_loader,
                num_classes=num_classes,
                class_names=class_names,
            )

        except KeyboardInterrupt:
            print(
                "\nPipeline interrupted. Re-run the same command to resume "
                f"from the last checkpoint in {self.config.ckpt_dir}/"
            )
            return

        # --- Persist final model and clean up ---
        if ckpt_path is not None:
            self.save_checkpoint_classification(ckpt_path, num_classes, class_names)

        if not self.config.keep_intermediates:
            self._cleanup_intermediates()

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save_checkpoint(self, path: Union[str, Path]) -> None:
        """Save the regression model and pipeline config to a checkpoint file."""
        if self._regression_model is None:
            raise ValueError(
                "No regression model to save — run supervised training first."
            )
        model = self._regression_model
        model.cpu()
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "model_type": "bert_pipeline",
                "n_aux": self.config.n_aux,
                "input_dim": self.config.n_aux,
                "pipeline_config": {k: v for k, v in vars(self.config).items()},
            },
            path,
        )
        model.to(self.device)
        print(f"Saved BERT pipeline checkpoint to {path}")

    def save_checkpoint_classification(
        self,
        path: Union[str, Path],
        num_classes: int,
        class_names: Optional[List[str]] = None,
    ) -> None:
        """Save the classification model and pipeline config to a checkpoint file."""
        if self._classification_model is None:
            raise ValueError(
                "No classification model to save — run classification training first."
            )
        model = self._classification_model
        model.cpu()
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "model_type": "bert_pipeline_classification",
                "n_aux": self.config.n_aux,
                "num_classes": num_classes,
                "class_names": class_names,
                "input_dim": self.config.n_aux,
                "pipeline_config": {k: v for k, v in vars(self.config).items()},
            },
            path,
        )
        model.to(self.device)
        print(f"Saved BERT classification pipeline checkpoint to {path}")

    @staticmethod
    def load_checkpoint(
        path: Union[str, Path], device: Optional[torch.device] = None
    ) -> Tuple[BERTRegressionModel, "BERTPipelineConfig", torch.device]:
        """Load a BERTRegressionModel from a pipeline checkpoint.

        Returns (model, config, device).
        """
        device = device or get_device()
        ckpt = torch.load(path, map_location="cpu")
        cfg_dict = ckpt.get("pipeline_config", {})
        config = BERTPipelineConfig(**cfg_dict)

        model = BERTRegressionModel(
            n_aux=ckpt["n_aux"],
            head_hidden=config.head_hidden,
            head_hidden2=config.head_hidden2,
            head_hidden3=config.head_hidden3,
            head_dropout=config.head_dropout,
            aux_hidden=config.aux_hidden,
            aux_out=config.aux_out,
            bert_model_name=config.base_model_name,
        )
        # Use strict=False because BERT pooler keys may be missing (we use mean pooling)
        model.load_state_dict(ckpt["model_state_dict"], strict=False)
        model.to(device)
        model.eval()
        return model, config, device

    @staticmethod
    def load_checkpoint_classification(
        path: Union[str, Path], device: Optional[torch.device] = None
    ) -> Tuple[BERTClassificationModel, "BERTPipelineConfig", torch.device, List[str]]:
        """Load a BERTClassificationModel from a pipeline checkpoint.

        Returns (model, config, device, class_names).
        """
        device = device or get_device()
        ckpt = torch.load(path, map_location="cpu")
        cfg_dict = ckpt.get("pipeline_config", {})
        field_names = {f.name for f in fields(BERTClassificationPipelineConfig)}
        config = BERTClassificationPipelineConfig(
            **{k: v for k, v in cfg_dict.items() if k in field_names}
        )

        num_classes = ckpt.get("num_classes", 5)
        class_names = ckpt.get("class_names", ["Negative", "Low", "Medium", "High", "Viral"])
        binary_output = getattr(config, "binary_threshold", None) is not None

        model = BERTClassificationModel(
            num_classes=num_classes,
            n_aux=ckpt["n_aux"],
            head_hidden=config.head_hidden,
            head_hidden2=config.head_hidden2,
            head_hidden3=config.head_hidden3,
            binary_output=binary_output,
            head_dropout=config.head_dropout,
            aux_hidden=config.aux_hidden,
            aux_out=config.aux_out,
            bert_model_name=config.base_model_name,
        )
        # Use strict=False because BERT pooler keys may be missing (we use mean pooling)
        model.load_state_dict(ckpt["model_state_dict"], strict=False)
        model.to(device)
        model.eval()
        return model, config, device, class_names

    @staticmethod
    def load_stage_checkpoint(
        path: Union[str, Path],
        device: Optional[torch.device] = None,
        use_best_state: bool = False,
    ) -> Tuple[BERTRegressionModel, Optional["BERTPipelineConfig"], torch.device]:
        """Load a BERTRegressionModel from a frozen/unfrozen stage checkpoint.

        Stage checkpoints do not store pipeline_config or n_aux; architecture
        is inferred from the state_dict.
        
        Args:
            path: Path to checkpoint file
            device: Torch device
            use_best_state: If True, load best_state_dict (best validation metric).
                           If False (default), load model_state_dict (actual epoch weights).
        
        Returns (model, None, device).
        """
        device = device or get_device()
        ckpt = torch.load(path, map_location="cpu")
        if use_best_state:
            state = ckpt.get("best_state_dict") or ckpt.get("model_state_dict")
        else:
            state = ckpt.get("model_state_dict") or ckpt.get("best_state_dict")
        if state is None:
            raise ValueError(f"Checkpoint has no best_state_dict or model_state_dict: {path}")

        n_aux = 0
        aux_hidden, aux_out = 32, 16
        head_hidden, head_hidden2, head_hidden3 = 256, 128, 64
        if "aux_tower.0.weight" in state:
            n_aux = state["aux_tower.0.weight"].shape[1]
            aux_hidden = state["aux_tower.0.weight"].shape[0]
        if "aux_tower.2.weight" in state:
            aux_out = state["aux_tower.2.weight"].shape[0]
        if "regression_head.1.weight" in state:
            head_hidden = state["regression_head.1.weight"].shape[0]
        if "regression_head.4.weight" in state:
            head_hidden2 = state["regression_head.4.weight"].shape[0]
        three_layer = "regression_head.10.weight" in state
        if three_layer and "regression_head.7.weight" in state:
            head_hidden3 = state["regression_head.7.weight"].shape[0]
        else:
            head_hidden3 = None  # legacy 2-layer

        model = BERTRegressionModel(
            n_aux=n_aux,
            head_hidden=head_hidden,
            head_hidden2=head_hidden2,
            head_hidden3=head_hidden3,
            head_dropout=0.2,
            aux_hidden=aux_hidden,
            aux_out=aux_out,
            bert_model_name="bert-base-uncased",
        )
        # Stage checkpoints come from a backbone without a pooler (BertForMaskedLM.bert);
        # our forward uses mean pooling, so unused pooler keys can be left at init.
        model.load_state_dict(state, strict=False)
        model.to(device)
        model.eval()
        return model, None, device

    @staticmethod
    def load_stage_checkpoint_classification(
        path: Union[str, Path],
        device: Optional[torch.device] = None,
        use_best_state: bool = False,
    ) -> Tuple[BERTClassificationModel, Optional["BERTPipelineConfig"], torch.device, List[str]]:
        """Load a BERTClassificationModel from a frozen/unfrozen stage checkpoint.

        Stage checkpoints do not store pipeline_config; architecture is inferred
        from the state_dict.
        
        Args:
            path: Path to checkpoint file
            device: Torch device
            use_best_state: If True, load best_state_dict (best validation accuracy).
                           If False (default), load model_state_dict (actual epoch weights).
        
        Returns (model, None, device, class_names).
        """
        device = device or get_device()
        ckpt = torch.load(path, map_location="cpu")
        if use_best_state:
            state = ckpt.get("best_state_dict") or ckpt.get("model_state_dict")
        else:
            state = ckpt.get("model_state_dict") or ckpt.get("best_state_dict")
        if state is None:
            raise ValueError(f"Checkpoint has no best_state_dict or model_state_dict: {path}")

        n_aux = 0
        aux_hidden, aux_out = 32, 16
        head_hidden, head_hidden2, head_hidden3 = 256, 128, 64
        num_classes = 5
        if "aux_tower.0.weight" in state:
            n_aux = state["aux_tower.0.weight"].shape[1]
            aux_hidden = state["aux_tower.0.weight"].shape[0]
        if "aux_tower.2.weight" in state:
            aux_out = state["aux_tower.2.weight"].shape[0]
        if "classification_head.1.weight" in state:
            head_hidden = state["classification_head.1.weight"].shape[0]
        if "classification_head.4.weight" in state:
            head_hidden2 = state["classification_head.4.weight"].shape[0]
        binary_output = False
        three_layer = "classification_head.10.weight" in state
        if three_layer:
            head_hidden3 = state["classification_head.7.weight"].shape[0]
            out_dim = state["classification_head.10.weight"].shape[0]
            binary_output = out_dim == 1
            num_classes = 2 if binary_output else out_dim
        else:
            # Legacy two-hidden-layer checkpoint: output is at index 7
            if "classification_head.7.weight" in state:
                out_dim = state["classification_head.7.weight"].shape[0]
                binary_output = out_dim == 1
                num_classes = 2 if binary_output else out_dim
            head_hidden3 = None  # build 2-layer model

        class_names = ckpt.get("class_names", ["Negative", "Low", "Medium", "High", "Viral"][:num_classes])
        if isinstance(class_names, (list, tuple)) and len(class_names) != num_classes:
            class_names = ["Below", "At or above"] if binary_output else ["Negative", "Low", "Medium", "High", "Viral"][:num_classes]

        model = BERTClassificationModel(
            num_classes=num_classes,
            n_aux=n_aux,
            head_hidden=head_hidden,
            head_hidden2=head_hidden2,
            head_hidden3=head_hidden3,
            head_dropout=0.2,
            aux_hidden=aux_hidden,
            aux_out=aux_out,
            bert_model_name="bert-base-uncased",
            binary_output=binary_output,
        )
        model.load_state_dict(state, strict=False)
        model.to(device)
        model.eval()
        return model, None, device, class_names
