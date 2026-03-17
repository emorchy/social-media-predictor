## Social Media Engagement Predictor

Predict Reddit- or YikYak-style post engagement (likes / votes and engagement bands) from raw text plus lightweight metadata using a mix of classic MLPs and modern transformer models.

### Overview

This subproject trains and evaluates a family of models that take:

- **Text**: the post body.
- **Auxiliary features**: simple metadata derived from the post (time-of-day, length, punctuation count, etc.).

and learn to predict:

- **Regression targets**: continuous engagement scores (e.g. log-likes / percentiles).
- **Classification targets**: discrete engagement classes or bands.

The code is designed for reproducible experiments and ablations, but **raw data and trained weights are not included** in this public repository for confidentiality and size reasons.

### Project layout

- **`model.py`**: core model definitions (MLPs over embeddings, small Transformer over embeddings, end‑to‑end DistilBERT and BERT heads) plus utilities for constructing models by name.
- **`train.py`**: training entry point for embedding-based and transformer-based regressors.
- **`evaluate.py`**: evaluation utilities and checkpoint loading.
- **`embeddings.py`**: generation and handling of sentence embeddings for posts.
- **`data_prep.py`**: preprocessing logic to build train/val/test splits and auxiliary feature matrices.
- **`metrics.py`**: regression and classification metrics (RMSE, MAE, accuracy at different tolerances, etc.).
- **`baseline.py`**: simple baselines (e.g. mean or heuristic predictors) for comparison.
- **`predict.py`**: convenience script for running inference with a trained model on new posts.
- **`weekly_stats.py`, `length.py`, `length_plot.py`**: analysis scripts for temporal and length-based effects.
- **`docs/`**: PlantUML diagrams and project reports documenting the training pipeline and model architecture.

### Models and architecture

This project exposes several model families, all backed by PyTorch:

- **Embedding-based regressors**
  - `MLPRegressor`: single-tower MLP over `[384‑dim text embedding || aux_features]`, with optional learned per‑feature scaling on the aux inputs.
  - `TwoTowerMLPRegressor`: two‑tower architecture with:
    - **Text tower**: deeper MLP over the 384‑dim embedding.
    - **Aux tower**: shallow MLP over the auxiliary features.
    - **Fusion head**: concatenates the tower outputs and predicts log‑likes.
  - `TransformerMLPRegressor`: reshapes the 384‑dim embedding into a short token sequence, runs a small `TransformerEncoder`, fuses with an aux tower, then feeds an MLP head.

- **End‑to‑end transformer models**
  - `EndToEndTransformerRegressor`: fine‑tunes DistilBERT directly on tokenized text, fusing the `[CLS]` (or first‑token) embedding with aux features via an aux tower and MLP head.
  - `BERTRegressionModel`: BERT backbone plus optional aux tower and multi‑layer regression head; used inside the three‑stage BERT pipeline.
  - `BERTClassificationModel`: same backbone / aux‑tower structure with a classification head for discrete engagement classes, including an optional binary‑output mode.

The high‑level architecture of the supervised BERT regressor and the embedding‑based transformer regressor is illustrated in:

- `docs/bert_models_shapes.puml` (source)

You can render or inspect this diagram locally or on GitHub using a PlantUML viewer.

### BERT training pipeline

For BERT‑based models, the code implements a three‑stage pipeline in `model.py` (`BERTPipeline`):

1. **DAPT – Domain‑Adaptive Pre‑Training**  
   Masked Language Modeling (MLM) on a large corpus of posts **and** comments, adapting the backbone to the social‑media domain.
2. **TAPT – Task‑Adaptive Pre‑Training**  
   MLM on posts only (labels stripped), bringing the backbone closer to the downstream task distribution.
3. **Supervised regression / classification**  
   Two‑phase fine‑tuning on labeled posts:
   - **Phase A (frozen)**: freeze BERT, train only the regression/classification head (and aux tower).
   - **Phase B (unfrozen)**: selectively unfreeze BERT (all layers or top‑K) and continue fine‑tuning with a smaller learning rate and early stopping.

Each stage saves per‑epoch checkpoints with metadata so interrupted runs can be resumed safely and best checkpoints are easy to recover.

The control flow of this pipeline is captured in:

- `docs/bert_pipeline_training.puml` (source)

### Data expectations

The repository **does not ship any raw social‑media data** or pre‑trained weights. To run the experiments yourself, you need:

- A posts table (e.g. from YikYak or similar) with at least:
  - `text`: the post body as a string.
  - `likes` or `votes`: integer engagement counts.
  - Optional metadata fields used to derive auxiliary features (timestamps, lengths, simple counters, etc.).
- Optionally, a comments table for DAPT (domain pre‑training) containing a `text` column.

The typical preprocessing flow is:

1. Run `data_prep.py` to:
   - Clean and split posts into train/val/test sets.
   - Compute and persist auxiliary feature matrices (e.g. `X_aux_train.npy`, etc.).
   - Optionally derive percentile or class labels.
2. Run `embeddings.py` to:
   - Encode post text with a sentence‑transformer (e.g. `all‑MiniLM‑L6‑v2`).
   - Save `X_train.npy`, `X_val.npy`, `X_test.npy`, and their targets.

All file names and schemas are configurable in the scripts; the above is a typical layout.

### Setup and installation

1. **Create and activate a virtual environment**:

   ```bash
   python -m venv .venv
   source .venv/bin/activate  # Linux/macOS
   # .venv\\Scripts\\activate  # Windows (PowerShell)
   ```

2. **Install dependencies** (example — adjust to your environment):

   ```bash
   pip install -r requirements.txt
   ```

### Running training and evaluation

The exact CLI options may vary, but a typical workflow looks like:

#### 1. Train an embedding‑based regressor

After preparing embeddings and auxiliary features:

```bash
cd predictor/social-media-predictor

python train.py \
  --model-type twotower \
  --embed-dir embedded_data/ \
  --batch-size 64 \
  --epochs 20
```

This trains a `TwoTowerMLPRegressor` on pre‑computed 384‑dim embeddings plus aux features and writes checkpoints (e.g. under a `checkpoints/` directory).

#### 2. Run the BERT pipeline (DAPT → TAPT → supervised)

Once you have a posts/comments SQLite database:

```bash
cd predictor/social-media-predictor

python train.py \
  --model-type bert_pipeline \
  --db-path path/to/yikyak.db \
  --ckpt-dir checkpoints/bert_pipeline \
  --dapt-epochs 3 \
  --tapt-epochs 5 \
  --frozen-epochs 10 \
  --unfrozen-epochs 20
```

Internally this:

- Runs DAPT and TAPT via `BERTPipeline.run_dapt` / `run_tapt`.
- Builds `BERTRegressionModel` and runs the two‑phase supervised fine‑tuning with early stopping.

#### 3. Evaluate a saved checkpoint

```bash
cd predictor/social-media-predictor

python evaluate.py \
  --model-type twotower \
  --checkpoint path/to/checkpoint.pt \
  --embed-dir embedded_data/
```

This loads the appropriate model class, restores weights, and reports metrics such as RMSE, MAE, and accuracy at fixed tolerances.

### Using a trained model for inference

Once you have a trained checkpoint, you can either use `predict.py` or import the model in your own code.

Minimal example (regression over embeddings):

```bash
python3 predict.py --text 'this is a test!' --model checkpoints/model.ptrom
```

For BERT‑based models and the full `BERTPipeline`, see the helpers and factories in `model.py`.

### Reports and documentation

Alongside the source code, this project includes:

- **Diagram sources**: PlantUML `.puml` files in `docs/` that capture:
  - The BERT training pipeline (`bert_pipeline_training.puml`).
  - The supervised BERT regressor and embedding‑based transformer regressor shapes (`bert_models_shapes.puml`).
- **Rendered diagrams**: you can generate PNG/SVG diagrams locally using PlantUML, or embed the sources directly into your own documentation.
- **Project proposal and report** (in `docs/`): experiments, hyperparameter searches, and ablation summaries on different model families.

These artifacts are meant to make the research and engineering decisions behind the codebase transparent and reusable.

### Limitations and ethical considerations

- **Data bias**: models inherit biases from the training corpus (e.g. community norms, topic distribution, historical moderation decisions). Use care when applying engagement predictions across communities or time periods.
- **Prediction uncertainty**: engagement is heavily influenced by factors not observed in the data (network effects, front‑page placement, etc.), so predictions should be treated as **noisy signals**, not oracles.
- **Responsible use**: avoid using this project to manipulate users or amplify harmful content. Treat it as a tool for analysis, experimentation, and learning rather than a production recommendation engine.
