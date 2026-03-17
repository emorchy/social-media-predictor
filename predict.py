#!/usr/bin/env python3
"""
Prediction utility for the YikYak vote predictor.

Accepts post text (directly or via config file) and an optional config file 
(JSON or YAML) with auxiliary inputs. Loads a trained model checkpoint and 
outputs predictions based on the model type (regression or classification).

Features:
    --date-spread: Visualize prediction probabilities across times of day
    --improve: Automatically improve text to maximize predicted votes

Example usage:
    # Basic prediction
    python predictor/predict.py "Anyone studying?" --model best_bert.pt
    
    # Time spread visualization
    python predictor/predict.py "Anyone studying?" --model best_bert.pt --date-spread
    
    # Text improvement
    python predictor/predict.py "Anyone studying?" --model best_bert.pt --improve
"""

import json
import sys
import argparse
import string
import itertools
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

try:
    from predictor.model import BERTPipeline, get_device
    from predictor.data_prep import (
        CLASS_LABELS,
        DEFAULT_CLASS_BOUNDARIES,
        _count_emoji,
        get_auxiliary_column_names,
    )
    from predictor.evaluate import _norm_ppf
except ImportError:
    from model import BERTPipeline, get_device
    from data_prep import (
        CLASS_LABELS,
        DEFAULT_CLASS_BOUNDARIES,
        _count_emoji,
        get_auxiliary_column_names,
    )
    from evaluate import _norm_ppf


PREDICTOR_DIR = Path(__file__).resolve().parent

# Common emojis for text improvement
EMOJIS = ["😂", "💀", "🔥", "😭", "🙏", "❤️", "👀", "😤", "🤔", "😩", "✨", "💯"]


def percentile_to_log_and_raw(
    p: float, week_log_mean: float, week_log_std: float
) -> Tuple[float, float]:
    """
    Convert predicted percentile to log(1+likes) and raw votes.
    Order: percentile p -> z = Φ⁻¹(p) -> log_val = mean + std*z -> raw = expm1(log_val).
    """
    z = _norm_ppf(np.array([p], dtype=float))[0]
    log_val = float(week_log_mean + week_log_std * z)
    raw_val = float(np.expm1(log_val))
    return log_val, raw_val

def load_config(config_path: Path) -> Dict[str, Any]:
    """Load config from JSON or YAML file."""
    config_path = Path(config_path)
    with open(config_path) as f:
        content = f.read()

    if config_path.suffix in (".yaml", ".yml"):
        try:
            import yaml
            return yaml.safe_load(content)
        except ImportError:
            raise ImportError("PyYAML is required for YAML configs. pip install pyyaml")
    else:
        return json.loads(content)


def compute_auxiliary_features(
    text: str,
    dt: datetime,
    base_config: Optional[Dict[str, Any]] = None,
) -> np.ndarray:
    """Compute auxiliary features from text and datetime."""
    config = base_config or {}
    features = {}

    features["day_of_week"] = config.get("day_of_week", dt.weekday())
    hour = dt.hour + dt.minute / 60.0
    features["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    features["hour_cos"] = np.cos(2 * np.pi * hour / 24)

    features["text_length"] = len(text)
    features["num_words"] = len(text.split())
    features["num_hashtags"] = text.count("#")
    features["num_punctuation"] = sum(1 for c in text if c in string.punctuation)
    features["is_question"] = int("?" in text)

    letters = "".join(c for c in text if c.isalpha())
    features["caps_ratio"] = sum(1 for c in letters if c.isupper()) / len(letters) if letters else 0.0

    features["emoji_count"] = _count_emoji(text)
    features["has_emoji"] = int(features["emoji_count"] > 0)
    features["contains_number"] = int(any(c.isdigit() for c in text))

    features["time_since_last_post"] = config.get("time_since_last_post", 0.0)
    features["week_index"] = config.get("week_index", 0)
    features["weekly_post_count"] = config.get("weekly_post_count", 100)
    features["log_weekly_post_count"] = config.get("log_weekly_post_count", np.log1p(100))
    features["week_log_like_mean"] = config.get("week_log_like_mean", 2.5)
    features["week_log_like_std"] = config.get("week_log_like_std", 1.0)

    aux_columns = get_auxiliary_column_names()
    return np.array([features[col] for col in aux_columns], dtype=np.float32)


class Predictor:
    """Reusable predictor that caches model and tokenizer."""
    
    def __init__(self, model_path: Path, device: Optional[torch.device] = None):
        self.model_path = Path(model_path)
        self.device = device or get_device()
        self._load_model()
    
    def _load_model(self):
        """Load model, tokenizer, and determine type."""
        print("Loading model...", end="", flush=True)
        self.ckpt = torch.load(self.model_path, map_location="cpu")
        model_type = self.ckpt.get("model_type", "mlp")
        
        state = self.ckpt.get("best_state_dict") or self.ckpt.get("model_state_dict")
        self.is_classification = model_type == "bert_pipeline_classification"
        if state is not None and "classification_head.1.weight" in state:
            self.is_classification = True
        
        if self.is_classification:
            if "pipeline_config" in self.ckpt:
                self.model, _, self.device, self.class_names = BERTPipeline.load_checkpoint_classification(
                    self.model_path, self.device
                )
            else:
                self.model, _, self.device, self.class_names = BERTPipeline.load_stage_checkpoint_classification(
                    self.model_path, self.device, use_best_state=False
                )
        else:
            if "pipeline_config" in self.ckpt:
                self.model, _, self.device = BERTPipeline.load_checkpoint(self.model_path, self.device)
            else:
                self.model, _, self.device = BERTPipeline.load_stage_checkpoint(
                    self.model_path, self.device, use_best_state=False
                )
            self.class_names = CLASS_LABELS
        
        pipeline_config = self.ckpt.get("pipeline_config", {})
        tokenizer_name = pipeline_config.get("base_model_name", "bert-base-uncased")
        self.max_length = pipeline_config.get("max_length", 128)
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        self.model.eval()
        print(" [DONE]")
    
    def predict(
        self,
        text: str,
        dt: datetime,
        base_config: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Make prediction for a single text at a given datetime."""
        aux_features = compute_auxiliary_features(text, dt, base_config)
        aux_tensor = torch.from_numpy(aux_features).unsqueeze(0).to(self.device)
        
        enc = self.tokenizer(
            [text],
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].to(self.device)
        attention_mask = enc["attention_mask"].to(self.device)
        
        with torch.no_grad():
            output = self.model(input_ids, attention_mask, aux_tensor)
        
        if self.is_classification:
            binary_output = getattr(self.model, "binary_output", False)
            if binary_output or (output.dim() == 2 and output.size(-1) == 1):
                # Single logit: output 0 or 1
                p = float(F.sigmoid(output.squeeze(1).cpu()).item())
                pred_class = 1 if p >= 0.5 else 0
                probs = np.array([1.0 - p, p])
            else:
                probs = F.softmax(output, dim=1).cpu().numpy()[0]
                pred_class = int(output.argmax(dim=1).cpu().item())
            return {
                "predicted_class": pred_class,
                "class_label": self.class_names[pred_class],
                "probabilities": {name: float(probs[i]) for i, name in enumerate(self.class_names)},
                "probs_array": probs,
            }
        else:
            pred_percentile = float(output.cpu().item())
            base_config = base_config or {}
            week_mean = base_config.get("week_log_like_mean", 2.5)
            week_std = base_config.get("week_log_like_std", 1.0)
            log_val, raw_val = percentile_to_log_and_raw(pred_percentile, week_mean, week_std)
            return {
                "predicted_percentile": pred_percentile,
                "predicted_log_likes": log_val,
                "predicted_votes": raw_val,
            }
    
    def predict_batch(
        self,
        texts: List[str],
        dts: List[datetime],
        base_config: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Batch prediction for efficiency."""
        aux_list = [compute_auxiliary_features(t, d, base_config) for t, d in zip(texts, dts)]
        aux_tensor = torch.from_numpy(np.stack(aux_list)).to(self.device)
        
        enc = self.tokenizer(
            texts,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].to(self.device)
        attention_mask = enc["attention_mask"].to(self.device)
        
        with torch.no_grad():
            output = self.model(input_ids, attention_mask, aux_tensor)
        
        results = []
        if self.is_classification:
            binary_output = getattr(self.model, "binary_output", False)
            if binary_output or (output.dim() == 2 and output.size(-1) == 1):
                p = F.sigmoid(output.squeeze(1)).cpu().numpy()
                pred_classes = (p >= 0.5).astype(np.int64)
                probs = np.column_stack([1.0 - p, p])
            else:
                probs = F.softmax(output, dim=1).cpu().numpy()
                pred_classes = output.argmax(dim=1).cpu().numpy()
            for i in range(len(texts)):
                results.append({
                    "predicted_class": int(pred_classes[i]),
                    "class_label": self.class_names[pred_classes[i]],
                    "probabilities": {name: float(probs[i, j]) for j, name in enumerate(self.class_names)},
                    "probs_array": probs[i],
                })
        else:
            preds = output.cpu().numpy().ravel()
            base_config = base_config or {}
            week_mean = base_config.get("week_log_like_mean", 2.5)
            week_std = base_config.get("week_log_like_std", 1.0)
            for p in preds:
                p_f = float(p)
                log_val, raw_val = percentile_to_log_and_raw(p_f, week_mean, week_std)
                results.append({
                    "predicted_percentile": p_f,
                    "predicted_log_likes": log_val,
                    "predicted_votes": raw_val,
                })
        
        return results
    
    def get_expected_class_score(self, probs: np.ndarray) -> float:
        """Compute expected class index as a score (higher = better)."""
        return sum(i * p for i, p in enumerate(probs))


def run_date_spread(
    predictor: Predictor,
    text: str,
    base_config: Optional[Dict[str, Any]] = None,
    start_dt: Optional[datetime] = None,
):
    """Visualize prediction across 24 hours in 15-minute increments."""
    import matplotlib.pyplot as plt
    
    if start_dt is None:
        start_dt = datetime.now().replace(second=0, microsecond=0)
    
    # Round to nearest 15 minutes
    minute = (start_dt.minute // 15) * 15
    start_dt = start_dt.replace(minute=minute)
    
    # Generate 96 time points (24 hours * 4 per hour)
    time_points = [start_dt + timedelta(minutes=15 * i) for i in range(96)]
    
    plt.ion()
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    
    results = []
    times_str = []
    scores = []
    class_probs = {name: [] for name in predictor.class_names} if predictor.is_classification else {}
    
    best_time = None
    best_score = -float('inf')
    
    for i, dt in enumerate(time_points):
        result = predictor.predict(text, dt, base_config)
        results.append(result)
        times_str.append(dt.strftime("%H:%M"))
        
        if predictor.is_classification:
            score = predictor.get_expected_class_score(result["probs_array"])
            scores.append(score)
            for name in predictor.class_names:
                class_probs[name].append(result["probabilities"][name])
            
            if score > best_score:
                best_score = score
                best_time = dt
        else:
            scores.append(result["predicted_percentile"])
            if result["predicted_percentile"] > best_score:
                best_score = result["predicted_percentile"]
                best_time = dt
        
        # Update plot every 4 points or at the end
        if (i + 1) % 4 == 0 or i == len(time_points) - 1:
            axes[0].clear()
            axes[1].clear()
            
            x = range(len(scores))
            
            if predictor.is_classification:
                # Stacked area chart for class probabilities
                bottom = np.zeros(len(scores))
                colors = plt.cm.RdYlGn(np.linspace(0.1, 0.9, len(predictor.class_names)))
                for j, name in enumerate(predictor.class_names):
                    axes[0].fill_between(x, bottom, bottom + class_probs[name], 
                                        label=name, alpha=0.7, color=colors[j])
                    bottom = bottom + np.array(class_probs[name])
                axes[0].set_ylabel("Probability")
                axes[0].legend(loc="upper right")
                axes[0].set_title(f"Class Probabilities Over Time\nText: \"{text[:50]}...\"" if len(text) > 50 else f"Class Probabilities Over Time\nText: \"{text}\"")
            else:
                axes[0].plot(x, scores, 'b-', linewidth=2)
                axes[0].set_ylabel("Predicted Percentile")
                axes[0].set_title(f"Prediction Over Time\nText: \"{text[:50]}...\"" if len(text) > 50 else f"Prediction Over Time\nText: \"{text}\"")
            
            # Score line
            axes[1].plot(x, scores, 'g-', linewidth=2, label="Expected Score")
            if best_time:
                best_idx = (best_time - start_dt).seconds // (15 * 60)
                if best_idx < len(scores):
                    axes[1].axvline(x=best_idx, color='r', linestyle='--', label=f"Best: {best_time.strftime('%H:%M')}")
                    axes[1].scatter([best_idx], [best_score], color='r', s=100, zorder=5)
            
            axes[1].set_ylabel("Expected Class Score" if predictor.is_classification else "Percentile")
            axes[1].set_xlabel("Time")
            axes[1].legend()
            
            # Set x-ticks every hour
            tick_positions = list(range(0, len(scores), 4))
            tick_labels = [times_str[i] if i < len(times_str) else "" for i in tick_positions]
            for ax in axes:
                ax.set_xticks(tick_positions)
                ax.set_xticklabels(tick_labels, rotation=45)
                ax.set_xlim(0, 95)
                ax.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.pause(0.01)
    
    print(f"\n{'='*60}")
    print("DATE SPREAD ANALYSIS COMPLETE")
    print(f"{'='*60}")
    print(f"Best posting time: {best_time.strftime('%A %H:%M')}")
    print(f"Expected score: {best_score:.4f}")
    if predictor.is_classification:
        best_result = predictor.predict(text, best_time, base_config)
        print(f"Predicted class at best time: {best_result['class_label']}")
        print("Probabilities:")
        for name, prob in best_result["probabilities"].items():
            print(f"  {name}: {prob:.1%}")
    print(f"{'='*60}")
    
    plt.ioff()
    plt.show()


def generate_text_variants(text: str) -> List[Tuple[str, str]]:
    """Generate text variants with different modifications."""
    variants = []
    
    # Original
    variants.append((text, "original"))
    
    # Punctuation variants
    if not text.endswith("!"):
        variants.append((text + "!", "add !"))
        variants.append((text + "!!", "add !!"))
    if not text.endswith("?"):
        variants.append((text + "?", "add ?"))
        variants.append((text + "??", "add ??"))
    if not text.endswith("..."):
        variants.append((text + "...", "add ..."))
    
    # Capitalization
    if text != text.upper():
        variants.append((text.upper(), "ALL CAPS"))
    if text != text.lower():
        variants.append((text.lower(), "lowercase"))
    if text and text[0].islower():
        variants.append((text[0].upper() + text[1:], "Capitalize first"))
    
    # Emojis
    for emoji in EMOJIS[:6]:  # Use first 6 common emojis
        variants.append((text + " " + emoji, f"add {emoji}"))
        variants.append((emoji + " " + text, f"prepend {emoji}"))
    
    # Double emoji
    for emoji in EMOJIS[:3]:
        variants.append((text + " " + emoji + emoji, f"add {emoji}{emoji}"))
    
    # Question -> Statement, Statement -> Question
    if text.endswith("?"):
        variants.append((text[:-1], "remove ?"))
        variants.append((text[:-1] + "!", "? to !"))
    elif text.endswith("!"):
        variants.append((text[:-1], "remove !"))
        variants.append((text[:-1] + "?", "! to ?"))
    
    # Add "lol", "lmao", etc.
    for suffix in [" lol", " lmao", " fr", " ngl", " tbh"]:
        if suffix.strip() not in text.lower():
            variants.append((text + suffix, f"add '{suffix.strip()}'"))
    
    return variants


def run_improve(
    predictor: Predictor,
    text: str,
    base_config: Optional[Dict[str, Any]] = None,
    dt: Optional[datetime] = None,
    max_iterations: int = 10,
):
    """Iteratively improve text to maximize predicted score."""
    import matplotlib.pyplot as plt
    
    if dt is None:
        dt = datetime.now()
    
    plt.ion()
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    
    current_text = text
    history = []
    improvements = []
    
    # Get initial prediction
    initial_result = predictor.predict(current_text, dt, base_config)
    if predictor.is_classification:
        current_score = predictor.get_expected_class_score(initial_result["probs_array"])
    else:
        current_score = initial_result["predicted_percentile"]
    
    history.append({
        "text": current_text,
        "score": current_score,
        "modification": "original",
        "result": initial_result,
    })
    
    print(f"\n{'='*60}")
    print("TEXT IMPROVEMENT ANALYSIS")
    print(f"{'='*60}")
    print(f"Original: \"{current_text}\"")
    print(f"Initial score: {current_score:.4f}")
    if predictor.is_classification:
        print(f"Initial class: {initial_result['class_label']}")
    print(f"{'='*60}\n")
    
    iteration = 0
    while iteration < max_iterations:
        iteration += 1
        print(f"Iteration {iteration}: Testing variants...", end="", flush=True)
        
        variants = generate_text_variants(current_text)
        
        # Batch predict all variants
        texts = [v[0] for v in variants]
        dts = [dt] * len(texts)
        results = predictor.predict_batch(texts, dts, base_config)
        
        # Find best variant
        best_variant = None
        best_score = current_score
        best_result = None
        best_mod = None
        
        for (var_text, mod), result in zip(variants, results):
            if predictor.is_classification:
                score = predictor.get_expected_class_score(result["probs_array"])
            else:
                score = result["predicted_percentile"]
            
            if score > best_score:
                best_score = score
                best_variant = var_text
                best_result = result
                best_mod = mod
        
        print(f" found {len(variants)} variants")
        
        # Update plot
        axes[0].clear()
        axes[1].clear()
        
        # Plot score history
        scores = [h["score"] for h in history]
        axes[0].plot(scores, 'b-o', linewidth=2, markersize=8)
        axes[0].set_ylabel("Score")
        axes[0].set_xlabel("Iteration")
        axes[0].set_title("Improvement Progress")
        axes[0].grid(True, alpha=0.3)
        
        # Plot current variant scores
        var_scores = []
        for result in results:
            if predictor.is_classification:
                var_scores.append(predictor.get_expected_class_score(result["probs_array"]))
            else:
                var_scores.append(result["predicted_percentile"])
        
        colors = ['green' if s > current_score else 'red' if s < current_score else 'gray' for s in var_scores]
        axes[1].barh(range(len(var_scores)), var_scores, color=colors, alpha=0.7)
        axes[1].axvline(x=current_score, color='blue', linestyle='--', label='Current')
        axes[1].set_xlabel("Score")
        axes[1].set_ylabel("Variant")
        axes[1].set_title(f"Iteration {iteration}: Variant Scores (green=better, red=worse)")
        
        # Label only top variants
        sorted_indices = np.argsort(var_scores)[-5:]
        for idx in sorted_indices:
            mod = variants[idx][1]
            axes[1].annotate(mod, (var_scores[idx], idx), fontsize=8)
        
        axes[1].legend()
        
        plt.tight_layout()
        plt.pause(0.1)
        
        if best_variant is None:
            print(f"  No improvement found. Stopping.")
            break
        
        improvement = best_score - current_score
        improvements.append(improvement)
        
        print(f"  Best: \"{best_mod}\" -> score {best_score:.4f} (+{improvement:.4f})")
        
        current_text = best_variant
        current_score = best_score
        
        history.append({
            "text": current_text,
            "score": current_score,
            "modification": best_mod,
            "result": best_result,
        })
    
    # Final summary
    print(f"\n{'='*60}")
    print("IMPROVEMENT COMPLETE")
    print(f"{'='*60}")
    print(f"Original text:  \"{text}\"")
    print(f"Improved text:  \"{current_text}\"")
    print(f"Original score: {history[0]['score']:.4f}")
    print(f"Final score:    {current_score:.4f}")
    print(f"Total improvement: +{current_score - history[0]['score']:.4f}")
    
    if predictor.is_classification:
        print(f"\nOriginal class: {history[0]['result']['class_label']}")
        print(f"Final class:    {history[-1]['result']['class_label']}")
        print("\nFinal probabilities:")
        for name, prob in history[-1]['result']['probabilities'].items():
            orig_prob = history[0]['result']['probabilities'][name]
            diff = prob - orig_prob
            sign = "+" if diff >= 0 else ""
            print(f"  {name}: {prob:.1%} ({sign}{diff:.1%})")
    
    print(f"\nModification chain:")
    for i, h in enumerate(history):
        print(f"  {i}. [{h['modification']}] \"{h['text'][:60]}{'...' if len(h['text']) > 60 else ''}\"")
    
    print(f"{'='*60}")
    
    plt.ioff()
    plt.show()
    
    return history[-1]


def main():
    parser = argparse.ArgumentParser(
        description="Predict vote engagement for a YikYak post"
    )
    parser.add_argument(
        "text",
        type=str,
        nargs="?",
        default=None,
        help="Post text to predict (can also use --text)",
    )
    parser.add_argument(
        "--text", "-t",
        type=str,
        dest="text_flag",
        default=None,
        help="Post text to predict (overrides positional arg and config text)",
    )
    parser.add_argument(
        "--date", "-d",
        type=str,
        dest="date_flag",
        default=None,
        help="Post date to predict (overrides positional arg and config date)",
    )
    parser.add_argument(
        "--config", "-c",
        type=Path,
        default=None,
        help="Path to config file (JSON or YAML) with optional datetime and aux features",
    )
    parser.add_argument(
        "--model", "-m",
        type=Path,
        required=True,
        help="Path to trained model checkpoint",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output prediction as JSON (default: human-readable)",
    )
    parser.add_argument(
        "--date-spread",
        action="store_true",
        help="Visualize predictions across 24 hours in 15-min increments",
    )
    parser.add_argument(
        "--improve",
        action="store_true",
        help="Iteratively improve text to maximize predicted score",
    )
    parser.add_argument(
        "--improve-iterations",
        type=int,
        default=10,
        help="Max iterations for --improve (default: 10)",
    )
    args = parser.parse_args()

    # Determine text: --text flag > positional arg > config file
    text = args.text_flag or args.text
    
    # Load config if provided, otherwise use empty dict
    if args.config:
        config = load_config(args.config)
    else:
        config = {}
    
    # Override config text with CLI text if provided
    if text:
        config["text"] = text

    if args.date_flag:
        config["date"] = args.date_flag
    
    # Validate that we have text from somewhere
    if not config.get("text"):
        parser.error("Must provide text via positional argument, --text flag, or config file")
    
    text = config["text"]
    
    # Parse datetime from config
    if "datetime" in config:
        dt = datetime.fromisoformat(config["datetime"])
    elif "date" in config:
        dt = datetime.fromisoformat(config["date"])
    else:
        dt = datetime.now()
    
    # Load model
    predictor = Predictor(args.model)
    
    if args.date_spread:
        run_date_spread(predictor, text, config, dt)
    elif args.improve:
        run_improve(predictor, text, config, dt, args.improve_iterations)
    else:
        result = predictor.predict(text, dt, config)
        
        if args.json:
            # Remove numpy array before JSON serialization
            if "probs_array" in result:
                del result["probs_array"]
            print(json.dumps(result, indent=2))
        else:
            if "predicted_class" in result:
                print(f"Predicted class: {result['class_label']} (class {result['predicted_class']})")
                print("Probabilities:")
                for name, prob in result["probabilities"].items():
                    print(f"  {name}: {prob:.1%}")
            else:
                # Order: percentile -> log -> raw (same as conversion pipeline)
                print(f"Predicted percentile: {result['predicted_percentile']:.4f}")
                print(f"Predicted log(1+votes): {result['predicted_log_likes']:.4f}")
                print(f"Predicted votes: {result['predicted_votes']:.2f}")


if __name__ == "__main__":
    main()
