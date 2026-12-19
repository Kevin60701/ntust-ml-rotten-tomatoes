"""Shared utilities for NTUST CSIE ML Final Project (Rotten Tomatoes)."""

from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import yaml
from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_config(config_path: Optional[Path] = None) -> Dict[str, Any]:
    """Load centralized YAML configuration."""
    path = Path(config_path) if config_path else PROJECT_ROOT / "config.yaml"
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg


def resolve_path(rel_path: str) -> Path:
    """Resolve a path relative to PROJECT_ROOT and ensure parent exists."""
    p = PROJECT_ROOT / rel_path
    return p


def ensure_dirs(cfg: Dict[str, Any]) -> Dict[str, Path]:
    """Ensure all configured output directories exist."""
    paths = {
        "results": resolve_path(cfg["paths"]["results_dir"]),
        "figures": resolve_path(cfg["paths"]["figures_dir"]),
        "data": resolve_path(cfg["paths"]["data_dir"]),
        "raw": resolve_path(cfg["paths"]["data_dir"]) / "raw",
        "processed": resolve_path(cfg["paths"]["data_dir"]) / "processed",
        "predictions": resolve_path(cfg["paths"]["results_dir"]) / "predictions",
    }
    for p in paths.values():
        p.mkdir(parents=True, exist_ok=True)
    return paths


def set_seed(seed: int = 42) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Detect best available hardware accelerator (CUDA > MPS > CPU)."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"[Hardware] Using CUDA GPU: {name} ({vram_gb:.2f} GB VRAM)")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
        print("[Hardware] Using Apple MPS GPU")
    else:
        device = torch.device("cpu")
        print("[Hardware] No GPU detected. Falling back to CPU (lightweight mode recommended).")
    return device


def load_rotten_tomatoes_data(
    cfg: Dict[str, Any],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load cornell-movie-review-data/rotten_tomatoes with local CSV caching."""
    dirs = ensure_dirs(cfg)
    raw_dir = dirs["raw"]
    train_csv = raw_dir / "train.csv"
    val_csv = raw_dir / "validation.csv"
    test_csv = raw_dir / "test.csv"

    if train_csv.exists() and val_csv.exists() and test_csv.exists():
        train_df = pd.read_csv(train_csv)
        val_df = pd.read_csv(val_csv)
        test_df = pd.read_csv(test_csv)
    else:
        ds_name = cfg["project"]["dataset_name"]
        print(f"[Data] Downloading '{ds_name}' from Hugging Face...")
        ds = load_dataset(ds_name)
        train_df = ds["train"].to_pandas()
        val_df = ds["validation"].to_pandas()
        test_df = ds["test"].to_pandas()
        train_df.to_csv(train_csv, index=False)
        val_df.to_csv(val_csv, index=False)
        test_df.to_csv(test_csv, index=False)

    # Strict guardrail verification on dataset split sizes
    assert len(train_df) == 8530, f"Expected 8530 train rows, got {len(train_df)}"
    assert len(val_df) == 1066, f"Expected 1066 validation rows, got {len(val_df)}"
    assert len(test_df) == 1066, f"Expected 1066 test rows, got {len(test_df)}"

    for df in (train_df, val_df, test_df):
        df["text"] = df["text"].astype(str)
        df["label"] = df["label"].astype(int)

    return train_df, val_df, test_df


def compute_metrics(
    y_true: Iterable[int],
    y_pred: Iterable[int],
    y_prob: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute unified binary classification metrics: Accuracy, Macro-F1, ROC-AUC, Log-Loss."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)

    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    macro_f1 = float(f1_score(y_true_arr, y_pred_arr, average="macro"))

    roc_auc = float("nan")
    ll = float("nan")

    if y_prob is not None:
        prob_arr = np.asarray(y_prob, dtype=float)
        if prob_arr.ndim == 2 and prob_arr.shape[1] == 2:
            pos_prob = prob_arr[:, 1]
        else:
            pos_prob = prob_arr.ravel()
        pos_prob_clipped = np.clip(pos_prob, 1e-7, 1.0 - 1e-7)
        try:
            roc_auc = float(roc_auc_score(y_true_arr, pos_prob_clipped))
        except ValueError:
            roc_auc = float("nan")
        try:
            ll = float(log_loss(y_true_arr, pos_prob_clipped, labels=[0, 1]))
        except ValueError:
            ll = float("nan")

    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "roc_auc": roc_auc,
        "log_loss": ll,
    }


def measure_inference_latency(
    fn: Callable[[Any], Any],
    X: Any,
    n_samples: int,
    n_repeats: int = 3,
) -> Tuple[Any, float]:
    """Measure average inference latency in milliseconds per sample."""
    # Warm-up run
    out = fn(X)
    t0 = time.perf_counter()
    for _ in range(n_repeats):
        out = fn(X)
    elapsed = time.perf_counter() - t0
    ms_per_sample = (elapsed / n_repeats) * 1000.0 / max(1, n_samples)
    return out, float(ms_per_sample)


def count_torch_params(model: torch.nn.Module) -> int:
    """Return total number of parameters in a PyTorch model."""
    return int(sum(p.numel() for p in model.parameters()))


def count_sklearn_params(estimator: Any) -> int:
    """Estimate active parameter/feature count for a scikit-learn Pipeline or estimator."""
    # Unwrap pipeline to find final estimator and feature dimensionality
    clf = estimator
    if hasattr(estimator, "steps"):
        clf = estimator.steps[-1][1]

    # CalibratedClassifierCV
    if hasattr(clf, "calibrated_classifiers_") and clf.calibrated_classifiers_:
        base = clf.calibrated_classifiers_[0].estimator
        return count_sklearn_params(base)

    # Linear models (LogisticRegression, LinearSVC)
    if hasattr(clf, "coef_"):
        n = int(np.asarray(clf.coef_).size)
        if hasattr(clf, "intercept_"):
            n += int(np.asarray(clf.intercept_).size)
        return n

    # MultinomialNB / ScratchMultinomialNB
    if hasattr(clf, "feature_log_prob_"):
        n = int(np.asarray(clf.feature_log_prob_).size)
        if hasattr(clf, "class_log_prior_"):
            n += int(np.asarray(clf.class_log_prior_).size)
        return n

    # kNN stores training feature matrix
    if hasattr(clf, "_fit_X"):
        fit_x = clf._fit_X
        if hasattr(fit_x, "nnz"):
            return int(fit_x.nnz)
        return int(np.asarray(fit_x).size)

    return 0


METRICS_COLUMNS = [
    "phase",
    "model_name",
    "category",
    "cv_acc_mean",
    "cv_acc_std",
    "cv_f1_mean",
    "cv_f1_std",
    "val_acc",
    "val_f1",
    "val_auc",
    "val_logloss",
    "test_acc",
    "test_f1",
    "test_auc",
    "test_logloss",
    "n_params_or_features",
    "train_time_sec",
    "infer_ms_per_sample",
    "notes",
]


def upsert_metrics_rows(rows: List[Dict[str, Any]], cfg: Dict[str, Any]) -> pd.DataFrame:
    """Upsert experiment metric rows into results/metrics_summary.csv keyed by (phase, model_name)."""
    dirs = ensure_dirs(cfg)
    summary_path = dirs["results"] / "metrics_summary.csv"

    new_df = pd.DataFrame(rows)
    for col in METRICS_COLUMNS:
        if col not in new_df.columns:
            new_df[col] = np.nan
    new_df = new_df[METRICS_COLUMNS]

    if summary_path.exists():
        existing_df = pd.read_csv(summary_path)
        for col in METRICS_COLUMNS:
            if col not in existing_df.columns:
                existing_df[col] = np.nan
        existing_df = existing_df[METRICS_COLUMNS]

        new_keys = set(zip(new_df["phase"], new_df["model_name"]))
        keep_mask = [
            (p, m) not in new_keys
            for p, m in zip(existing_df["phase"], existing_df["model_name"])
        ]
        combined = pd.concat([existing_df[keep_mask], new_df], ignore_index=True)
    else:
        combined = new_df

    combined.to_csv(summary_path, index=False)
    print(f"[Metrics] Updated {summary_path} ({len(combined)} total rows).")
    return combined


def save_predictions(
    slug: str,
    split: str,
    texts: Iterable[str],
    y_true: Iterable[int],
    y_pred: Iterable[int],
    y_prob: np.ndarray,
    cfg: Dict[str, Any],
) -> Path:
    """Save split predictions & probabilities for downstream ensembling and error analysis."""
    dirs = ensure_dirs(cfg)
    prob_arr = np.asarray(y_prob, dtype=float)
    pos_prob = prob_arr[:, 1] if prob_arr.ndim == 2 else prob_arr.ravel()
    df = pd.DataFrame(
        {
            "text": list(texts),
            "y_true": np.asarray(y_true, dtype=int),
            "y_pred": np.asarray(y_pred, dtype=int),
            "prob_pos": pos_prob,
        }
    )
    out_path = dirs["predictions"] / f"{slug}_{split}.csv"
    df.to_csv(out_path, index=False)
    return out_path


def load_predictions(slug: str, split: str, cfg: Dict[str, Any]) -> Optional[pd.DataFrame]:
    """Load saved predictions CSV if present."""
    dirs = ensure_dirs(cfg)
    path = dirs["predictions"] / f"{slug}_{split}.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)


def save_json(obj: Any, path: Path) -> None:
    """Save JSON with clean UTF-8 formatting."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
