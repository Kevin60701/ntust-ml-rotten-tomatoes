"""Phase 4: Data Size Learning Curve & Small-Data Study (src/data_size_exp.py)."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.deep_models import finetune_transformer
from src.utils import (
    compute_metrics,
    ensure_dirs,
    get_device,
    load_config,
    load_rotten_tomatoes_data,
    set_seed,
)


def sample_stratified_subset(df: pd.DataFrame, frac: float, seed: int) -> pd.DataFrame:
    """Stratified subsample of training data at given fraction."""
    if frac >= 0.9999:
        return df.copy().reset_index(drop=True)
    splitter = StratifiedShuffleSplit(n_splits=1, train_size=frac, random_state=seed)
    idx, _ = next(splitter.split(df["text"], df["label"]))
    return df.iloc[idx].copy().reset_index(drop=True)


def run_data_size_experiment() -> None:
    cfg = load_config()
    seed = int(cfg["project"]["seed"])
    set_seed(seed)
    dirs = ensure_dirs(cfg)
    device = get_device()

    train_df, val_df, test_df = load_rotten_tomatoes_data(cfg)
    fractions: List[float] = [float(f) for f in cfg["data_size_experiment"]["fractions"]]
    dl_model_name: str = cfg["data_size_experiment"]["dl_model_for_curve"]

    records: List[Dict[str, Any]] = []
    print(f"\n[Phase 4] Running Learning Curve across fractions: {fractions}")

    for frac in fractions:
        sub_df = sample_stratified_subset(train_df, frac, seed)
        n_sub = len(sub_df)
        print(f"\n--- Fraction {frac*100:.0f}% (n_train = {n_sub}) ---")

        # 1. Traditional Model A: TF-IDF + MultinomialNB
        pipe_nb = Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
                ("clf", MultinomialNB(alpha=1.0)),
            ]
        )
        t0 = time.perf_counter()
        pipe_nb.fit(sub_df["text"], sub_df["label"])
        t_nb = time.perf_counter() - t0
        nb_probs = pipe_nb.predict_proba(test_df["text"])
        nb_preds = np.argmax(nb_probs, axis=1)
        nb_m = compute_metrics(test_df["label"], nb_preds, nb_probs)
        records.append(
            {
                "fraction": frac,
                "n_train": n_sub,
                "model": "TF-IDF + MultinomialNB",
                "test_acc": nb_m["accuracy"],
                "test_f1": nb_m["macro_f1"],
                "test_auc": nb_m["roc_auc"],
                "test_logloss": nb_m["log_loss"],
                "train_time_sec": round(t_nb, 4),
            }
        )
        print(f"  TF-IDF + MultinomialNB   | Test Acc={nb_m['accuracy']:.4f}, F1={nb_m['macro_f1']:.4f}")

        # 2. Traditional Model B: TF-IDF + Logistic Regression
        pipe_lr = Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
                ("clf", LogisticRegression(C=2.0, max_iter=1000, random_state=seed)),
            ]
        )
        t0 = time.perf_counter()
        pipe_lr.fit(sub_df["text"], sub_df["label"])
        t_lr = time.perf_counter() - t0
        lr_probs = pipe_lr.predict_proba(test_df["text"])
        lr_preds = np.argmax(lr_probs, axis=1)
        lr_m = compute_metrics(test_df["label"], lr_preds, lr_probs)
        records.append(
            {
                "fraction": frac,
                "n_train": n_sub,
                "model": "TF-IDF + LogisticRegression",
                "test_acc": lr_m["accuracy"],
                "test_f1": lr_m["macro_f1"],
                "test_auc": lr_m["roc_auc"],
                "test_logloss": lr_m["log_loss"],
                "train_time_sec": round(t_lr, 4),
            }
        )
        print(f"  TF-IDF + LogisticReg     | Test Acc={lr_m['accuracy']:.4f}, F1={lr_m['macro_f1']:.4f}")

        # 3. Foundation Model: Pretrained Transformer (extra epochs in low-data regime so it converges)
        dl_epochs = 6 if frac <= 0.05 else (4 if frac <= 0.10 else int(cfg["deep_learning"]["epochs"]))
        dl_row, _, _ = finetune_transformer(
            model_name=dl_model_name,
            train_texts=sub_df["text"].tolist(),
            train_labels=sub_df["label"].tolist(),
            val_texts=val_df["text"].tolist(),
            val_labels=val_df["label"].tolist(),
            test_texts=test_df["text"].tolist(),
            test_labels=test_df["label"].tolist(),
            cfg=cfg,
            device=device,
            epochs_override=dl_epochs,
        )
        records.append(
            {
                "fraction": frac,
                "n_train": n_sub,
                "model": dl_model_name,
                "test_acc": dl_row["test_acc"],
                "test_f1": dl_row["test_f1"],
                "test_auc": dl_row["test_auc"],
                "test_logloss": dl_row["test_logloss"],
                "train_time_sec": dl_row["train_time_sec"],
            }
        )

    lc_df = pd.DataFrame(records)
    out_csv = dirs["results"] / "learning_curve.csv"
    lc_df.to_csv(out_csv, index=False)
    print(f"\n[Phase 4] Saved learning curve data to {out_csv}")

    # Plot figures/learning_curve.png (300 dpi)
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0))

    palette = {
        "TF-IDF + MultinomialNB": "#1f77b4",
        "TF-IDF + LogisticRegression": "#2ca02c",
        dl_model_name: "#d62728",
    }
    markers = {
        "TF-IDF + MultinomialNB": "o",
        "TF-IDF + LogisticRegression": "s",
        dl_model_name: "^",
    }

    left_offsets = {
        "distilbert-base-uncased": (0, 10),
        "TF-IDF + MultinomialNB": (24, -2),
        "TF-IDF + LogisticRegression": (0, -14),
    }
    right_offsets = {
        "distilbert-base-uncased": (0, 8),
        "TF-IDF + MultinomialNB": (0, 8),
        "TF-IDF + LogisticRegression": (0, -14),
    }

    for ax, metric_col, ylabel, title in [
        (axes[0], "test_acc", "Official Test Accuracy (%)", "Learning Curve: Test Accuracy vs. Training Size"),
        (axes[1], "test_f1", "Official Test Macro-F1 (%)", "Learning Curve: Macro-F1 vs. Training Size"),
    ]:
        for model_label, grp in lc_df.groupby("model", sort=False):
            ax.plot(
                grp["n_train"],
                grp[metric_col] * 100,
                marker=markers.get(model_label, "o"),
                linewidth=2.2,
                markersize=7,
                color=palette.get(model_label, "#333333"),
                label=model_label,
            )
            # Annotate endpoints (1% and 100%) with clean non-overlapping offsets
            for idx_pt, off_map in [(0, left_offsets), (len(grp) - 1, right_offsets)]:
                r_pt = grp.iloc[idx_pt]
                ax.annotate(
                    f"{r_pt[metric_col]*100:.1f}%",
                    (r_pt["n_train"], r_pt[metric_col] * 100),
                    textcoords="offset points",
                    xytext=off_map.get(model_label, (0, 7)),
                    ha="center",
                    fontsize=8.5,
                    fontweight="bold" if model_label == dl_model_name else "normal",
                    color=palette.get(model_label, "#333333"),
                )
        ax.set_xscale("log")
        x_ticks = sorted(lc_df["n_train"].unique())
        ax.set_xticks(x_ticks)
        ax.set_xticklabels([f"{n}\n({int(round(n/len(train_df)*100))}%)" for n in x_ticks], fontsize=8.5)
        ax.set_xlabel("Training Set Size (Log Scale)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(loc="lower right", frameon=True)

    plt.tight_layout()
    fig_path = dirs["figures"] / "learning_curve.png"
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Phase 4] Saved learning curve figure to {fig_path}")


if __name__ == "__main__":
    run_data_size_experiment()
