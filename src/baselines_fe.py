"""Phase 2: Baselines, Custom NB Verification & Feature Engineering (src/baselines_fe.py)."""

from __future__ import annotations

import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.custom_models import (
    ScratchMultinomialNB,
    ScratchTfidfVectorizer,
    verify_scratch_vs_sklearn,
)
from src.utils import (
    compute_metrics,
    count_sklearn_params,
    ensure_dirs,
    load_config,
    load_rotten_tomatoes_data,
    measure_inference_latency,
    save_predictions,
    set_seed,
    upsert_metrics_rows,
)

NEGATION_WORDS = {
    "not", "no", "never", "neither", "nor", "nothing", "nowhere", "none",
    "hardly", "scarcely", "barely", "without", "cannot", "cant", "dont",
    "doesnt", "didnt", "isnt", "arent", "wasnt", "werent", "wont", "wouldnt",
    "shouldnt", "couldnt", "hasnt", "havent", "hadnt",
}
CLAUSE_PUNCT = {",", ".", ";", ":", "!", "?", "--", "-", "but", "however", "yet", "though", "although"}


class NegationTagger(BaseEstimator, TransformerMixin):
    """Domain-aware negation scope tagger (e.g., 'not very good' -> 'not NOT_very NOT_good').

    Handles Rotten Tomatoes pre-tokenized contractions such as `don 't` -> `dont`.
    Stateless transformer, safe inside sklearn.pipeline.Pipeline.
    """

    def __init__(self, scope: int = 3) -> None:
        self.scope = scope

    def fit(self, X: Any, y: Any = None) -> "NegationTagger":
        return self

    def _transform_one(self, text: str) -> str:
        # Merge pre-tokenized contractions like "don 't" -> "dont", "n 't" -> "nt"
        norm = re.sub(r"\b(\w+)\s+'t\b", r"\1t", text.lower())
        norm = re.sub(r"\bn't\b", " not", norm)
        tokens = re.findall(r"[a-zA-Z']+|[.,;!?-]", norm)
        out: List[str] = []
        neg_remaining = 0
        for tok in tokens:
            if tok in CLAUSE_PUNCT:
                neg_remaining = 0
                if tok.isalpha():
                    out.append(tok)
                continue
            if tok in NEGATION_WORDS or tok.endswith("n't"):
                out.append(tok)
                neg_remaining = self.scope
            elif neg_remaining > 0:
                out.append(f"not_{tok}")
                neg_remaining -= 1
            else:
                out.append(tok)
        return " ".join(out)

    def transform(self, X: Any) -> List[str]:
        return [self._transform_one(str(doc)) for doc in X]


def evaluate_pipeline(
    name: str,
    phase: str,
    category: str,
    pipeline: Pipeline,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cv: RepeatedStratifiedKFold,
    run_cv: bool = True,
    notes: str = "",
) -> Tuple[Dict[str, Any], Pipeline, np.ndarray, np.ndarray]:
    """Run Repeated Stratified K-Fold CV on train+val, and fit on train -> eval on val & test."""
    cv_acc_mean = cv_acc_std = cv_f1_mean = cv_f1_std = np.nan

    if run_cv:
        trainval_df = pd.concat([train_df, val_df], ignore_index=True)
        cv_res = cross_validate(
            pipeline,
            trainval_df["text"],
            trainval_df["label"],
            cv=cv,
            scoring=["accuracy", "f1_macro"],
            n_jobs=-1,
        )
        cv_acc_mean = float(np.mean(cv_res["test_accuracy"]))
        cv_acc_std = float(np.std(cv_res["test_accuracy"]))
        cv_f1_mean = float(np.mean(cv_res["test_f1_macro"]))
        cv_f1_std = float(np.std(cv_res["test_f1_macro"]))

    t0 = time.perf_counter()
    pipeline.fit(train_df["text"], train_df["label"])
    train_time = time.perf_counter() - t0

    def _predict_both(texts: Any) -> Tuple[np.ndarray, np.ndarray]:
        probs = pipeline.predict_proba(texts)
        preds = np.argmax(probs, axis=1)
        return preds, probs

    val_preds, val_probs = _predict_both(val_df["text"])
    (test_preds, test_probs), infer_ms = measure_inference_latency(
        _predict_both, test_df["text"], n_samples=len(test_df), n_repeats=3
    )

    val_m = compute_metrics(val_df["label"], val_preds, val_probs)
    test_m = compute_metrics(test_df["label"], test_preds, test_probs)
    n_params = count_sklearn_params(pipeline)

    row = {
        "phase": phase,
        "model_name": name,
        "category": category,
        "cv_acc_mean": cv_acc_mean,
        "cv_acc_std": cv_acc_std,
        "cv_f1_mean": cv_f1_mean,
        "cv_f1_std": cv_f1_std,
        "val_acc": val_m["accuracy"],
        "val_f1": val_m["macro_f1"],
        "val_auc": val_m["roc_auc"],
        "val_logloss": val_m["log_loss"],
        "test_acc": test_m["accuracy"],
        "test_f1": test_m["macro_f1"],
        "test_auc": test_m["roc_auc"],
        "test_logloss": test_m["log_loss"],
        "n_params_or_features": n_params,
        "train_time_sec": round(train_time, 4),
        "infer_ms_per_sample": round(infer_ms, 5),
        "notes": notes,
    }
    cv_str = f"CV={cv_acc_mean:.4f}±{cv_acc_std:.4f} | " if run_cv else ""
    print(
        f"  [{name:42s}] {cv_str}Val={val_m['accuracy']:.4f} | "
        f"Test Acc={test_m['accuracy']:.4f}, F1={test_m['macro_f1']:.4f}, "
        f"AUC={test_m['roc_auc']:.4f} | params={n_params:,} | {infer_ms:.4f} ms/ex"
    )
    return row, pipeline, val_probs, test_probs


def run_baselines_and_fe() -> None:
    cfg = load_config()
    seed = int(cfg["project"]["seed"])
    set_seed(seed)
    dirs = ensure_dirs(cfg)

    train_df, val_df, test_df = load_rotten_tomatoes_data(cfg)

    # Step 1: Verify from-scratch implementation parity (< 0.5% accuracy diff)
    parity = verify_scratch_vs_sklearn()

    n_splits = int(cfg["cross_validation"]["n_splits"])
    n_repeats = int(cfg["cross_validation"]["n_repeats"])
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    print(f"\n[Phase 2] Running Baselines with {n_splits}-fold x {n_repeats}-repeat Stratified CV...")

    rows: List[Dict[str, Any]] = []
    best_fe_val_acc = -1.0
    best_fe_info: Dict[str, Any] = {}

    # ------------------------------------------------------------------
    # Part A: Baselines (Custom Scratch NB, Sklearn NB, kNN, LogReg, SVM)
    # ------------------------------------------------------------------
    baseline_specs: List[Tuple[str, str, Pipeline, str]] = [
        (
            "Scratch TF-IDF + Scratch MNB",
            "Custom",
            Pipeline(
                [
                    ("tfidf", ScratchTfidfVectorizer(ngram_range=(1, 1), min_df=1)),
                    ("clf", ScratchMultinomialNB(alpha=1.0)),
                ]
            ),
            f"From-scratch implementation; diff vs sklearn={parity['acc_diff']:.6f}",
        ),
        (
            "Sklearn TF-IDF + MultinomialNB",
            "Traditional",
            Pipeline(
                [
                    ("tfidf", TfidfVectorizer(ngram_range=(1, 1), min_df=1)),
                    ("clf", MultinomialNB(alpha=1.0)),
                ]
            ),
            "Baseline unigram TF-IDF + MNB",
        ),
    ]

    for k in cfg["feature_engineering"]["knn_k_values"]:
        baseline_specs.append(
            (
                f"TF-IDF + kNN (k={k}, cosine)",
                "Traditional",
                Pipeline(
                    [
                        ("tfidf", TfidfVectorizer(ngram_range=(1, 1), min_df=2, sublinear_tf=True)),
                        ("clf", KNeighborsClassifier(n_neighbors=int(k), metric="cosine", weights="distance")),
                    ]
                ),
                f"Cosine distance-weighted kNN (k={k})",
            )
        )

    baseline_specs.extend(
        [
            (
                "TF-IDF (1,1) + LogisticRegression",
                "Traditional",
                Pipeline(
                    [
                        ("tfidf", TfidfVectorizer(ngram_range=(1, 1), min_df=2, sublinear_tf=True)),
                        ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=seed)),
                    ]
                ),
                "Unigram baseline LogReg",
            ),
            (
                "TF-IDF (1,1) + LinearSVC (Calibrated)",
                "Traditional",
                Pipeline(
                    [
                        ("tfidf", TfidfVectorizer(ngram_range=(1, 1), min_df=2, sublinear_tf=True)),
                        (
                            "clf",
                            CalibratedClassifierCV(
                                LinearSVC(C=0.5, random_state=seed), cv=3, method="sigmoid"
                            ),
                        ),
                    ]
                ),
                "Unigram LinearSVC with Platt scaling",
            ),
        ]
    )

    for name, cat, pipe, notes in baseline_specs:
        row, _, _, _ = evaluate_pipeline(
            name=name,
            phase="Phase2_Baseline",
            category=cat,
            pipeline=pipe,
            train_df=train_df,
            val_df=val_df,
            test_df=test_df,
            cv=cv,
            run_cv=True,
            notes=notes,
        )
        rows.append(row)

    # ------------------------------------------------------------------
    # Part B: Feature Engineering Expansion (N-grams, Char N-grams, Negation)
    # ------------------------------------------------------------------
    print("\n[Phase 2] Running Feature Engineering Expansion Experiments...")
    fe_specs: List[Tuple[str, Pipeline, str]] = [
        (
            "FE: Word (1,2) + LogReg",
            Pipeline(
                [
                    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
                    ("clf", LogisticRegression(C=2.0, max_iter=1000, random_state=seed)),
                ]
            ),
            "Word unigrams + bigrams",
        ),
        (
            "FE: Char (3,5) + LogReg",
            Pipeline(
                [
                    (
                        "tfidf",
                        TfidfVectorizer(
                            analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True
                        ),
                    ),
                    ("clf", LogisticRegression(C=2.0, max_iter=1000, random_state=seed)),
                ]
            ),
            "Character 3-5 grams within word boundaries",
        ),
        (
            "FE: Negation + Word (1,2) + LogReg",
            Pipeline(
                [
                    ("neg", NegationTagger(scope=3)),
                    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
                    ("clf", LogisticRegression(C=2.0, max_iter=1000, random_state=seed)),
                ]
            ),
            "Negation scope tagging (not_good) + word (1,2)",
        ),
        (
            "FE: Negation Word(1,2) + Char(3,5) + LogReg",
            Pipeline(
                [
                    (
                        "features",
                        FeatureUnion(
                            [
                                (
                                    "word_neg",
                                    Pipeline(
                                        [
                                            ("neg", NegationTagger(scope=3)),
                                            (
                                                "tfidf",
                                                TfidfVectorizer(
                                                    ngram_range=(1, 2), min_df=2, sublinear_tf=True
                                                ),
                                            ),
                                        ]
                                    ),
                                ),
                                (
                                    "char",
                                    TfidfVectorizer(
                                        analyzer="char_wb",
                                        ngram_range=(3, 5),
                                        min_df=3,
                                        sublinear_tf=True,
                                    ),
                                ),
                            ]
                        ),
                    ),
                    ("clf", LogisticRegression(C=2.0, max_iter=1000, random_state=seed)),
                ]
            ),
            "Combined word(1,2)+negation and char_wb(3,5) with LogReg",
        ),
        (
            "FE: Negation Word(1,2) + Char(3,5) + LinearSVC",
            Pipeline(
                [
                    (
                        "features",
                        FeatureUnion(
                            [
                                (
                                    "word_neg",
                                    Pipeline(
                                        [
                                            ("neg", NegationTagger(scope=3)),
                                            (
                                                "tfidf",
                                                TfidfVectorizer(
                                                    ngram_range=(1, 2), min_df=2, sublinear_tf=True
                                                ),
                                            ),
                                        ]
                                    ),
                                ),
                                (
                                    "char",
                                    TfidfVectorizer(
                                        analyzer="char_wb",
                                        ngram_range=(3, 5),
                                        min_df=3,
                                        sublinear_tf=True,
                                    ),
                                ),
                            ]
                        ),
                    ),
                    (
                        "clf",
                        CalibratedClassifierCV(
                            LinearSVC(C=0.4, random_state=seed), cv=3, method="sigmoid"
                        ),
                    ),
                ]
            ),
            "Combined word(1,2)+negation and char_wb(3,5) with calibrated LinearSVC",
        ),
        (
            "FE: Negation Word(1,2) + Char(3,5) + MNB",
            Pipeline(
                [
                    (
                        "features",
                        FeatureUnion(
                            [
                                (
                                    "word_neg",
                                    Pipeline(
                                        [
                                            ("neg", NegationTagger(scope=3)),
                                            (
                                                "tfidf",
                                                TfidfVectorizer(
                                                    ngram_range=(1, 2), min_df=2, sublinear_tf=True
                                                ),
                                            ),
                                        ]
                                    ),
                                ),
                                (
                                    "char",
                                    TfidfVectorizer(
                                        analyzer="char_wb",
                                        ngram_range=(3, 5),
                                        min_df=3,
                                        sublinear_tf=True,
                                    ),
                                ),
                            ]
                        ),
                    ),
                    ("clf", MultinomialNB(alpha=0.5)),
                ]
            ),
            "Combined word(1,2)+negation and char_wb(3,5) with MNB (alpha=0.5)",
        ),
    ]

    for name, pipe, notes in fe_specs:
        row, _, val_probs, test_probs = evaluate_pipeline(
            name=name,
            phase="Phase2_FE",
            category="FeatureEngineering",
            pipeline=pipe,
            train_df=train_df,
            val_df=val_df,
            test_df=test_df,
            cv=cv,
            run_cv=True,
            notes=notes,
        )
        rows.append(row)
        if row["val_acc"] > best_fe_val_acc:
            best_fe_val_acc = row["val_acc"]
            best_fe_info = {
                "name": name,
                "val_probs": val_probs,
                "test_probs": test_probs,
            }

    # Save best traditional model predictions for Phase 3 Hybrid Ensemble
    if best_fe_info:
        print(f"\n[Phase 2] Best Traditional FE Model (by Val Acc): {best_fe_info['name']} ({best_fe_val_acc:.4f})")
        save_predictions(
            "best_traditional",
            "val",
            val_df["text"],
            val_df["label"],
            np.argmax(best_fe_info["val_probs"], axis=1),
            best_fe_info["val_probs"],
            cfg,
        )
        save_predictions(
            "best_traditional",
            "test",
            test_df["text"],
            test_df["label"],
            np.argmax(best_fe_info["test_probs"], axis=1),
            best_fe_info["test_probs"],
            cfg,
        )

    # ------------------------------------------------------------------
    # Part C: Feature Reduction (SelectKBest Chi2 & TruncatedSVD Curve)
    # ------------------------------------------------------------------
    print("\n[Phase 2] Running Feature Selection / Dimensionality Reduction Curve (Chi2 & SVD)...")
    chi2_ks: List[Any] = list(cfg["feature_engineering"]["chi2_k_values"]) + ["all"]
    fs_records: List[Dict[str, Any]] = []

    # Check total number of word(1,2) features on train set
    probe_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    probe_X = probe_vec.fit_transform(train_df["text"])
    total_feats = probe_X.shape[1]

    for k in chi2_ks:
        k_num = total_feats if k == "all" else min(int(k), total_feats)
        k_label = "All" if k == "all" else str(k)
        pipe = Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
                ("sel", SelectKBest(chi2, k=k)),
                ("clf", LogisticRegression(C=2.0, max_iter=1000, random_state=seed)),
            ]
        )
        row, _, _, _ = evaluate_pipeline(
            name=f"Chi2 SelectKBest (K={k_label}) + LogReg",
            phase="Phase2_FS",
            category="FeatureSelection",
            pipeline=pipe,
            train_df=train_df,
            val_df=val_df,
            test_df=test_df,
            cv=cv,
            run_cv=True,
            notes=f"Chi-square feature selection K={k_label} ({k_num} features)",
        )
        fs_records.append(
            {
                "method": "Chi2",
                "k_label": k_label,
                "k_value": k_num,
                "cv_acc_mean": row["cv_acc_mean"],
                "cv_acc_std": row["cv_acc_std"],
                "val_acc": row["val_acc"],
                "test_acc": row["test_acc"],
                "test_f1": row["test_f1"],
                "infer_ms": row["infer_ms_per_sample"],
            }
        )
        # Log key sweet-spot / reference points into main metrics summary
        if k in (1000, 5000, "all"):
            rows.append(row)

    # Also test TruncatedSVD (LSA) for dimensionality reduction comparison
    for n_comp in [100, 300, 500]:
        pipe_svd = Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
                ("svd", TruncatedSVD(n_components=n_comp, random_state=seed)),
                ("clf", LogisticRegression(C=2.0, max_iter=1000, random_state=seed)),
            ]
        )
        row_svd, _, _, _ = evaluate_pipeline(
            name=f"TruncatedSVD (d={n_comp}) + LogReg",
            phase="Phase2_FS",
            category="FeatureSelection",
            pipeline=pipe_svd,
            train_df=train_df,
            val_df=val_df,
            test_df=test_df,
            cv=cv,
            run_cv=False,
            notes=f"LSA TruncatedSVD dense projection d={n_comp}",
        )
        fs_records.append(
            {
                "method": "TruncatedSVD",
                "k_label": str(n_comp),
                "k_value": n_comp,
                "cv_acc_mean": np.nan,
                "cv_acc_std": np.nan,
                "val_acc": row_svd["val_acc"],
                "test_acc": row_svd["test_acc"],
                "test_f1": row_svd["test_f1"],
                "infer_ms": row_svd["infer_ms_per_sample"],
            }
        )
        if n_comp == 300:
            rows.append(row_svd)

    fs_df = pd.DataFrame(fs_records)
    fs_csv = dirs["results"] / "feature_selection_results.csv"
    fs_df.to_csv(fs_csv, index=False)
    print(f"[Phase 2] Saved feature selection results to {fs_csv}")

    # Plot figures/feature_selection_curve.png (300 dpi)
    chi2_df = fs_df[fs_df["method"] == "Chi2"].copy()
    svd_df = fs_df[fs_df["method"] == "TruncatedSVD"].copy()

    sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)
    fig, ax = plt.subplots(figsize=(8.5, 5.2))

    x_vals = chi2_df["k_value"].values
    ax.plot(
        x_vals,
        chi2_df["cv_acc_mean"] * 100,
        marker="o",
        linewidth=2.2,
        color="#1f77b4",
        label="Chi2 SelectKBest (CV Mean ± Std)",
    )
    ax.fill_between(
        x_vals,
        (chi2_df["cv_acc_mean"] - chi2_df["cv_acc_std"]) * 100,
        (chi2_df["cv_acc_mean"] + chi2_df["cv_acc_std"]) * 100,
        color="#1f77b4",
        alpha=0.18,
    )
    ax.plot(
        x_vals,
        chi2_df["test_acc"] * 100,
        marker="s",
        linestyle="--",
        linewidth=2.0,
        color="#d62728",
        label="Chi2 SelectKBest (Official Test Acc)",
    )
    ax.scatter(
        svd_df["k_value"],
        svd_df["test_acc"] * 100,
        marker="^",
        s=95,
        color="#2ca02c",
        zorder=5,
        label="TruncatedSVD / LSA (Official Test Acc)",
    )
    for _, r in svd_df.iterrows():
        ax.annotate(
            f"SVD-{int(r['k_value'])} ({r['test_acc']*100:.1f}%)",
            (r["k_value"], r["test_acc"] * 100),
            textcoords="offset points",
            xytext=(6, -12),
            fontsize=8.5,
            color="#2ca02c",
        )

    # Identify sweet spot: smallest K within 1.0% of max CV accuracy
    max_cv = chi2_df["cv_acc_mean"].max()
    sweet_candidates = chi2_df[chi2_df["cv_acc_mean"] >= max_cv - 0.01]
    if not sweet_candidates.empty:
        sweet = sweet_candidates.iloc[0]
        ax.axvline(sweet["k_value"], color="#ff7f0e", linestyle=":", linewidth=1.8)
        ax.annotate(
            f"Sweet Spot: K={sweet['k_label']}\n(CV={sweet['cv_acc_mean']*100:.2f}%, Test={sweet['test_acc']*100:.2f}%)",
            xy=(sweet["k_value"], sweet["cv_acc_mean"] * 100),
            xytext=(sweet["k_value"] * 1.18, sweet["cv_acc_mean"] * 100 - 3.2),
            arrowprops=dict(arrowstyle="->", color="#ff7f0e", lw=1.5),
            fontsize=9,
            fontweight="bold",
            color="#b35900",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#fff5e6", edgecolor="#ff7f0e"),
        )

    ax.set_xscale("log")
    ax.set_xticks(list(svd_df["k_value"]) + list(x_vals))
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.tick_params(axis="x", rotation=35)
    ax.set_xlabel("Number of Features / Latent Dimensions (Log Scale)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Feature Selection & Dimensionality Reduction Trade-off (TF-IDF + LogReg)")
    ax.legend(loc="lower right", frameon=True)
    plt.tight_layout()
    fig_path = dirs["figures"] / "feature_selection_curve.png"
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Phase 2] Saved feature selection figure to {fig_path}")

    upsert_metrics_rows(rows, cfg)


if __name__ == "__main__":
    run_baselines_and_fe()
