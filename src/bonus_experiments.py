"""Phase 5: Bonus Experiments — Domain Knowledge (F), Transfer Learning (K), LLM Interface (I/J)."""

from __future__ import annotations

import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.deep_models import finetune_transformer
from src.utils import (
    compute_metrics,
    count_sklearn_params,
    ensure_dirs,
    get_device,
    load_config,
    load_predictions,
    load_rotten_tomatoes_data,
    measure_inference_latency,
    set_seed,
    upsert_metrics_rows,
)

CONTRAST_RE = re.compile(
    r"\b(but|yet|however|though|although|nevertheless|nonetheless|still|despite|unfortunately)\b",
    re.IGNORECASE,
)


class PostContrastiveExtractor(BaseEstimator, TransformerMixin):
    """Extract only the evaluative clause appearing AFTER the last contrastive discourse marker."""

    def fit(self, X: Any, y: Any = None) -> "PostContrastiveExtractor":
        return self

    @staticmethod
    def _extract_post(text: str) -> str:
        matches = list(CONTRAST_RE.finditer(text))
        if not matches:
            return ""
        last_m = matches[-1]
        return text[last_m.end() :].strip()

    def transform(self, X: Any) -> List[str]:
        return [self._extract_post(str(doc)) for doc in X]


def run_bonus_domain_knowledge(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cfg: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Bonus F: Contrastive Discourse Post-Clause Weighting vs Standard TF-IDF."""
    print("\n[Phase 5 - Bonus F] Domain Knowledge: Contrastive Discourse Clause Weighting...")
    seed = int(cfg["project"]["seed"])
    dirs = ensure_dirs(cfg)

    test_has_contrast = test_df["text"].str.contains(CONTRAST_RE).values
    val_has_contrast = val_df["text"].str.contains(CONTRAST_RE).values
    print(
        f"  Contrastive test subset size: {int(test_has_contrast.sum())}/{len(test_df)} "
        f"({test_has_contrast.mean()*100:.1f}%)"
    )

    # Tune post-clause weight strictly on validation set
    best_weight = 1.5
    best_val_acc = -1.0
    for w in [0.75, 1.0, 1.25, 1.5, 2.0]:
        probe_pipe = Pipeline(
            [
                (
                    "features",
                    FeatureUnion(
                        transformer_list=[
                            ("full", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
                            (
                                "post_clause",
                                Pipeline(
                                    [
                                        ("extract", PostContrastiveExtractor()),
                                        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
                                    ]
                                ),
                            ),
                        ],
                        transformer_weights={"full": 1.0, "post_clause": w},
                    ),
                ),
                ("clf", LogisticRegression(C=2.0, max_iter=1000, random_state=seed)),
            ]
        )
        probe_pipe.fit(train_df["text"], train_df["label"])
        val_acc = float((probe_pipe.predict(val_df["text"]) == val_df["label"].values).mean())
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_weight = w
    print(f"  Tuned post-clause weight on validation set: w_post={best_weight} (val_acc={best_val_acc:.4f})")

    specs: List[Tuple[str, Pipeline, str]] = [
        (
            "Baseline Word(1,2) + LogReg",
            Pipeline(
                [
                    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
                    ("clf", LogisticRegression(C=2.0, max_iter=1000, random_state=seed)),
                ]
            ),
            "Control baseline without contrastive clause weighting",
        ),
        (
            "Domain-Knowledge: Contrastive-Weighted LogReg",
            Pipeline(
                [
                    (
                        "features",
                        FeatureUnion(
                            transformer_list=[
                                ("full", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
                                (
                                    "post_clause",
                                    Pipeline(
                                        [
                                            ("extract", PostContrastiveExtractor()),
                                            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
                                        ]
                                    ),
                                ),
                            ],
                            transformer_weights={"full": 1.0, "post_clause": best_weight},
                        ),
                    ),
                    ("clf", LogisticRegression(C=2.0, max_iter=1000, random_state=seed)),
                ]
            ),
            f"Bonus F: Full TF-IDF + {best_weight}x Post-Contrastive Clause TF-IDF (LogReg)",
        ),
        (
            "Baseline Word(1,2) + LinearSVC",
            Pipeline(
                [
                    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
                    ("clf", CalibratedClassifierCV(LinearSVC(C=0.4, random_state=seed), cv=3, method="sigmoid")),
                ]
            ),
            "Control baseline SVM without contrastive clause weighting",
        ),
        (
            "Domain-Knowledge: Contrastive-Weighted LinearSVC",
            Pipeline(
                [
                    (
                        "features",
                        FeatureUnion(
                            transformer_list=[
                                ("full", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
                                (
                                    "post_clause",
                                    Pipeline(
                                        [
                                            ("extract", PostContrastiveExtractor()),
                                            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
                                        ]
                                    ),
                                ),
                            ],
                            transformer_weights={"full": 1.0, "post_clause": best_weight},
                        ),
                    ),
                    ("clf", CalibratedClassifierCV(LinearSVC(C=0.4, random_state=seed), cv=3, method="sigmoid")),
                ]
            ),
            f"Bonus F: Full TF-IDF + {best_weight}x Post-Contrastive Clause TF-IDF (LinearSVC)",
        ),
    ]

    detail_rows: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []

    for name, pipe, notes in specs:
        t0 = time.perf_counter()
        pipe.fit(train_df["text"], train_df["label"])
        train_time = time.perf_counter() - t0

        def _pred(x: Any) -> Tuple[np.ndarray, np.ndarray]:
            p = pipe.predict_proba(x)
            return np.argmax(p, axis=1), p

        val_preds, val_probs = _pred(val_df["text"])
        (test_preds, test_probs), infer_ms = measure_inference_latency(
            _pred, test_df["text"], n_samples=len(test_df), n_repeats=3
        )

        val_m = compute_metrics(val_df["label"], val_preds, val_probs)
        test_m = compute_metrics(test_df["label"], test_preds, test_probs)
        sub_m = compute_metrics(
            test_df["label"].values[test_has_contrast],
            test_preds[test_has_contrast],
            test_probs[test_has_contrast],
        )
        val_sub_m = compute_metrics(
            val_df["label"].values[val_has_contrast],
            val_preds[val_has_contrast],
            val_probs[val_has_contrast],
        )

        print(
            f"  [{name:48s}] Full Test={test_m['accuracy']:.4f} | "
            f"Contrastive Subset Test={sub_m['accuracy']:.4f} (Val Sub={val_sub_m['accuracy']:.4f})"
        )
        detail_rows.append(
            {
                "model_name": name,
                "full_val_acc": val_m["accuracy"],
                "contrast_val_acc": val_sub_m["accuracy"],
                "full_test_acc": test_m["accuracy"],
                "full_test_f1": test_m["macro_f1"],
                "contrast_test_acc": sub_m["accuracy"],
                "contrast_test_f1": sub_m["macro_f1"],
                "n_contrast_test": int(test_has_contrast.sum()),
            }
        )

        if name.startswith("Domain-Knowledge"):
            summary_rows.append(
                {
                    "phase": "Phase5_Bonus",
                    "model_name": name,
                    "category": "Bonus_Domain",
                    "cv_acc_mean": np.nan,
                    "cv_acc_std": np.nan,
                    "cv_f1_mean": np.nan,
                    "cv_f1_std": np.nan,
                    "val_acc": val_m["accuracy"],
                    "val_f1": val_m["macro_f1"],
                    "val_auc": val_m["roc_auc"],
                    "val_logloss": val_m["log_loss"],
                    "test_acc": test_m["accuracy"],
                    "test_f1": test_m["macro_f1"],
                    "test_auc": test_m["roc_auc"],
                    "test_logloss": test_m["log_loss"],
                    "n_params_or_features": count_sklearn_params(pipe),
                    "train_time_sec": round(train_time, 4),
                    "infer_ms_per_sample": round(infer_ms, 5),
                    "notes": f"{notes}; Contrastive subset acc={sub_m['accuracy']:.4f}",
                }
            )

    out_csv = dirs["results"] / "bonus_domain_knowledge.csv"
    pd.DataFrame(detail_rows).to_csv(out_csv, index=False)
    print(f"[Phase 5 - Bonus F] Saved detailed results to {out_csv}")
    return summary_rows


def run_bonus_transfer_learning(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cfg: Dict[str, Any],
    device: Any,
) -> List[Dict[str, Any]]:
    """Bonus K: Cross-Length Domain Transfer (Short <-> Long Reviews) & Optional IMDB Transfer."""
    print("\n[Phase 5 - Bonus K] Transfer Learning: Cross-Length Domain Adaptation (Short <-> Long)...")
    seed = int(cfg["project"]["seed"])
    dirs = ensure_dirs(cfg)

    train_lens = train_df["text"].str.split().str.len()
    median_len = int(train_lens.median())
    print(f"  Train median word length split threshold: <= {median_len} words (Short) vs > {median_len} words (Long)")

    short_train = train_df[train_lens <= median_len].reset_index(drop=True)
    long_train = train_df[train_lens > median_len].reset_index(drop=True)

    val_lens = val_df["text"].str.split().str.len()
    short_val = val_df[val_lens <= median_len].reset_index(drop=True)
    long_val = val_df[val_lens > median_len].reset_index(drop=True)

    test_lens = test_df["text"].str.split().str.len()
    short_test = test_df[test_lens <= median_len].reset_index(drop=True)
    long_test = test_df[test_lens > median_len].reset_index(drop=True)

    # Sample 10% target-domain few-shot subsets cleanly via stratified split
    def _sample_10pct(df: pd.DataFrame) -> pd.DataFrame:
        sss = StratifiedShuffleSplit(n_splits=1, train_size=0.10, random_state=seed)
        idx, _ = next(sss.split(df["text"], df["label"]))
        return df.iloc[idx].reset_index(drop=True)

    long_fewshot = _sample_10pct(long_train)
    short_fewshot = _sample_10pct(short_train)

    transfer_rows: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []

    def _eval_lr_transfer(setting: str, tr_df: pd.DataFrame, te_df: pd.DataFrame) -> None:
        pipe = Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
                ("clf", LogisticRegression(C=2.0, max_iter=1000, random_state=seed)),
            ]
        )
        t0 = time.perf_counter()
        pipe.fit(tr_df["text"], tr_df["label"])
        t_sec = time.perf_counter() - t0
        probs = pipe.predict_proba(te_df["text"])
        preds = np.argmax(probs, axis=1)
        m = compute_metrics(te_df["label"], preds, probs)
        print(f"  [LogReg | {setting:34s}] n_tr={len(tr_df):4d} -> Test Acc={m['accuracy']:.4f}, F1={m['macro_f1']:.4f}")
        transfer_rows.append(
            {
                "model": "TF-IDF + LogReg",
                "setting": setting,
                "n_train": len(tr_df),
                "n_test": len(te_df),
                "test_acc": m["accuracy"],
                "test_f1": m["macro_f1"],
                "test_auc": m["roc_auc"],
                "train_time_sec": round(t_sec, 4),
            }
        )

    # Target = Long reviews
    _eval_lr_transfer("Zero-shot (Short -> Long)", short_train, long_test)
    _eval_lr_transfer("Few-shot (Short + 10% Long -> Long)", pd.concat([short_train, long_fewshot]), long_test)
    _eval_lr_transfer("In-domain (Long -> Long)", long_train, long_test)

    # Target = Short reviews
    _eval_lr_transfer("Zero-shot (Long -> Short)", long_train, short_test)
    _eval_lr_transfer("Few-shot (Long + 10% Short -> Short)", pd.concat([long_train, short_fewshot]), short_test)
    _eval_lr_transfer("In-domain (Short -> Short)", short_train, short_test)

    # Transformer Cross-Length Transfer (DistilBERT): Zero-shot Short->Long vs Few-shot Short+10%Long->Long
    dl_model = cfg["data_size_experiment"]["dl_model_for_curve"]
    for setting, tr_df, va_df, te_df in [
        ("Zero-shot (Short -> Long)", short_train, short_val, long_test),
        (
            "Few-shot (Short + 10% Long -> Long)",
            pd.concat([short_train, long_fewshot], ignore_index=True),
            long_val,
            long_test,
        ),
    ]:
        row_dl, _, _ = finetune_transformer(
            model_name=dl_model,
            train_texts=tr_df["text"].tolist(),
            train_labels=tr_df["label"].tolist(),
            val_texts=va_df["text"].tolist(),
            val_labels=va_df["label"].tolist(),
            test_texts=te_df["text"].tolist(),
            test_labels=te_df["label"].tolist(),
            cfg=cfg,
            device=device,
            epochs_override=3,
        )
        transfer_rows.append(
            {
                "model": dl_model,
                "setting": setting,
                "n_train": len(tr_df),
                "n_test": len(te_df),
                "test_acc": row_dl["test_acc"],
                "test_f1": row_dl["test_f1"],
                "test_auc": row_dl["test_auc"],
                "train_time_sec": row_dl["train_time_sec"],
            }
        )
        summary_rows.append(
            {
                "phase": "Phase5_Bonus",
                "model_name": f"Transfer ({dl_model}): {setting}",
                "category": "Bonus_Transfer",
                "cv_acc_mean": np.nan,
                "cv_acc_std": np.nan,
                "cv_f1_mean": np.nan,
                "cv_f1_std": np.nan,
                "val_acc": row_dl["val_acc"],
                "val_f1": row_dl["val_f1"],
                "val_auc": row_dl["val_auc"],
                "val_logloss": row_dl["val_logloss"],
                "test_acc": row_dl["test_acc"],
                "test_f1": row_dl["test_f1"],
                "test_auc": row_dl["test_auc"],
                "test_logloss": row_dl["test_logloss"],
                "n_params_or_features": row_dl["n_params_or_features"],
                "train_time_sec": row_dl["train_time_sec"],
                "infer_ms_per_sample": row_dl["infer_ms_per_sample"],
                "notes": f"Bonus K cross-length transfer (threshold={median_len} words; n_test={len(te_df)})",
            }
        )

    # Optional Plan B: IMDB external transfer if enabled in config.yaml
    if cfg["bonus"].get("use_imdb_transfer", False):
        print("  [Bonus K - Plan B] Loading 5,000-sample IMDB subset for cross-dataset transfer...")
        from datasets import load_dataset

        imdb = load_dataset("imdb", split="train").shuffle(seed=seed).select(range(5000)).to_pandas()
        pipe_imdb = Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
                ("clf", LogisticRegression(C=2.0, max_iter=1000, random_state=seed)),
            ]
        )
        pipe_imdb.fit(imdb["text"], imdb["label"])
        probs = pipe_imdb.predict_proba(test_df["text"])
        m = compute_metrics(test_df["label"], np.argmax(probs, axis=1), probs)
        transfer_rows.append(
            {
                "model": "TF-IDF + LogReg",
                "setting": "Zero-shot (IMDB-5k -> RT Test)",
                "n_train": 5000,
                "n_test": len(test_df),
                "test_acc": m["accuracy"],
                "test_f1": m["macro_f1"],
                "test_auc": m["roc_auc"],
                "train_time_sec": 0.0,
            }
        )

    out_csv = dirs["results"] / "bonus_transfer_learning.csv"
    pd.DataFrame(transfer_rows).to_csv(out_csv, index=False)
    print(f"[Phase 5 - Bonus K] Saved transfer learning results to {out_csv}")
    return summary_rows


def run_bonus_llm_interface(cfg: Dict[str, Any]) -> None:
    """Bonus I/J: Modular interface for LLM-assisted rationale generation on 50 hard examples."""
    print("\n[Phase 5 - Bonus I/J] Checking LLM-Assisted Hard Example Module...")
    dirs = ensure_dirs(cfg)

    # Export top-50 hardest misclassified test samples from best available predictions
    candidate_slugs = [
        "microsoft_deberta_v3_base",
        "roberta_base",
        "distilbert_base_uncased",
        "best_traditional",
    ]
    pred_df = None
    source_slug = None
    for slug in candidate_slugs:
        df = load_predictions(slug, "test", cfg)
        if df is not None:
            pred_df = df
            source_slug = slug
            break

    if pred_df is not None:
        errors = pred_df[pred_df["y_true"] != pred_df["y_pred"]].copy()
        errors["confidence"] = np.where(errors["y_pred"] == 1, errors["prob_pos"], 1.0 - errors["prob_pos"])
        hard50 = errors.sort_values("confidence", ascending=False).head(50)
        out_path = dirs["results"] / "llm_hard_examples_candidates.csv"
        hard50.to_csv(out_path, index=False)
        print(f"  Exported top {len(hard50)} hard misclassified examples (from {source_slug}) to {out_path}")

    enable_llm = bool(cfg["bonus"].get("enable_llm_bonus", False))
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not enable_llm or not api_key:
        print(
            "  [Skipped LLM API Call] enable_llm_bonus is False or no GEMINI_API_KEY / OPENAI_API_KEY "
            "detected in environment. Interface & 50 hard-example candidates are ready without interrupting pipeline."
        )
        return

    print("  [LLM Bonus] API key detected and enabled. Ready to run rationale/augmentation calls.")


def run_bonus_experiments() -> None:
    cfg = load_config()
    set_seed(int(cfg["project"]["seed"]))
    device = get_device()
    train_df, val_df, test_df = load_rotten_tomatoes_data(cfg)

    summary_rows: List[Dict[str, Any]] = []
    if cfg["bonus"].get("enable_domain_knowledge", True):
        summary_rows.extend(run_bonus_domain_knowledge(train_df, val_df, test_df, cfg))

    if cfg["bonus"].get("enable_transfer_learning", True):
        summary_rows.extend(run_bonus_transfer_learning(train_df, val_df, test_df, cfg, device))

    run_bonus_llm_interface(cfg)

    if summary_rows:
        upsert_metrics_rows(summary_rows, cfg)


if __name__ == "__main__":
    run_bonus_experiments()
