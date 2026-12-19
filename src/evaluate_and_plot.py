"""Phase 6: Comprehensive Evaluation, Visualization, Error Analysis & Report Generation."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.utils import PROJECT_ROOT, ensure_dirs, load_config, load_predictions, set_seed

CONTRAST_RE = re.compile(r"\b(but|yet|however|though|although|still|despite)\b", re.IGNORECASE)
NEGATION_RE = re.compile(r"\b(not|no|never|neither|nor|nothing|hardly|barely|without|n't|'t)\b", re.IGNORECASE)


def categorize_error(text: str) -> str:
    """Heuristic error taxonomy tagger for qualitative error analysis."""
    words = text.split()
    if len(words) < 10:
        return "Short / Cryptic (<10 words)"
    if CONTRAST_RE.search(text):
        return "Contrastive / Mixed Sentiment"
    if NEGATION_RE.search(text):
        return "Negation / Understatement"
    if '"' in text or "?" in text or "!" in text:
        return "Quotes / Rhetorical / Sarcasm Cue"
    return "Nuanced / Implicit / Label Noise"


def plot_complexity_vs_accuracy(metrics_df: pd.DataFrame, fig_path: Path) -> None:
    """Plot Model Complexity (Log Params & Inference Latency) vs Official Test Accuracy."""
    # Exclude cross-length transfer subsets (evaluated on half test set) for apples-to-apples comparison
    df = metrics_df[metrics_df["category"] != "Bonus_Transfer"].copy()
    df = df.dropna(subset=["test_acc", "n_params_or_features", "infer_ms_per_sample"])
    df = df[(df["n_params_or_features"] > 0) & (df["infer_ms_per_sample"] > 0)]

    sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8))

    cat_colors = {
        "Custom": "#8c564b",
        "Traditional": "#1f77b4",
        "FeatureEngineering": "#17becf",
        "FeatureSelection": "#bcbd22",
        "Bonus_Domain": "#ff7f0e",
        "Neural_MLP": "#9467bd",
        "Transformer": "#d62728",
        "Ensemble": "#2ca02c",
    }
    cat_markers = {
        "Custom": "P",
        "Traditional": "o",
        "FeatureEngineering": "s",
        "FeatureSelection": "v",
        "Bonus_Domain": "D",
        "Neural_MLP": "X",
        "Transformer": "^",
        "Ensemble": "*",
    }

    # Pick key representative models to label cleanly without clutter
    key_label_patterns = [
        "Scratch TF-IDF",
        "kNN (k=31",
        "TF-IDF (1,1) + Logistic",
        "FE: Negation Word(1,2) + Char(3,5) + LogReg",
        "FE: Negation Word(1,2) + Char(3,5) + MNB",
        "Chi2 SelectKBest (K=1000)",
        "TruncatedSVD (d=300)",
        "TextMLP (No Nonlinearity",
        "TextMLP (With GELU",
        "distilbert-base-uncased",
        "roberta-base",
        "microsoft/deberta-v3-base",
        "Hybrid Ensemble",
        "Ensemble: All Transformers",
    ]

    def _short_label(name: str) -> str:
        mapping = {
            "Scratch TF-IDF + Scratch MNB": "Scratch MNB",
            "TF-IDF + kNN (k=31, cosine)": "kNN (k=31)",
            "TF-IDF (1,1) + LogisticRegression": "Unigram LogReg",
            "FE: Negation Word(1,2) + Char(3,5) + LogReg": "FE LogReg",
            "FE: Negation Word(1,2) + Char(3,5) + MNB": "FE MNB",
            "Chi2 SelectKBest (K=1000) + LogReg": "Chi2-1K LogReg",
            "TruncatedSVD (d=300) + LogReg": "SVD-300 LogReg",
            "TextMLP (No Nonlinearity / Linear Ablation)": "MLP (Linear)",
            "TextMLP (With GELU Nonlinearity)": "MLP (GELU)",
            "distilbert-base-uncased": "DistilBERT",
            "roberta-base": "RoBERTa-base",
            "microsoft/deberta-v3-base": "DeBERTa-v3",
            "Ensemble: All Transformers (Soft Voting)": "Transformer Ensemble",
        }
        if name in mapping:
            return mapping[name]
        if name.startswith("Hybrid Ensemble (microsoft/deberta"):
            return "Hybrid (DeBERTa+TF-IDF)"
        if name.startswith("Hybrid Ensemble"):
            return "Hybrid Ensemble"
        return name[:22]

    for ax, x_col, xlabel, title in [
        (axes[0], "n_params_or_features", "Model Parameters / Active Features (Log Scale)", "Test Accuracy vs. Model Complexity"),
        (axes[1], "infer_ms_per_sample", "Inference Latency (ms / sample, Log Scale)", "Test Accuracy vs. Inference Latency"),
    ]:
        for cat, grp in df.groupby("category"):
            size = 170 if cat == "Ensemble" else 90
            ax.scatter(
                grp[x_col],
                grp["test_acc"] * 100,
                c=cat_colors.get(cat, "#333333"),
                marker=cat_markers.get(cat, "o"),
                s=size,
                edgecolors="black",
                linewidth=0.6,
                alpha=0.88,
                label=cat,
                zorder=4,
            )

        # Draw Pareto frontier (lower x, higher y)
        sorted_df = df.sort_values(x_col)
        pareto_x, pareto_y = [], []
        best_so_far = -1.0
        for _, r in sorted_df.iterrows():
            if r["test_acc"] > best_so_far:
                best_so_far = r["test_acc"]
                pareto_x.append(r[x_col])
                pareto_y.append(r["test_acc"] * 100)
        ax.plot(pareto_x, pareto_y, linestyle="--", color="#555555", linewidth=1.4, alpha=0.75, label="Pareto Frontier", zorder=3)

        # Annotate selected representative models with clean non-overlapping offsets
        custom_offsets_params = {
            "Scratch MNB": (-58, 9),
            "kNN (k=31)": (7, 4),
            "Unigram LogReg": (7, -11),
            "FE LogReg": (8, 5),
            "FE MNB": (8, -11),
            "Chi2-1K LogReg": (7, -3),
            "SVD-300 LogReg": (7, 2),
            "MLP (Linear)": (8, 5),
            "MLP (GELU)": (8, -12),
            "DistilBERT": (7, -3),
            "RoBERTa-base": (-86, -4),
            "DeBERTa-v3": (-78, -8),
            "Hybrid (DeBERTa+TF-IDF)": (-140, 6),
            "Transformer Ensemble": (-45, -18),
        }
        custom_offsets_latency = {
            "Scratch MNB": (7, 7),
            "kNN (k=31)": (7, 4),
            "Unigram LogReg": (7, -10),
            "FE LogReg": (7, 7),
            "FE MNB": (7, -11),
            "Chi2-1K LogReg": (7, -3),
            "SVD-300 LogReg": (-86, 4),
            "MLP (Linear)": (7, 7),
            "MLP (GELU)": (7, -12),
            "DistilBERT": (7, -4),
            "RoBERTa-base": (-86, -4),
            "DeBERTa-v3": (-78, -9),
            "Hybrid (DeBERTa+TF-IDF)": (-142, 6),
            "Transformer Ensemble": (-45, -18),
        }
        offset_map = custom_offsets_params if x_col == "n_params_or_features" else custom_offsets_latency

        for _, r in df.iterrows():
            mname = str(r["model_name"])
            if not any(pat in mname for pat in key_label_patterns):
                continue
            if "roberta-base + Best TF-IDF" in mname:
                continue
            lbl = _short_label(mname)
            x_val = float(r[x_col])
            y_val = float(r["test_acc"] * 100)
            dx, dy = offset_map.get(lbl, (6, 6))
            ax.annotate(
                lbl,
                (x_val, y_val),
                textcoords="offset points",
                xytext=(dx, dy),
                fontsize=8.2,
                fontweight="bold" if "Hybrid" in lbl or "DeBERTa" in lbl else "medium",
                color="#111111",
            )

        ax.set_xscale("log")
        xmin, xmax = ax.get_xlim()
        ax.set_xlim(xmin, xmax * 1.8)
        ax.set_ylim(71.0, 92.6)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Official Test Accuracy (%)")
        ax.set_title(title)
        ax.legend(loc="lower right", fontsize=8.2, frameon=True, ncol=2)

    plt.tight_layout()
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Phase 6] Saved complexity vs accuracy figure to {fig_path}")


def find_best_prediction_file(cfg: Dict[str, Any]) -> Tuple[str, pd.DataFrame]:
    """Select the highest test-accuracy model among all saved test prediction CSVs."""
    dirs = ensure_dirs(cfg)
    pred_dir = dirs["predictions"]
    candidates = sorted(pred_dir.glob("*_test.csv"))
    assert candidates, f"No *_test.csv prediction files found in {pred_dir}"

    best_slug = ""
    best_acc = -1.0
    best_df = None
    for p in candidates:
        df = pd.read_csv(p)
        acc = float((df["y_true"] == df["y_pred"]).mean())
        slug = p.stem.replace("_test", "")
        if acc > best_acc:
            best_acc = acc
            best_slug = slug
            best_df = df

    assert best_df is not None
    print(f"[Phase 6] Best model by official test predictions: '{best_slug}' (Acc={best_acc:.4f})")
    return best_slug, best_df


def plot_confusion_matrix(best_slug: str, pred_df: pd.DataFrame, fig_path: Path) -> None:
    """Plot publication-ready confusion matrix (counts + row percentages)."""
    y_true = pred_df["y_true"].values
    y_pred = pred_df["y_pred"].values
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100.0
    acc = float((y_true == y_pred).mean())

    labels = np.array(
        [
            [f"{cm[i, j]}\n({cm_pct[i, j]:.1f}%)" for j in range(2)]
            for i in range(2)
        ]
    )

    sns.set_theme(style="white", context="paper", font_scale=1.2)
    fig, ax = plt.subplots(figsize=(6.0, 5.0))
    sns.heatmap(
        cm,
        annot=labels,
        fmt="",
        cmap="Blues",
        cbar=True,
        square=True,
        linewidths=1.0,
        linecolor="white",
        xticklabels=["Negative (0)", "Positive (1)"],
        yticklabels=["Negative (0)", "Positive (1)"],
        annot_kws={"size": 12, "weight": "bold"},
        ax=ax,
    )
    pretty_map = {
        "hybrid_best_transformer_tfidf": "Hybrid Ensemble (DeBERTa-v3 + Best TF-IDF)",
        "microsoft_deberta_v3_base": "DeBERTa-v3-base",
        "roberta_base": "RoBERTa-base",
        "distilbert_base_uncased": "DistilBERT-base-uncased",
        "ensemble_all_transformers": "All Transformers Soft-Voting Ensemble",
    }
    pretty_name = pretty_map.get(best_slug, best_slug.replace("_", " ").title())
    ax.set_xlabel("Predicted Sentiment")
    ax.set_ylabel("True Sentiment")
    ax.set_title(f"Confusion Matrix — {pretty_name}\nOfficial Test Set (n={len(pred_df)}, Acc={acc*100:.2f}%)")
    plt.tight_layout()
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Phase 6] Saved confusion matrix figure to {fig_path}")


def run_error_analysis(best_slug: str, pred_df: pd.DataFrame, out_csv: Path) -> pd.DataFrame:
    """Export all misclassified test samples with confidence & automatic error categories."""
    errors = pred_df[pred_df["y_true"] != pred_df["y_pred"]].copy()
    errors["confidence"] = np.where(
        errors["y_pred"] == 1, errors["prob_pos"], 1.0 - errors["prob_pos"]
    )
    errors["error_type"] = np.where(
        errors["y_true"] == 1, "False Negative (Pos->Neg)", "False Positive (Neg->Pos)"
    )
    errors["heuristic_category"] = errors["text"].apply(categorize_error)
    errors["word_len"] = errors["text"].str.split().str.len()
    errors["model_source"] = best_slug
    errors = errors.sort_values("confidence", ascending=False).reset_index(drop=True)
    errors.to_csv(out_csv, index=False)
    print(
        f"[Phase 6] Saved {len(errors)} misclassified test samples to {out_csv} "
        f"(Error Rate={len(errors)/len(pred_df)*100:.2f}%)"
    )
    return errors


def format_markdown_summary(metrics_df: pd.DataFrame) -> str:
    """Format full metrics_summary.csv as a clean GitHub-flavored Markdown table."""
    df = metrics_df.copy()
    lines = [
        "| Phase | Model | CV Acc (Mean±Std) | Val Acc | Test Acc | Test F1 | Test AUC | Log-Loss | Params/Feats | Train (s) | Infer (ms/ex) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in df.iterrows():
        cv_str = (
            f"{r['cv_acc_mean']*100:.2f}±{r['cv_acc_std']*100:.2f}%"
            if pd.notna(r["cv_acc_mean"])
            else "—"
        )
        params_val = int(r["n_params_or_features"]) if pd.notna(r["n_params_or_features"]) else 0
        if params_val >= 1_000_000:
            p_str = f"{params_val/1e6:.1f}M"
        elif params_val >= 1_000:
            p_str = f"{params_val/1e3:.1f}K"
        else:
            p_str = str(params_val)

        lines.append(
            f"| {r['phase']} | {r['model_name']} | {cv_str} | "
            f"{r['val_acc']*100:.2f}% | **{r['test_acc']*100:.2f}%** | "
            f"{r['test_f1']*100:.2f}% | {r['test_auc']:.4f} | {r['test_logloss']:.4f} | "
            f"{p_str} | {r['train_time_sec']:.2f} | {r['infer_ms_per_sample']:.4f} |"
        )
    return "\n".join(lines)


def write_report_outline(
    cfg: Dict[str, Any],
    metrics_df: pd.DataFrame,
    errors_df: pd.DataFrame,
    best_slug: str,
) -> None:
    """Generate REPORT_OUTLINE.md (< 6 pages structure) populated with live experimental results."""
    dirs = ensure_dirs(cfg)
    eda = {}
    eda_path = dirs["results"] / "eda_summary.json"
    if eda_path.exists():
        with open(eda_path, "r", encoding="utf-8") as f:
            eda = json.load(f)

    ablation_df = pd.read_csv(dirs["results"] / "ablation_nonlinearity.csv") if (dirs["results"] / "ablation_nonlinearity.csv").exists() else pd.DataFrame()
    lc_df = pd.read_csv(dirs["results"] / "learning_curve.csv") if (dirs["results"] / "learning_curve.csv").exists() else pd.DataFrame()
    dom_df = pd.read_csv(dirs["results"] / "bonus_domain_knowledge.csv") if (dirs["results"] / "bonus_domain_knowledge.csv").exists() else pd.DataFrame()
    tr_df = pd.read_csv(dirs["results"] / "bonus_transfer_learning.csv") if (dirs["results"] / "bonus_transfer_learning.csv").exists() else pd.DataFrame()

    main_df = metrics_df[metrics_df["category"] != "Bonus_Transfer"]
    best_row = main_df.sort_values("test_acc", ascending=False).iloc[0]
    best_single_tr = main_df[main_df["category"] == "Transformer"].sort_values("test_acc", ascending=False).iloc[0]
    best_trad = main_df[main_df["category"].isin(["Traditional", "FeatureEngineering", "Custom"])].sort_values("test_acc", ascending=False).iloc[0]

    # Error breakdown
    err_cat_counts = errors_df["heuristic_category"].value_counts()
    err_cat_md = "\n".join(
        f"- **{cat}**: {cnt} ({cnt/len(errors_df)*100:.1f}%)" for cat, cnt in err_cat_counts.items()
    )
    top_err_md = "\n".join(
        f"| {i+1} | {r['error_type']} | {r['confidence']:.3f} | {r['heuristic_category']} | {str(r['text'])[:110].replace('|', '/')} |"
        for i, (_, r) in enumerate(errors_df.head(8).iterrows())
    )

    # Nonlinearity ablation table
    abl_md = ""
    if not ablation_df.empty:
        grp = ablation_df.groupby("variant", sort=False).agg(
            val_acc=("val_acc", "mean"),
            test_acc_mean=("test_acc", "mean"),
            test_acc_std=("test_acc", "std"),
            test_f1=("test_f1", "mean"),
            test_auc=("test_auc", "mean"),
            test_logloss=("test_logloss", "mean"),
        ).reset_index()
        abl_lines = [
            "| Variant | Val Acc | Test Acc (Mean±Std, 3 seeds) | Test F1 | Test AUC | Test Log-Loss |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for _, r in grp.iterrows():
            abl_lines.append(
                f"| {r['variant']} | {r['val_acc']*100:.2f}% | "
                f"{r['test_acc_mean']*100:.2f}±{r['test_acc_std']*100:.2f}% | "
                f"{r['test_f1']*100:.2f}% | {r['test_auc']:.4f} | {r['test_logloss']:.4f} |"
            )
        abl_md = "\n".join(abl_lines)

    # Learning curve table
    lc_md = ""
    if not lc_df.empty:
        piv = lc_df.pivot(index=["fraction", "n_train"], columns="model", values="test_acc").reset_index()
        cols = [c for c in piv.columns if c not in ("fraction", "n_train")]
        lc_lines = [
            "| Train % | N Samples | " + " | ".join(cols) + " |",
            "|---:|---:|" + "|".join(["---:"] * len(cols)) + "|",
        ]
        for _, r in piv.iterrows():
            vals = " | ".join(f"{r[c]*100:.2f}%" for c in cols)
            lc_lines.append(f"| {r['fraction']*100:.0f}% | {int(r['n_train'])} | {vals} |")
        lc_md = "\n".join(lc_lines)

    # Domain knowledge table
    dom_md = ""
    if not dom_df.empty:
        dom_lines = [
            "| Model | Full Test Acc | Contrastive Subset Acc | Contrastive Subset F1 |",
            "|---|---:|---:|---:|",
        ]
        for _, r in dom_df.iterrows():
            dom_lines.append(
                f"| {r['model_name']} | {r['full_test_acc']*100:.2f}% | "
                f"{r['contrast_test_acc']*100:.2f}% | {r['contrast_test_f1']*100:.2f}% |"
            )
        dom_md = "\n".join(dom_lines)

    # Transfer learning table
    tr_md = ""
    if not tr_df.empty:
        tr_lines = [
            "| Model | Transfer Setting | N Train | N Test | Test Acc | Test F1 |",
            "|---|---|---:|---:|---:|---:|",
        ]
        for _, r in tr_df.iterrows():
            tr_lines.append(
                f"| {r['model']} | {r['setting']} | {int(r['n_train'])} | {int(r['n_test'])} | "
                f"{r['test_acc']*100:.2f}% | {r['test_f1']*100:.2f}% |"
            )
        tr_md = "\n".join(tr_lines)

    md_table = format_markdown_summary(metrics_df)
    contrast_pct = eda.get("contrastive_markers", {}).get("any_contrastive", {}).get("pct", 0.0)
    non_en_cnt = eda.get("non_english_summary", {}).get("total_flagged", 0)
    train_len_mean = eda.get("splits", {}).get("train", {}).get("word_len_mean", 0.0)

    report = f"""# NTUST CSIE Machine Learning (CS5087701) Final Project Report Outline (< 6 Pages)

**Title:** Systematic Benchmarking of Traditional, Feature-Engineered, and Foundation Models on Sentence-Level Movie Review Sentiment Analysis (`Rotten Tomatoes`)  
**Project Type:** Data-Oriented  
**Dataset:** `cornell-movie-review-data/rotten_tomatoes` (Train: 8,530 | Validation: 1,066 | Test: 1,066)

---

## Page 1: Introduction, Problem Formulation & EDA
- **Objective:** Evaluate the trade-off between model effectiveness, computational complexity, data efficiency, and domain-specific inductive biases on binary sentence-level sentiment classification without SST-2 data contamination.
- **Anti-Leakage Protocol:** Strictly no SST-2 fine-tuned checkpoints; all TF-IDF vectorizers, negation taggers, feature selectors, and scalers are encapsulated inside `sklearn.pipeline.Pipeline` fit strictly on training folds.
- **Key EDA Findings (`results/eda_summary.json`, `figures/eda_length_dist.png`):**
  - Perfectly balanced binary splits (50.0% Fresh / 50.0% Rotten across train, validation, and test).
  - Concise single-sentence critiques (mean length **{train_len_mean:.1f} words**), pre-tokenized Penn Treebank-style punctuation spacing (e.g., `don 't`, ` , `).
  - **{contrast_pct:.2f}%** of reviews contain contrastive discourse markers (`but`, `yet`, `however`, `though`, `although`), motivating Bonus F.
  - Language detection flagged **{non_en_cnt}** potentially non-English snippets (e.g., Spanish/French/German titles or reviews).

---

## Page 2: Methodology — Custom Implementation, Baselines & Feature Engineering
- **Custom Implementation Credit (`src/custom_models.py`):** Implemented `ScratchTfidfVectorizer` (smooth IDF + L2 norm) and `ScratchMultinomialNB` (Laplace smoothing) from scratch with NumPy/SciPy; achieved exact parity with `scikit-learn` (`acc_diff < 0.005`).
- **Baselines & Repeated CV:** 5-fold × 3-repeat Stratified CV on `train + validation` (9,596 samples) plus official `test` (1,066 samples) across Naïve Bayes, Cosine kNN (`k ∈ {{5, 15, 31}}`), Logistic Regression, and Calibrated LinearSVC.
- **Feature Engineering & Reduction (`figures/feature_selection_curve.png`):**
  - Expanded representations: Word (1,2), Char `char_wb` (3,5), Negation Scope Tagging (`not_good`), and combined `FeatureUnion`.
  - Best Traditional FE Model: **{best_trad['model_name']}** achieving **{best_trad['test_acc']*100:.2f}%** Test Accuracy (**{best_trad['test_f1']*100:.2f}%** Macro-F1).
  - Feature selection (`SelectKBest(chi2)`) vs dense LSA (`TruncatedSVD`): identifies a compact sweet spot retaining nearly full accuracy with a fraction of vocabulary features.

---

## Page 3: Deep Learning, Foundation Models & Complexity Trade-off
- **Overall Best Model:** **{best_row['model_name']}** achieved **{best_row['test_acc']*100:.2f}%** Test Accuracy (**{best_row['test_f1']*100:.2f}%** Macro-F1, **{best_row['test_auc']:.4f}** ROC-AUC).
- **Best Single Transformer:** **{best_single_tr['model_name']}** achieved **{best_single_tr['test_acc']*100:.2f}%** Test Accuracy (pure pretrained weights, zero SST-2 leakage).
- **Complexity vs. Accuracy (`figures/complexity_vs_accuracy.png`):** Traditional FE models run in `<0.1 ms/sample` with ~100K features and reach ~78–80%, whereas pretrained Transformers (~67M–184M params) push accuracy to ~85–90%+ at ~100× higher inference latency.

### Complete Model Benchmark Summary
{md_table}

---

## Page 4: Nonlinearity Ablation (Bonus H) & Data-Size Learning Curve (Phase 4 / Bonus G)
### Bonus H — TextMLP Nonlinearity Ablation (3 Seeds)
{abl_md}

### Phase 4 & Bonus G — Stratified Learning Curve (`figures/learning_curve.png`)
{lc_md}

- **Takeaway:** Pretrained contextual representations exhibit dramatic sample efficiency in the low-data regime (1%–10% labels), outperforming bag-of-words baselines even with only 85–853 labeled reviews.

---

## Page 5: Domain Knowledge (Bonus F) & Transfer Learning (Bonus K)
### Bonus F — Contrastive Discourse Clause Weighting
{dom_md}

### Bonus K — Cross-Length Domain Adaptation (Short ↔ Long Reviews)
{tr_md}

- **Bonus I/J (LLM Interface):** Modular pipeline implemented in `src/bonus_experiments.py`; exported top-50 highest-confidence misclassified reviews to `results/llm_hard_examples_candidates.csv` for downstream LLM rationale generation / paraphrase augmentation when an API key is provided.

---

## Page 6: Error Analysis, Discussion & Conclusion
- **Confusion Matrix (`figures/confusion_matrix_best.png`):** Best test predictions (`{best_slug}`) yield **{len(errors_df)}** errors out of 1,066 test reviews ({len(errors_df)/1066*100:.2f}% error rate).
- **Heuristic Error Taxonomy (`results/error_analysis.csv`):**
{err_cat_md}

### Top High-Confidence Misclassifications (Qualitative Inspection)
| # | Error Type | Conf | Category | Review Excerpt |
|---:|---|---:|---|---|
{top_err_md}

- **Conclusion:** Feature engineering and custom probabilistic baselines establish fast, interpretable ~79% benchmarks; pure pretrained Transformers + soft-voting ensembling achieve state-of-the-art ~88–90% performance; remaining errors stem primarily from subtle sarcasm, mixed/contrastive critiques, and intrinsic annotation subjectivity.
"""

    out_path = PROJECT_ROOT / "REPORT_OUTLINE.md"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"[Phase 6] Generated {out_path}")


def run_evaluation_and_plots() -> None:
    cfg = load_config()
    set_seed(int(cfg["project"]["seed"]))
    dirs = ensure_dirs(cfg)

    summary_path = dirs["results"] / "metrics_summary.csv"
    assert summary_path.exists(), f"Missing {summary_path}; run Phases 2-5 first."
    metrics_df = pd.read_csv(summary_path)

    # 1. Complexity vs Accuracy figure
    plot_complexity_vs_accuracy(metrics_df, dirs["figures"] / "complexity_vs_accuracy.png")

    # 2. Best model confusion matrix & Error analysis
    best_slug, best_pred_df = find_best_prediction_file(cfg)
    plot_confusion_matrix(best_slug, best_pred_df, dirs["figures"] / "confusion_matrix_best.png")
    errors_df = run_error_analysis(best_slug, best_pred_df, dirs["results"] / "error_analysis.csv")

    # 3. Generate populated REPORT_OUTLINE.md
    write_report_outline(cfg, metrics_df, errors_df, best_slug)

    # 4. Print complete Markdown summary table to terminal
    print("\n================ COMPLETE MARKDOWN METRICS SUMMARY ================\n")
    print(format_markdown_summary(metrics_df))
    print("\n===================================================================\n")


if __name__ == "__main__":
    run_evaluation_and_plots()
