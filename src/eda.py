"""Phase 1: Exploratory Data Analysis & Data Quality Inspection (src/eda.py)."""

from __future__ import annotations

import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from langdetect import DetectorFactory, LangDetectException, detect

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.utils import ensure_dirs, load_config, load_rotten_tomatoes_data, save_json, set_seed

CONTRASTIVE_MARKERS = ["but", "yet", "however", "though", "although"]
STOPWORDS_BASIC = {
    "the", "a", "an", "and", "of", "to", "in", "is", "it", "that", "as",
    "with", "for", "its", "this", "on", "be", "are", "at", "by", "from",
    "has", "have", "was", "were", "or", "his", "her", "their", "you", "your",
    "we", "they", "he", "she", "i", "my", "me", "s", "t", "n",
}


def tokenize_words(text: str) -> List[str]:
    return re.findall(r"[a-zA-Z]+", text.lower())


def detect_non_english(df: pd.DataFrame, split_name: str, seed: int) -> List[Dict[str, Any]]:
    """Detect potentially non-English reviews using langdetect with deterministic seed."""
    DetectorFactory.seed = seed
    non_en = []
    for idx, row in df.iterrows():
        txt = row["text"].strip()
        # Require at least 4 alphabetic words to reduce short-snippet false positives
        words = tokenize_words(txt)
        if len(words) < 4:
            continue
        try:
            lang = detect(txt)
        except LangDetectException:
            continue
        if lang != "en":
            # Additional sanity check: skip if it contains very common English stopwords >= 3
            en_hits = sum(1 for w in words if w in {"the", "and", "of", "to", "is", "movie", "film", "with", "that", "this"})
            if en_hits < 3:
                non_en.append(
                    {
                        "split": split_name,
                        "index": int(idx),
                        "detected_lang": lang,
                        "label": int(row["label"]),
                        "text": txt,
                    }
                )
    return non_en


def run_eda() -> None:
    cfg = load_config()
    seed = int(cfg["project"]["seed"])
    set_seed(seed)
    dirs = ensure_dirs(cfg)

    train_df, val_df, test_df = load_rotten_tomatoes_data(cfg)
    splits = {"train": train_df, "validation": val_df, "test": test_df}
    all_df = pd.concat(
        [df.assign(split=name) for name, df in splits.items()], ignore_index=True
    )

    # 1. Class balance & length statistics
    split_stats: Dict[str, Any] = {}
    for name, df in splits.items():
        word_lens = df["text"].str.split().str.len()
        char_lens = df["text"].str.len()
        pos_count = int((df["label"] == 1).sum())
        neg_count = int((df["label"] == 0).sum())
        split_stats[name] = {
            "n_samples": int(len(df)),
            "pos_count": pos_count,
            "neg_count": neg_count,
            "pos_ratio": round(pos_count / len(df), 4),
            "word_len_mean": round(float(word_lens.mean()), 2),
            "word_len_std": round(float(word_lens.std()), 2),
            "word_len_median": float(word_lens.median()),
            "word_len_p95": float(np.percentile(word_lens, 95)),
            "word_len_max": int(word_lens.max()),
            "char_len_mean": round(float(char_lens.mean()), 2),
            "char_len_max": int(char_lens.max()),
        }

    # 2. Duplicates & cross-split overlap inspection
    within_dups = {
        name: int(df["text"].duplicated().sum()) for name, df in splits.items()
    }
    norm_sets = {
        name: set(df["text"].str.strip().str.lower()) for name, df in splits.items()
    }
    cross_overlap = {
        "train_val_overlap": len(norm_sets["train"] & norm_sets["validation"]),
        "train_test_overlap": len(norm_sets["train"] & norm_sets["test"]),
        "val_test_overlap": len(norm_sets["validation"] & norm_sets["test"]),
    }

    # 3. Punctuation & whitespace formatting characteristics
    all_texts = all_df["text"]
    fmt_stats = {
        "has_space_before_period_pct": round(
            float(all_texts.str.contains(r"\s\.", regex=True).mean() * 100), 2
        ),
        "has_space_before_comma_pct": round(
            float(all_texts.str.contains(r"\s,", regex=True).mean() * 100), 2
        ),
        "has_split_contraction_pct": round(
            float(all_texts.str.contains(r"\s'(?:s|t|re|ve|ll|d|m)\b", regex=True).mean() * 100), 2
        ),
        "has_uppercase_chars_pct": round(
            float(all_texts.str.contains(r"[A-Z]", regex=True).mean() * 100), 2
        ),
        "has_quotes_pct": round(
            float(all_texts.str.contains(r'"', regex=False).mean() * 100), 2
        ),
    }

    # 4. Language detection (non-English reviews)
    print("[EDA] Running language detection across all 10,662 reviews...")
    non_en_records: List[Dict[str, Any]] = []
    for name, df in splits.items():
        non_en_records.extend(detect_non_english(df, name, seed))
    lang_counts = Counter(r["detected_lang"] for r in non_en_records)

    # 5. Frequent content words & contrastive discourse markers
    pos_counter: Counter = Counter()
    neg_counter: Counter = Counter()
    for _, row in train_df.iterrows():
        tokens = [w for w in tokenize_words(row["text"]) if w not in STOPWORDS_BASIC and len(w) > 2]
        if row["label"] == 1:
            pos_counter.update(tokens)
        else:
            neg_counter.update(tokens)

    total_counter = pos_counter + neg_counter
    top_overall = total_counter.most_common(25)

    # Compute smoothed log-odds ratio to find most polar words
    vocab = [w for w, c in total_counter.items() if c >= 20]
    pos_total = sum(pos_counter.values()) + len(vocab)
    neg_total = sum(neg_counter.values()) + len(vocab)
    log_odds = []
    for w in vocab:
        p_pos = (pos_counter[w] + 1) / pos_total
        p_neg = (neg_counter[w] + 1) / neg_total
        log_odds.append((w, round(float(np.log(p_pos / p_neg)), 3), int(pos_counter[w]), int(neg_counter[w])))
    log_odds.sort(key=lambda x: x[1], reverse=True)
    top_pos_distinctive = log_odds[:15]
    top_neg_distinctive = log_odds[-15:][::-1]

    # Contrastive markers frequency across all splits
    pattern_any = re.compile(r"\b(" + "|".join(CONTRASTIVE_MARKERS) + r")\b", re.IGNORECASE)
    marker_stats: Dict[str, Any] = {}
    for m in CONTRASTIVE_MARKERS:
        pat = re.compile(rf"\b{m}\b", re.IGNORECASE)
        mask = all_texts.str.contains(pat)
        marker_stats[m] = {
            "count": int(mask.sum()),
            "pct": round(float(mask.mean() * 100), 2),
            "pos_rate": round(float(all_df.loc[mask, "label"].mean()), 4) if mask.any() else 0.0,
        }
    any_contrast_mask = all_texts.str.contains(pattern_any)
    marker_stats["any_contrastive"] = {
        "count": int(any_contrast_mask.sum()),
        "pct": round(float(any_contrast_mask.mean() * 100), 2),
        "pos_rate": round(float(all_df.loc[any_contrast_mask, "label"].mean()), 4),
    }

    summary = {
        "dataset": cfg["project"]["dataset_name"],
        "total_samples": int(len(all_df)),
        "splits": split_stats,
        "duplicates_within_split": within_dups,
        "cross_split_exact_overlap": cross_overlap,
        "formatting_characteristics": fmt_stats,
        "non_english_summary": {
            "total_flagged": len(non_en_records),
            "language_counts": dict(lang_counts.most_common()),
            "examples": non_en_records[:20],
        },
        "top_content_words": [{"word": w, "count": int(c)} for w, c in top_overall],
        "most_positive_log_odds_words": [
            {"word": w, "log_odds": lo, "pos": p, "neg": n} for w, lo, p, n in top_pos_distinctive
        ],
        "most_negative_log_odds_words": [
            {"word": w, "log_odds": lo, "pos": p, "neg": n} for w, lo, p, n in top_neg_distinctive
        ],
        "contrastive_markers": marker_stats,
    }

    out_json = dirs["results"] / "eda_summary.json"
    save_json(summary, out_json)
    print(f"[EDA] Saved summary to {out_json}")

    # 6. Plot figures/eda_length_dist.png (300 dpi)
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    all_df["word_len"] = all_df["text"].str.split().str.len()
    all_df["char_len"] = all_df["text"].str.len()
    all_df["Sentiment"] = all_df["label"].map({0: "Negative (Rotten)", 1: "Positive (Fresh)"})

    # Panel A: Word count distribution by sentiment
    sns.histplot(
        data=all_df,
        x="word_len",
        hue="Sentiment",
        bins=35,
        kde=True,
        stat="density",
        common_norm=False,
        palette={"Negative (Rotten)": "#d95f02", "Positive (Fresh)": "#1b9e77"},
        alpha=0.45,
        ax=axes[0],
    )
    axes[0].set_title("Word Count Distribution by Sentiment")
    axes[0].set_xlabel("Words per Review")
    axes[0].set_ylabel("Density")
    axes[0].axvline(all_df["word_len"].median(), color="black", linestyle="--", linewidth=1, label="Median")

    # Panel B: Character count distribution by split
    sns.boxplot(
        data=all_df,
        x="split",
        y="char_len",
        hue="Sentiment",
        palette={"Negative (Rotten)": "#d95f02", "Positive (Fresh)": "#1b9e77"},
        ax=axes[1],
    )
    axes[1].set_title("Character Length Across Splits")
    axes[1].set_xlabel("Dataset Split")
    axes[1].set_ylabel("Characters per Review")

    # Panel C: Contrastive Discourse Markers Frequency
    m_names = CONTRASTIVE_MARKERS + ["any_contrastive"]
    m_labels = ["but", "yet", "however", "though", "although", "Any Marker"]
    m_pcts = [marker_stats[m]["pct"] for m in m_names]
    colors = ["#4c72b0"] * len(CONTRASTIVE_MARKERS) + ["#c44e52"]
    bars = axes[2].bar(m_labels, m_pcts, color=colors, edgecolor="black", alpha=0.85)
    axes[2].set_title("Contrastive Discourse Markers Prevalence")
    axes[2].set_xlabel("Marker")
    axes[2].set_ylabel("Reviews Containing Marker (%)")
    axes[2].tick_params(axis="x", rotation=25)
    for bar, pct in zip(bars, m_pcts):
        axes[2].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.4,
            f"{pct:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

    plt.tight_layout()
    fig_path = dirs["figures"] / "eda_length_dist.png"
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[EDA] Saved figure to {fig_path}")

    # Console summary
    print("\n=== Phase 1 EDA Summary ===")
    for name, s in split_stats.items():
        print(
            f"  {name:10s}: n={s['n_samples']}, pos={s['pos_ratio']*100:.1f}%, "
            f"words={s['word_len_mean']:.1f}±{s['word_len_std']:.1f} (max={s['word_len_max']})"
        )
    print(f"  Within-split duplicates: {within_dups}")
    print(f"  Cross-split overlaps:    {cross_overlap}")
    print(f"  Non-English flagged:     {len(non_en_records)} ({dict(lang_counts.most_common(5))})")
    print(f"  Any contrastive marker:  {marker_stats['any_contrastive']['pct']:.2f}% of all reviews")


if __name__ == "__main__":
    run_eda()
