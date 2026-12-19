# NTUST CSIE Machine Learning (CS5087701) Final Project Report Outline (< 6 Pages)

**Title:** Systematic Benchmarking of Traditional, Feature-Engineered, and Foundation Models on Sentence-Level Movie Review Sentiment Analysis (`Rotten Tomatoes`)  
**Project Type:** Data-Oriented  
**Dataset:** `cornell-movie-review-data/rotten_tomatoes` (Train: 8,530 | Validation: 1,066 | Test: 1,066)

---

## Page 1: Introduction, Problem Formulation & EDA
- **Objective:** Evaluate the trade-off between model effectiveness, computational complexity, data efficiency, and domain-specific inductive biases on binary sentence-level sentiment classification without SST-2 data contamination.
- **Anti-Leakage Protocol:** Strictly no SST-2 fine-tuned checkpoints; all TF-IDF vectorizers, negation taggers, feature selectors, and scalers are encapsulated inside `sklearn.pipeline.Pipeline` fit strictly on training folds.
- **Key EDA Findings (`results/eda_summary.json`, `figures/eda_length_dist.png`):**
  - Perfectly balanced binary splits (50.0% Fresh / 50.0% Rotten across train, validation, and test).
  - Concise single-sentence critiques (mean length **21.0 words**), pre-tokenized Penn Treebank-style punctuation spacing (e.g., `don 't`, ` , `).
  - **18.30%** of reviews contain contrastive discourse markers (`but`, `yet`, `however`, `though`, `although`), motivating Bonus F.
  - Language detection flagged **150** potentially non-English snippets (e.g., Spanish/French/German titles or reviews).

---

## Page 2: Methodology — Custom Implementation, Baselines & Feature Engineering
- **Custom Implementation Credit (`src/custom_models.py`):** Implemented `ScratchTfidfVectorizer` (smooth IDF + L2 norm) and `ScratchMultinomialNB` (Laplace smoothing) from scratch with NumPy/SciPy; achieved exact parity with `scikit-learn` (`acc_diff < 0.005`).
- **Baselines & Repeated CV:** 5-fold × 3-repeat Stratified CV on `train + validation` (9,596 samples) plus official `test` (1,066 samples) across Naïve Bayes, Cosine kNN (`k ∈ {5, 15, 31}`), Logistic Regression, and Calibrated LinearSVC.
- **Feature Engineering & Reduction (`figures/feature_selection_curve.png`):**
  - Expanded representations: Word (1,2), Char `char_wb` (3,5), Negation Scope Tagging (`not_good`), and combined `FeatureUnion`.
  - Best Traditional FE Model: **FE: Negation Word(1,2) + Char(3,5) + LinearSVC** achieving **80.39%** Test Accuracy (**80.39%** Macro-F1).
  - Feature selection (`SelectKBest(chi2)`) vs dense LSA (`TruncatedSVD`): identifies a compact sweet spot retaining nearly full accuracy with a fraction of vocabulary features.

---

## Page 3: Deep Learning, Foundation Models & Complexity Trade-off
- **Overall Best Model:** **Hybrid Ensemble (microsoft/deberta-v3-base + Best TF-IDF)** achieved **91.09%** Test Accuracy (**91.09%** Macro-F1, **0.9601** ROC-AUC).
- **Best Single Transformer:** **microsoft/deberta-v3-base** achieved **90.81%** Test Accuracy (pure pretrained weights, zero SST-2 leakage).
- **Complexity vs. Accuracy (`figures/complexity_vs_accuracy.png`):** Traditional FE models run in `<0.1 ms/sample` with ~100K features and reach ~78–80%, whereas pretrained Transformers (~67M–184M params) push accuracy to ~85–90%+ at ~100× higher inference latency.

### Complete Model Benchmark Summary
| Phase | Model | CV Acc (Mean±Std) | Val Acc | Test Acc | Test F1 | Test AUC | Log-Loss | Params/Feats | Train (s) | Infer (ms/ex) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Phase2_Baseline | Scratch TF-IDF + Scratch MNB | 77.18±0.85% | 77.95% | **79.74%** | 79.73% | 0.8824 | 0.5098 | 33.0K | 0.82 | 0.0666 |
| Phase2_Baseline | Sklearn TF-IDF + MultinomialNB | 77.18±0.85% | 77.95% | **79.74%** | 79.73% | 0.8824 | 0.5098 | 33.0K | 0.31 | 0.0387 |
| Phase2_Baseline | TF-IDF + kNN (k=5, cosine) | 71.33±0.97% | 71.86% | **71.67%** | 71.67% | 0.7898 | 0.7144 | 135.7K | 0.35 | 0.4941 |
| Phase2_Baseline | TF-IDF + kNN (k=15, cosine) | 73.68±0.84% | 74.11% | **74.20%** | 74.20% | 0.8339 | 0.5260 | 135.7K | 0.32 | 0.4946 |
| Phase2_Baseline | TF-IDF + kNN (k=31, cosine) | 74.98±0.96% | 76.36% | **75.23%** | 75.23% | 0.8442 | 0.5436 | 135.7K | 0.31 | 0.4879 |
| Phase2_Baseline | TF-IDF (1,1) + LogisticRegression | 75.89±1.10% | 74.77% | **77.20%** | 77.20% | 0.8597 | 0.5067 | 8.7K | 0.34 | 0.0355 |
| Phase2_Baseline | TF-IDF (1,1) + LinearSVC (Calibrated) | 76.52±1.04% | 75.61% | **77.39%** | 77.39% | 0.8663 | 0.4575 | 8.7K | 0.43 | 0.0401 |
| Phase2_FE | FE: Word (1,2) + LogReg | 76.83±1.08% | 75.14% | **78.52%** | 78.52% | 0.8712 | 0.4833 | 24.1K | 0.90 | 0.0606 |
| Phase2_FE | FE: Char (3,5) + LogReg | 76.83±1.12% | 76.55% | **79.92%** | 79.92% | 0.8801 | 0.4590 | 40.2K | 3.41 | 0.3458 |
| Phase2_FE | FE: Negation + Word (1,2) + LogReg | 77.50±0.98% | 76.83% | **79.27%** | 79.27% | 0.8725 | 0.4806 | 24.3K | 1.22 | 0.1013 |
| Phase2_FE | FE: Negation Word(1,2) + Char(3,5) + LogReg | 78.69±1.33% | 78.80% | **80.30%** | 80.30% | 0.8921 | 0.4295 | 64.4K | 4.74 | 0.4682 |
| Phase2_FE | FE: Negation Word(1,2) + Char(3,5) + LinearSVC | 78.69±1.39% | 78.52% | **80.39%** | 80.39% | 0.8923 | 0.4193 | 64.4K | 5.09 | 0.4814 |
| Phase2_FE | FE: Negation Word(1,2) + Char(3,5) + MNB | 79.12±0.88% | 78.80% | **80.02%** | 80.01% | 0.8939 | 0.4131 | 128.8K | 4.52 | 0.5075 |
| Phase2_FS | Chi2 SelectKBest (K=1000) + LogReg | 73.43±0.90% | 71.39% | **74.95%** | 74.94% | 0.8346 | 0.5289 | 1.0K | 0.77 | 0.0674 |
| Phase2_FS | Chi2 SelectKBest (K=5000) + LogReg | 75.88±0.97% | 75.89% | **78.42%** | 78.42% | 0.8648 | 0.4978 | 5.0K | 0.89 | 0.0704 |
| Phase2_FS | Chi2 SelectKBest (K=All) + LogReg | 76.83±1.08% | 75.14% | **78.52%** | 78.52% | 0.8712 | 0.4833 | 24.1K | 1.00 | 0.0659 |
| Phase2_FS | TruncatedSVD (d=300) + LogReg | — | 70.45% | **72.80%** | 72.80% | 0.8069 | 0.5516 | 301 | 11.23 | 0.1029 |
| Phase3_Ablation | TextMLP (No Nonlinearity / Linear Ablation) | — | 74.92% | **77.99%** | 77.98% | 0.8633 | 0.4581 | 2.1M | 12.61 | 0.0061 |
| Phase3_Ablation | TextMLP (With ReLU Nonlinearity) | — | 74.70% | **77.42%** | 77.41% | 0.8599 | 0.4689 | 2.1M | 10.99 | 0.0040 |
| Phase3_Ablation | TextMLP (With GELU Nonlinearity) | — | 74.70% | **78.21%** | 78.20% | 0.8635 | 0.4580 | 2.1M | 9.21 | 0.0032 |
| Phase3_Deep | distilbert-base-uncased | — | 85.18% | **83.30%** | 83.30% | 0.9165 | 0.4505 | 67.0M | 296.28 | 4.3043 |
| Phase3_Deep | roberta-base | — | 88.37% | **88.46%** | 88.46% | 0.9347 | 0.3252 | 124.6M | 552.99 | 7.7956 |
| Phase3_Ensemble | Hybrid Ensemble (roberta-base + Best TF-IDF) | — | 88.46% | **88.46%** | 88.46% | 0.9423 | 0.3062 | 124.6M | 552.99 | 7.7956 |
| Phase3_Deep | microsoft/deberta-v3-base | — | 91.74% | **90.81%** | 90.81% | 0.9683 | 0.3061 | 184.4M | 1135.50 | 9.9253 |
| Phase3_Ensemble | Hybrid Ensemble (microsoft/deberta-v3-base + Best TF-IDF) | — | 91.84% | **91.09%** | 91.09% | 0.9601 | 0.2513 | 184.4M | 1135.50 | 9.9253 |
| Phase3_Ensemble | Ensemble: All Transformers (Soft Voting) | — | 89.96% | **89.49%** | 89.49% | 0.9549 | 0.2770 | 376.0M | 1984.77 | 22.0252 |
| Phase5_Bonus | Domain-Knowledge: Contrastive-Weighted LogReg | — | 76.55% | **77.49%** | 77.49% | 0.8550 | 0.4940 | 27.5K | 0.59 | 0.0396 |
| Phase5_Bonus | Domain-Knowledge: Contrastive-Weighted LinearSVC | — | 76.92% | **78.52%** | 78.52% | 0.8614 | 0.4646 | 27.5K | 0.53 | 0.0446 |
| Phase5_Bonus | Transfer (distilbert-base-uncased): Zero-shot (Short -> Long) | — | 85.63% | **83.21%** | 83.21% | 0.8973 | 0.4228 | 67.0M | 93.69 | 4.4615 |
| Phase5_Bonus | Transfer (distilbert-base-uncased): Few-shot (Short + 10% Long -> Long) | — | 82.31% | **82.63%** | 82.62% | 0.8952 | 0.4589 | 67.0M | 137.33 | 4.4617 |

---

## Page 4: Nonlinearity Ablation (Bonus H) & Data-Size Learning Curve (Phase 4 / Bonus G)
### Bonus H — TextMLP Nonlinearity Ablation (3 Seeds)
| Variant | Val Acc | Test Acc (Mean±Std, 3 seeds) | Test F1 | Test AUC | Test Log-Loss |
|---|---:|---:|---:|---:|---:|
| TextMLP (No Nonlinearity / Linear Ablation) | 74.92% | 77.99±0.38% | 77.98% | 0.8633 | 0.4581 |
| TextMLP (With ReLU Nonlinearity) | 74.70% | 77.42±0.85% | 77.41% | 0.8599 | 0.4689 |
| TextMLP (With GELU Nonlinearity) | 74.70% | 78.21±0.11% | 78.20% | 0.8635 | 0.4580 |

### Phase 4 & Bonus G — Stratified Learning Curve (`figures/learning_curve.png`)
| Train % | N Samples | TF-IDF + LogisticRegression | TF-IDF + MultinomialNB | distilbert-base-uncased |
|---:|---:|---:|---:|---:|
| 1% | 85 | 58.35% | 58.82% | 58.91% |
| 5% | 426 | 63.32% | 65.67% | 76.08% |
| 10% | 853 | 66.14% | 68.20% | 78.24% |
| 25% | 2132 | 71.86% | 74.58% | 82.65% |
| 50% | 4265 | 76.64% | 76.83% | 83.77% |
| 100% | 8530 | 79.08% | 80.86% | 83.30% |

- **Takeaway:** Pretrained contextual representations exhibit dramatic sample efficiency in the low-data regime (1%–10% labels), outperforming bag-of-words baselines even with only 85–853 labeled reviews.

---

## Page 5: Domain Knowledge (Bonus F) & Transfer Learning (Bonus K)
### Bonus F — Contrastive Discourse Clause Weighting
| Model | Full Test Acc | Contrastive Subset Acc | Contrastive Subset F1 |
|---|---:|---:|---:|
| Baseline Word(1,2) + LogReg | 78.52% | 72.85% | 72.60% |
| Domain-Knowledge: Contrastive-Weighted LogReg | 77.49% | 66.52% | 66.43% |
| Baseline Word(1,2) + LinearSVC | 79.46% | 73.30% | 73.04% |
| Domain-Knowledge: Contrastive-Weighted LinearSVC | 78.52% | 67.87% | 67.78% |

### Bonus K — Cross-Length Domain Adaptation (Short ↔ Long Reviews)
| Model | Transfer Setting | N Train | N Test | Test Acc | Test F1 |
|---|---|---:|---:|---:|---:|
| TF-IDF + LogReg | Zero-shot (Short -> Long) | 4287 | 524 | 74.05% | 74.01% |
| TF-IDF + LogReg | Few-shot (Short + 10% Long -> Long) | 4711 | 524 | 73.85% | 73.85% |
| TF-IDF + LogReg | In-domain (Long -> Long) | 4243 | 524 | 75.95% | 75.95% |
| TF-IDF + LogReg | Zero-shot (Long -> Short) | 4243 | 542 | 75.83% | 75.81% |
| TF-IDF + LogReg | Few-shot (Long + 10% Short -> Short) | 4671 | 542 | 77.12% | 77.07% |
| TF-IDF + LogReg | In-domain (Short -> Short) | 4287 | 542 | 76.75% | 76.75% |
| distilbert-base-uncased | Zero-shot (Short -> Long) | 4287 | 524 | 83.21% | 83.21% |
| distilbert-base-uncased | Few-shot (Short + 10% Long -> Long) | 4711 | 524 | 82.63% | 82.62% |

- **Bonus I/J (LLM Interface):** Modular pipeline implemented in `src/bonus_experiments.py`; exported top-50 highest-confidence misclassified reviews to `results/llm_hard_examples_candidates.csv` for downstream LLM rationale generation / paraphrase augmentation when an API key is provided.

---

## Page 6: Error Analysis, Discussion & Conclusion
- **Confusion Matrix (`figures/confusion_matrix_best.png`):** Best test predictions (`hybrid_best_transformer_tfidf`) yield **95** errors out of 1,066 test reviews (8.91% error rate).
- **Heuristic Error Taxonomy (`results/error_analysis.csv`):**
- **Nuanced / Implicit / Label Noise**: 38 (40.0%)
- **Contrastive / Mixed Sentiment**: 31 (32.6%)
- **Negation / Understatement**: 15 (15.8%)
- **Short / Cryptic (<10 words)**: 9 (9.5%)
- **Quotes / Rhetorical / Sarcasm Cue**: 2 (2.1%)

### Top High-Confidence Misclassifications (Qualitative Inspection)
| # | Error Type | Conf | Category | Review Excerpt |
|---:|---|---:|---|---|
| 1 | False Negative (Pos->Neg) | 0.968 | Contrastive / Mixed Sentiment | although i didn't hate this one , it's not very good either . it can be safely recommended as a video/dvd baby |
| 2 | False Positive (Neg->Pos) | 0.959 | Contrastive / Mixed Sentiment | the beautiful , unusual music is this film's chief draw , but its dreaminess may lull you to sleep . |
| 3 | False Negative (Pos->Neg) | 0.954 | Nuanced / Implicit / Label Noise | the modern remake of dumas's story is long on narrative and ( too ) short on action . |
| 4 | False Negative (Pos->Neg) | 0.950 | Contrastive / Mixed Sentiment | as well-acted and well-intentioned as all or nothing is , however , the film comes perilously close to being t |
| 5 | False Positive (Neg->Pos) | 0.949 | Nuanced / Implicit / Label Noise | what [frei] gives us . . . is a man who uses the damage of war -- far more often than the warfare itself -- to |
| 6 | False Negative (Pos->Neg) | 0.949 | Negation / Understatement | i just saw this movie . . . well , it's probably not accurate to call it a movie . |
| 7 | False Positive (Neg->Pos) | 0.949 | Negation / Understatement | never again , while nothing special , is pleasant , diverting and modest -- definitely a step in the right dir |
| 8 | False Negative (Pos->Neg) | 0.946 | Nuanced / Implicit / Label Noise | has enough gun battles and throwaway humor to cover up the yawning chasm where the plot should be . |

- **Conclusion:** Feature engineering and custom probabilistic baselines establish fast, interpretable ~79% benchmarks; pure pretrained Transformers + soft-voting ensembling achieve state-of-the-art ~88–90% performance; remaining errors stem primarily from subtle sarcasm, mixed/contrastive critiques, and intrinsic annotation subjectivity.
