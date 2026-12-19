# NTUST CSIE Machine Learning (CS5087701) Final Project — Rotten Tomatoes Sentiment Analysis

Systematic benchmarking of custom from-scratch models, traditional baselines, feature engineering, shallow MLP nonlinearity ablation, pure pretrained Transformers, and hybrid soft-voting ensembles on `cornell-movie-review-data/rotten_tomatoes` (Train: 8,530 | Validation: 1,066 | Test: 1,066) under strict anti-leakage / anti-SST-2-contamination guardrails.

## Key Results (Official Test Set, n = 1,066)

| Category | Model | Test Accuracy | Test Macro-F1 | ROC-AUC | Log-Loss |
|---|---|---:|---:|---:|---:|
| Custom (From-Scratch) | `ScratchTfidfVectorizer + ScratchMultinomialNB` | **79.74%** | 79.73% | 0.8824 | 0.5098 |
| Feature Engineering | `Negation Word(1,2) + Char(3,5) + LinearSVC` | **80.39%** | 80.39% | 0.8923 | 0.4193 |
| Neural MLP (Bonus H) | `TextMLP (GELU, 3-seed avg)` | **78.21%** | 78.20% | 0.8635 | 0.4580 |
| Foundation Model | `distilbert-base-uncased` (pure pretrained) | **83.30%** | 83.30% | 0.9165 | 0.4505 |
| Foundation Model | `roberta-base` (pure pretrained) | **88.46%** | 88.46% | 0.9347 | 0.3252 |
| Foundation Model | `microsoft/deberta-v3-base` (pure pretrained) | **90.81%** | 90.81% | **0.9683** | 0.3061 |
| **Hybrid Ensemble** | **`DeBERTa-v3 + Best TF-IDF` (w = 0.72, val-tuned)** | **91.09%** | **91.09%** | 0.9601 | **0.2513** |

## Project Structure

```text
rotten_tomatoes_ml_project/
├── config.yaml                  # Centralized hyperparameters & experiment flags
├── requirements.txt             # Python dependencies
├── EXECUTION_PLAN.md            # Step-by-step execution specification
├── REPORT_OUTLINE.md            # Concise English report outline (< 6 pages)
├── FINAL_REPORT_ZH.md           # Complete Traditional Chinese final report
├── src/
│   ├── utils.py                 # Seed, metrics, latency timer, data loader
│   ├── eda.py                   # Phase 1: EDA & data quality inspection
│   ├── custom_models.py         # Phase 2: From-scratch TF-IDF & Multinomial NB
│   ├── baselines_fe.py          # Phase 2: Baselines, FE expansion & Chi2/SVD selection
│   ├── deep_models.py           # Phase 3: TextMLP ablation, Transformers & Hybrid Ensemble
│   ├── data_size_exp.py         # Phase 4: Stratified learning curve (1%–100%)
│   ├── bonus_experiments.py     # Phase 5: Domain knowledge, cross-length transfer & LLM interface
│   └── evaluate_and_plot.py     # Phase 6: Pareto plots, confusion matrix, error analysis
├── results/                     # CSV/JSON experimental logs & error analysis
└── figures/                     # 300 dpi publication-ready figures
```

## Quick Reproduction

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python src/eda.py
python src/baselines_fe.py
python src/deep_models.py
python src/data_size_exp.py
python src/bonus_experiments.py
python src/evaluate_and_plot.py
```

See [FINAL_REPORT_ZH.md](FINAL_REPORT_ZH.md) for the complete Chinese report and [REPORT_OUTLINE.md](REPORT_OUTLINE.md) for the English summary outline.
