# NTUST CSIE Machine Learning (CS5087701) Final Project Execution Plan
**Project Type:** Data-Oriented  
**Dataset:** `cornell-movie-review-data/rotten_tomatoes` (Hugging Face)  
**Target Executor:** Antigravity (Autonomous Coding Agent)

---

## 0. 核心規範與防呆守則 (Strict Guardrails)

在執行任何程式碼撰寫與實驗前，請務必遵守以下規範：
1. **嚴禁資料洩漏 (No Data Leakage / SST-2 Contamination)**：
   - 絕對**不可**使用已在 `SST-2` 上微調過的預訓練模型（例如 `distilbert-base-uncased-finetuned-sst-2-english`）。
   - 所有 Transformer 微調必須從純預訓練權重（如 `bert-base-uncased`、`roberta-base`、`microsoft/deberta-v3-base`）開始。
   - 所有特徵縮放、TF-IDF Vectorizer、特徵選擇（Chi-square / SVD）必須嚴格包在 `sklearn.pipeline.Pipeline` 內，僅在訓練折（Train Fold）上 `fit`。
2. **可重現性 (Reproducibility)**：
   - 統一從 `config.yaml` 讀取 `seed`（預設 `42`），並固定 `random`、`numpy`、`torch` 的隨機種子。
3. **自行實作程式碼加分 (Custom Implementation Credit)**：
   - 課程指南指出「自行撰寫程式碼可獲額外加分」。必須在 `src/custom_models.py` 中手刻至少一個核心演算法（例如：從零實作 Multinomial Naïve Bayes 與 TF-IDF 計算），並與 `scikit-learn` 版本比對結果一致性。
4. **硬體與執行時間控管**：
   - 執行深度學習前先偵測 `torch.cuda.is_available()`（或 `mps`）。若無 GPU，自動於 `config.yaml` 啟用輕量模式（例如縮小 batch size 或優先跑 `distilbert-base-uncased`），並記錄每個模型的**訓練時間**與**推論延遲（ms/sample）**。

---

## 1. 專案目錄結構 (Directory Structure)

請建立以下目錄結構：
```text
rotten_tomatoes_ml_project/
├── config.yaml                 # 集中式參數設定檔
├── requirements.txt            # 套件相依清單
├── EXECUTION_PLAN.md           # 本執行計畫
├── REPORT_OUTLINE.md           # 期末報告大綱 (< 6 頁)
├── data/
│   ├── raw/                    # 原始資料快取
│   └── processed/              # 清洗後資料與增強資料
├── src/
│   ├── __init__.py
│   ├── utils.py                # 隨機種子、評估指標、計時器、參數計算
│   ├── eda.py                  # Phase 1: 探索性資料分析與資料品質檢測
│   ├── custom_models.py        # Phase 2: 手刻 TF-IDF / Naïve Bayes (加分項)
│   ├── baselines_fe.py         # Phase 2: 基準模型與特徵工程實驗
│   ├── deep_models.py          # Phase 3: TextCNN/MLP (含非線性消融) 與 Transformer 微調
│   ├── data_size_exp.py        # Phase 4: 資料量學習曲線與小資料微調
│   ├── bonus_experiments.py    # Phase 5: 領域知識、遷移學習、LLM 輔助實驗
│   └── evaluate_and_plot.py    # Phase 6: 彙整所有結果、錯誤分析與產出報告圖表
├── results/
│   ├── eda_summary.json
│   ├── metrics_summary.csv     # 所有模型統一評分總表
│   ├── learning_curve.csv      # 資料量實驗數據
│   ├── error_analysis.csv      # 錯誤案例抽樣與分類
│   └── ablation_nonlinearity.csv
└── figures/                    # 高解析度 (300 dpi) 報告用圖表
    ├── eda_length_dist.png
    ├── feature_selection_curve.png
    ├── complexity_vs_accuracy.png
    ├── learning_curve.png
    └── confusion_matrix_best.png
```

---

## 2. 分階段執行步驟 (Step-by-Step Execution)

### Phase 0: 環境建置與資料載入
1. 建立虛擬環境並安裝 `requirements.txt`。
2. 撰寫 `src/utils.py`：
   - 實作 `set_seed(seed)`。
   - 實作統一評估函式 `compute_metrics(y_true, y_pred, y_prob)`，回傳：`Accuracy`, `Macro-F1`, `ROC-AUC`, `Log-Loss`。
   - 實作推論時間量測與模型參數量/特徵數統計工具。
3. 撰寫資料載入函式，透過 Hugging Face `datasets.load_dataset("cornell-movie-review-data/rotten_tomatoes")` 載入資料，確認 `train (8530)`, `validation (1066)`, `test (1066)` 筆數正確。

### Phase 1: 探索性資料分析與資料品質檢測 (`src/eda.py`)
- **執行任務**：
  1. 統計正負類別比例、字數/字元數分佈，繪製 `figures/eda_length_dist.png`。
  2. 檢測資料特性與潛在雜訊：
     - 檢查重複樣本（Duplicates）與標點空白格式。
     - 使用語言偵測（如 `langdetect` 或簡單規則）找出非英語評論（如西班牙文）並列出清單。
     - 統計高頻詞與轉折詞（`but`, `yet`, `however`, `though`）出現比例。
- **驗收輸出**：`results/eda_summary.json`、`figures/eda_length_dist.png`。

### Phase 2: 基準模型、手刻演算法與特徵工程 (`src/custom_models.py`, `src/baselines_fe.py`)
- **對應指南**：Model Effectiveness (A), Model Complexity (B), Baselines (D), Feature Engineering。
- **執行任務**：
  1. **手刻模組**：在 `src/custom_models.py` 實作 `ScratchMultinomialNB`（含 Laplace smoothing），驗證其與 `sklearn.naive_bayes.MultinomialNB` 準確率誤差 `< 0.5%`。
  2. **基準模型 (Baselines)**：
     - `Multinomial Naïve Bayes` (Scratch & Sklearn)
     - `kNN` (TF-IDF + Cosine similarity，測試 $k \in \{5, 15, 31\}$)
     - `Logistic Regression` & `Linear SVM (LinearSVC)`
  3. **評估方式**：
     - 在 `train + validation` 上執行 **Repeated Stratified K-Fold CV**（如 5-fold x 3 repeats 或 10-fold x 5 repeats，依 `config.yaml` 設定）回報 `Mean ± Std`。
     - 同時在官方 `test` set 上評估，以便與外部 SOTA 比較。
  4. **特徵工程實驗**：
     - **擴充特徵**：比較 Unigram vs. Unigram+Bigram (1,2) vs. Char N-gram (3,5) + 否定詞處理（如 `not_good`）。
     - **縮減特徵（降維與複雜度權衡）**：使用 `SelectKBest(chi2)` 或 `TruncatedSVD`，測試特徵數 $K \in \{500, 1000, 3000, 5000, 10000, \text{All}\}$，繪製 `figures/feature_selection_curve.png`，找出「效能幾乎不降但特徵最少」的甜蜜點。
- **驗收輸出**：將所有 Baseline 與特徵工程結果寫入 `results/metrics_summary.csv`。

### Phase 3: 深度學習、基礎模型與非線性消融 (`src/deep_models.py`)
- **對應指南**：End-to-End / Foundation Models, SOTA Comparison, Bonus H (Nonlinearity)。
- **執行任務**：
  1. **輕量級深度模型與非線性消融 (Bonus H)**：
     - 實作簡易 `TextMLP`（以 TF-IDF 或平均詞向量為輸入），設計對照組：
       - **With Nonlinearity**：包含 `ReLU` / `GELU` 激活函數。
       - **Without Nonlinearity (Ablation)**：移除所有激活函數（退化為線性疊加）。
     - 記錄兩組效能差異，驗證影評情感分類的非線性特性，輸出至 `results/ablation_nonlinearity.csv`。
  2. **預訓練基礎模型 (Foundation Models)**：
     - 微調 `distilbert-base-uncased`、`roberta-base`、`microsoft/deberta-v3-base`（依 `config.yaml` 開關控制）。
     - 記錄每個模型的參數量、訓練時間、推論延遲，以及在官方 `test` set 上的完整指標。
  3. **融合實驗 (Hybrid / Ensemble)**：
     - 測試將表現最好的傳統模型（如 TF-IDF + Logistic Regression）與 Transformer 的預測機率做加權平均（Soft Voting），驗證手工特徵是否能輔助深度模型。
- **驗收輸出**：更新 `results/metrics_summary.csv` 與 `results/ablation_nonlinearity.csv`。

### Phase 4: 資料量影響與小資料研究 (`src/data_size_exp.py`)
- **對應指南**：The Data Size (C), Bonus G (Small-data research)。
- **執行任務**：
  1. 依分層抽樣（Stratified Sampling）從訓練集中抽取比例：`1%`, `5%`, `10%`, `25%`, `50%`, `100%`。
  2. 分別訓練代表性傳統模型（`TF-IDF + Logistic Regression`、`Naïve Bayes`）與代表性基礎模型（`DeBERTa-v3` 或 `RoBERTa`）。
  3. 記錄各比例下在官方 `test` set 的 Accuracy 與 Macro-F1，繪製 `figures/learning_curve.png`。
- **驗收輸出**：`results/learning_curve.csv`、`figures/learning_curve.png`。

### Phase 5: 進階加分實驗 (`src/bonus_experiments.py`)
- **對應指南**：Bonus F (Domain Knowledge), Bonus K (Transfer Learning), Bonus I/J (GenAI / LLM，選用)。
- **執行任務**：
  1. **Bonus F (領域知識 - 轉折詞後半句加權)**：
     - 設計規則特徵：偵測評論中的轉折詞（`but`, `yet`, `however`, `though`, `although`），將轉折詞**之後**的子句權重加倍（或獨立抽取特徵），比較加入此領域知識前後對 `Logistic Regression` / `SVM` 在「含轉折詞子集」上的準確率提升。
  2. **Bonus K (遷移學習 - 資料切分 / 外部影評)**：
     - 方案 A（無需額外大資料）：將 Rotten Tomatoes 依句長切分為「短評」與「長評」，測試跨長度遷移效果。
     - 方案 B（若 `config.yaml` 開啟 `use_imdb_transfer: true`）：載入 `imdb` 影評子集（如 5,000 筆）先進行預訓練/微調，再遷移至 Rotten Tomatoes 測試集，評估 Zero-shot 與 Few-shot 遷移增益。
  3. **Bonus I/J (LLM 輔助，若環境有 API Key 則執行，否則保留模組介面)**：
     - 提供介面針對模型預測錯誤的 50 筆 Hard Examples 產生 LLM Rationale 或改寫增強資料，若未設定 `OPENAI_API_KEY` / `GEMINI_API_KEY` 則跳過並印出提示，不中斷整體流程。
- **驗收輸出**：將 Bonus 實驗結果寫入 `results/metrics_summary.csv`。

### Phase 6: 綜合視覺化、錯誤分析與新手指南 (`src/evaluate_and_plot.py`)
- **執行任務**：
  1. 繪製 **模型效能 vs. 複雜度權衡圖** (`figures/complexity_vs_accuracy.png`)：X 軸為推論延遲或對數參數量，Y 軸為 Test Accuracy，清楚標示各模型位置。
  2. 繪製最佳模型的混淆矩陣 (`figures/confusion_matrix_best.png`)。
  3. **錯誤分析 (Error Analysis)**：輸出最佳模型在 `test` set 上預測錯誤的樣本至 `results/error_analysis.csv`（含原文、真實標籤、預測標籤、預測信心度），方便人工檢視反諷句與標籤雜訊。
  4. 在終端機印出完整的 Markdown 格式摘要表，可直接貼入 `REPORT_OUTLINE.md`。

---

## 3. 執行指令 (Quick Run Commands)

Antigravity 完成程式碼撰寫後，請依序執行並確認無報錯：
```bash
python src/eda.py
python src/baselines_fe.py
python src/deep_models.py
python src/data_size_exp.py
python src/bonus_experiments.py
python src/evaluate_and_plot.py
```