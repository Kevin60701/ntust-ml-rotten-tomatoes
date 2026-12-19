# 國立臺灣科技大學 資訊工程研究所 機器學習（CS5087701）期末專案報告

**專題題目：** 句子級電影評論情感分類之全面基準研究：傳統模型、特徵工程、基礎模型與領域適應之系統性比較  
**專案類型：** 資料導向型（Data-Oriented）  
**資料集：** `cornell-movie-review-data/rotten_tomatoes`（Hugging Face，共 10,662 筆評論）  
**程式碼與實驗專案路徑：** `rotten_tomatoes_ml_project/`

---

## 摘要（Abstract）

本研究針對電影評論句子級二元情感分類任務（Rotten Tomatoes，Fresh 正面 vs. Rotten 負面），在嚴格防範資料洩漏與 SST-2 語料污染的前提下，系統性地評估涵蓋**自行手刻演算法、傳統機器學習基準、手工特徵工程與降維、淺層神經網路非線性消融、純預訓練基礎模型（Transformers）以及混合軟投票集成**等共 30 組實驗配置。研究結果顯示：(1) 自製 `ScratchTfidfVectorizer + ScratchMultinomialNB` 與 `scikit-learn` 官方實作達成完全一致（Test Accuracy 同為 **79.74%**，最大機率誤差僅 $8.10 \times 10^{-15}$）；(2) 結合否定詞範圍標記與詞／字元 N-gram 之特徵工程可將傳統線性模型由 77.20% 推進至 **80.39%**，且 `SelectKBest(chi2)` 在僅保留 20.8% 特徵（5,000 維）時即維持 78.42% 的效能甜蜜點；(3) 純預訓練 `microsoft/deberta-v3-base` 取得 **90.81%** Test Accuracy（ROC-AUC **0.9683**），進一步與最佳傳統 TF-IDF 模型進行驗證集調權之軟投票混合集成（$w_{\text{DeBERTa}} = 0.72$），可將官方測試準確率推升至 **91.09%** 並將 Log-Loss 由 0.3061 顯著改善至 **0.2513**；(4) 小資料學習曲線與跨長度遷移實驗進一步證實，預訓練上下文表徵在僅有 5%～25% 標註資料或面對句長領域偏移時，展現出顯著優於詞袋模型的樣本效率與強健性。

---

## 1. 研究動機、問題定義與實驗規範

### 1.1 任務與研究目標
電影影評短句（Sentence-Level Movie Reviews）常具有**高度濃縮、雙關反諷、先褒後貶（轉折詞結構）與隱性文化典故**等語言特性，使其遠比長篇影評（如 IMDB）更具挑戰性。本研究旨在從六大面向全面剖析此資料集：
1. **模型效能（Effectiveness）**：比較機率式、距離式、線性判別式、淺層神經網路與預訓練 Transformer 之表現。
2. **複雜度與延遲權衡（Complexity vs. Latency）**：量化參數量／特徵數、訓練時間與推論延遲（ms/sample），描繪 Pareto 效率前緣。
3. **自製核心演算法（Custom Implementation）**：從零手刻 TF-IDF 與 Multinomial Naïve Bayes，並驗證數值等價性。
4. **資料量與小資料效率（Data Size & Bonus G）**：在 1%～100% 分層抽樣下探討傳統模型與預訓練模型之學習曲線。
5. **模型機制與進階探索（Bonus H / F / K / I-J）**：進行非線性激活消融、領域知識轉折詞加權、跨句長領域遷移與 LLM 錯誤案例分析介面建置。
6. **深度錯誤分析（Error Analysis）**：針對最佳模型之誤判案例進行量化分類與質性解讀。

### 1.2 嚴格防呆與防洩漏守則（Strict Guardrails）
1. **杜絕 SST-2 資料污染**：Rotten Tomatoes 語料與 Stanford Sentiment Treebank（SST-2）高度重疊，故本研究**嚴格禁止**任何已在 SST-2 上微調過的模型（如 `distilbert-base-uncased-finetuned-sst-2-english`），並在程式中設下斷言檢查，所有 Transformer 皆從純預訓練權重（`distilbert-base-uncased`、`roberta-base`、`microsoft/deberta-v3-base`）從頭微調分類頭。
2. **零特徵洩漏管線**：所有 TF-IDF 向量化、否定詞轉換、$\chi^2$ 特徵選擇、TruncatedSVD 與轉折子句抽取皆封裝於 `sklearn.pipeline.Pipeline` 內，嚴格限定僅在訓練折（Train Fold）上 `fit`。
3. **統一評測與可重現性**：所有實驗統一讀取 `config.yaml` 固定 `seed = 42`（涵蓋 Python、NumPy、PyTorch）。傳統模型同時回報 `train + validation`（9,596 筆）之 **5-fold × 3-repeat Stratified CV（Mean ± Std）**，且所有模型（含傳統、MLP、Transformer、集成）皆統一於相同 `train (8,530)` 訓練、於 `validation (1,066)` 選模調參、並於官方 `test (1,066)` 評測 `Accuracy`、`Macro-F1`、`ROC-AUC` 與 `Log-Loss`。
4. **硬體與工程調校紀實**：本機配備 **NVIDIA GeForce GTX 1650（4 GB VRAM，Turing TU117 架構）**。微基準實測發現，因 GTX 1650 不具 FP16 Tensor Cores，在 CUDA 12.4 下以原生 **FP32 搭配動態批次補齊（Dynamic Batch Padding）** 訓練 DistilBERT 比 FP16 快約 **4.5 倍**（單 epoch 由 374 秒降至 83 秒）；此外，`transformers 5.x` 預設以 safetensors 原生 `float16` 載入 `microsoft/deberta-v3-base`，易在 AdamW 更新時發生梯度溢位（NaN），經強制指定 `dtype=torch.float32` 並搭配 `use_reentrant=False` 之 gradient checkpointing 後，於 4 GB 顯存內穩定收斂並達最佳單模型表現。

---

## 2. 探索性資料分析與資料品質檢測（Phase 1）

透過 `src/eda.py` 對完整 10,662 筆影評進行資料品質與語言結構體檢，結果詳見 `results/eda_summary.json` 與圖 1：

| 資料切分（Split） | 樣本數 | 正面比例 | 平均字數 ± 標準差 | 中位數 / P95 / 最大字數 | 平均字元數 | 切分內重複數 |
|---|---:|---:|---:|---:|---:|---:|
| `train` | 8,530 | 50.0% | 20.99 ± 9.37 | 20 / 37 / 59 | 113.97 | 0 |
| `validation` | 1,066 | 50.0% | 21.00 ± 9.64 | 21 / 38 / 54 | 114.30 | 0 |
| `test` | 1,066 | 50.0% | 21.22 ± 9.52 | 20 / 38 / 52 | 115.52 | 0 |

### 關鍵資料品質與語言洞察
1. **高度純淨與平衡**：三個切分皆為精準的 50/50 平衡分佈，且 `train-val`、`train-test`、`val-test` 之間**精確重疊樣本數均為 0**，無資料重複洩漏風險。
2. **前處理格式特徵**：全資料集皆已轉為小寫（大寫字元比例 `0.0%`），並帶有 Penn Treebank 風格之預斷詞空白（`96.82%` 句點前有空白、`57.90%` 逗號前有空白）。
3. **非英語評論雜訊**：透過固定隨機種子之 `langdetect` 搭配英文停用詞過濾，共標記出 **150 筆** 潛在非英語片段，其中包含真實的西班牙文（36 筆）與葡萄牙文（24 筆）完整影評（例如：`'compleja e intelectualmente retadora , el ladrón de orquídeas es uno de esos filmes que vale la pena ver...'`、`desta vez , columbus capturou o pomo de ouro .`），這為純英文詞袋模型帶來外語詞彙未登錄（OOV）雜訊，也解釋了字元 N-gram 與子詞（Subword）Tokenizer 的優勢。
4. **高鑑別度詞彙（Smoothed Log-Odds）**：
   - **最正面詞彙**：`engrossing` (+2.65)、`flaws` (+2.36，有趣現象：影評常寫 *"despite its flaws, it works"* 屬讓步式正面讚譽)、`absorbing` (+2.31)、`refreshing` (+2.31)、`touching` (+2.26)、`wonderful` (+2.21)、`portrait` (+2.21)。
   - **最負面詞彙**：`unfunny` (-3.17，出現 23 次皆為負面)、`boring` (-2.45)、`mediocre` (-2.34)、`flat` (-2.32)、`generic` (-2.29)、`dull` (-2.29)、`stupid` (-2.19)、`bland` (-2.03)。
5. **轉折話語標記（Contrastive Discourse Markers）盛行**：全資料集有 **18.30%**（1,951 筆）評論包含 `but`（15.13%）、`though`（1.48%）、`yet`（1.16%）、`although`（0.57%）或 `however`（0.28%），且含轉折詞評論之正負比例約 49.2% / 50.8%，顯示單看詞頻極易受前半句誤導，成為本研究設計 Bonus F 領域知識實驗的核心動機。

![圖 1：Rotten Tomatoes 字數分佈、切分字元長度與轉折詞出現比例](figures/eda_length_dist.png)

---

## 3. 手刻演算法、傳統基準與特徵工程（Phase 2）

### 3.1 自製核心演算法與數值等價驗證（Custom Implementation Credit）
為深入理解文本向量化與貝氏機率推論底層機制，本研究於 `src/custom_models.py` 中使用 NumPy 與 SciPy 稀疏矩陣，遵循 `scikit-learn` Estimator 介面從零實作兩個核心類別：
- **`ScratchTfidfVectorizer`**：實作正則斷詞、N-gram 切分、`min_df`/`max_df` 過濾、平滑逆文件頻率 $\text{IDF}(t) = \ln\left(\frac{1 + N}{1 + \text{df}(t)}\right) + 1$ 與 L2 列正規化。
- **`ScratchMultinomialNB`**：實作含 Laplace / Lidstone 平滑項 $\alpha$ 之類別對數先驗與條件機率：
  $$\log P(w_j \mid c) = \log \frac{\text{count}(c, j) + \alpha}{\sum_{k=1}^{V} \text{count}(c, k) + \alpha V}$$
  並以 Log-Sum-Exp 確保後驗機率計算之數值穩定性。

**驗證結果**：在完全相同的訓練與測試資料下，`Scratch TF-IDF + Scratch MNB` 與 `Sklearn TF-IDF + MultinomialNB` 之官方測試集準確率皆為 **79.7373%**（絕對誤差 **`0.000000`**，遠低於 `< 0.5%` 門檻），所有 1,066 筆測試樣本之最大預測機率差異僅 **`8.10e-15`**（浮點機器精度等級），5-fold × 3-repeat CV 亦完全一致（`77.18 ± 0.85%`）。

### 3.2 基準模型與特徵工程擴充實驗
所有特徵工程實驗均封裝於 `Pipeline` 內執行，系統性比較 Unigram、Word(1,2)、Char `char_wb` (3,5)、自製**否定詞範圍標記器（`NegationTagger`，將否定詞後 3 個詞以 `not_` 前綴標記，如 `not good` → `not not_good`）**，以及多視角特徵聯集（`FeatureUnion`）：

| 階段 | 模型與特徵配置 | 5×3 Repeated CV Acc | Val Acc | Test Acc | Test F1 | Test AUC | 特徵／參數數 | 推論延遲 (ms/ex) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | **Scratch TF-IDF + Scratch MNB**（自製） | 77.18 ± 0.85% | 77.95% | **79.74%** | 79.73% | 0.8824 | 33.0K | 0.0666 |
| Baseline | Sklearn TF-IDF + MultinomialNB | 77.18 ± 0.85% | 77.95% | **79.74%** | 79.73% | 0.8824 | 33.0K | 0.0387 |
| Baseline | TF-IDF + kNN ($k=5$, cosine) | 71.33 ± 0.97% | 71.86% | 71.67% | 71.67% | 0.7898 | 135.7K | 0.4941 |
| Baseline | TF-IDF + kNN ($k=15$, cosine) | 73.68 ± 0.84% | 74.11% | 74.20% | 74.20% | 0.8339 | 135.7K | 0.4946 |
| Baseline | TF-IDF + kNN ($k=31$, cosine) | 74.98 ± 0.96% | 76.36% | 75.23% | 75.23% | 0.8442 | 135.7K | 0.4879 |
| Baseline | TF-IDF (1,1) + LogisticRegression | 75.89 ± 1.10% | 74.77% | 77.20% | 77.20% | 0.8597 | 8.7K | 0.0355 |
| Baseline | TF-IDF (1,1) + LinearSVC (Calibrated) | 76.52 ± 1.04% | 75.61% | 77.39% | 77.39% | 0.8663 | 8.7K | 0.0401 |
| FE 擴充 | Word (1,2) + LogReg | 76.83 ± 1.08% | 75.14% | 78.52% | 78.52% | 0.8712 | 24.1K | 0.0606 |
| FE 擴充 | Char `char_wb` (3,5) + LogReg | 76.83 ± 1.12% | 76.55% | 79.92% | 79.92% | 0.8801 | 40.2K | 0.3458 |
| FE 擴充 | Negation + Word (1,2) + LogReg | 77.50 ± 0.98% | 76.83% | 79.27% | 79.27% | 0.8725 | 24.3K | 0.1013 |
| FE 擴充 | **Negation Word(1,2) + Char(3,5) + LogReg** | 78.69 ± 1.33% | **78.80%** | **80.30%** | 80.30% | 0.8921 | 64.4K | 0.4682 |
| FE 擴充 | **Negation Word(1,2) + Char(3,5) + LinearSVC** | 78.69 ± 1.39% | 78.52% | **80.39%** | **80.39%** | 0.8923 | 64.4K | 0.4814 |
| FE 擴充 | **Negation Word(1,2) + Char(3,5) + MNB** | **79.12 ± 0.88%** | **78.80%** | 80.02% | 80.01% | **0.8939** | 128.8K | 0.5075 |

**關鍵觀察**：
1. **kNN 隨 $k$ 增加而改善但仍受維度災難限制**：從 $k=5$（71.67%）增至 $k=31$（75.23%）可降低高維稀疏空間的鄰域雜訊，但推論延遲（0.49 ms/ex）遠高於線性模型（0.036 ms/ex）且準確率落後約 5%。
2. **特徵工程呈現穩定疊加增益**：對 Logistic Regression 而言，從 Unigram（77.20%）加入 Bigram（+1.32%）、加入否定詞標記（再 +0.75%）、再融合字元 3–5 gram（捕捉詞綴形態如 `un-`、`-less` 及少見詞，推進至 **80.30%**），使線性模型累積獲得 **+3.10%** 的測試準確率提升與 **+0.0324** 的 AUC 提升；Calibrated LinearSVC 亦達 **80.39%**，為傳統模型最佳表現。

### 3.3 特徵選擇與降維權衡（Chi-Square vs. TruncatedSVD）
以 `Word (1,2) + LogReg`（全特徵共 24,083 維）為基準，系統性評估監督式特徵篩選 `SelectKBest(chi2)` 與非監督式潛在語意降維 `TruncatedSVD (LSA)`：

| 降維方式 | 維度 $K$（佔全特徵比） | 5×3 CV Acc | Val Acc | Test Acc | Test F1 | 推論延遲 (ms/ex) |
|---|---:|---:|---:|---:|---:|---:|
| `SelectKBest(chi2)` | 500 (2.1%) | 71.06 ± 0.82% | 69.89% | 72.61% | 72.59% | 0.0708 |
| `SelectKBest(chi2)` | 1,000 (4.2%) | 73.43 ± 0.90% | 71.39% | 74.95% | 74.94% | 0.0674 |
| `SelectKBest(chi2)` | 3,000 (12.5%) | 75.33 ± 1.02% | 75.42% | 77.77% | 77.77% | 0.0790 |
| **`SelectKBest(chi2)`（甜蜜點）** | **5,000 (20.8%)** | **75.88 ± 0.97%** | **75.89%** | **78.42%** | **78.42%** | **0.0704** |
| `SelectKBest(chi2)` | 10,000 (41.5%) | 76.55 ± 0.95% | 75.80% | **79.55%** | 79.54% | 0.0685 |
| `SelectKBest(chi2)` | All (24,083, 100%) | 76.83 ± 1.08% | 75.14% | 78.52% | 78.52% | 0.0659 |
| `TruncatedSVD (LSA)` | 100 | — | 67.07% | 67.07% | 67.06% | 0.0900 |
| `TruncatedSVD (LSA)` | 300 | — | 70.45% | 72.80% | 72.80% | 0.1029 |
| `TruncatedSVD (LSA)` | 500 | — | 70.92% | **75.14%** | 75.14% | 0.1308 |

**關鍵發現**：
- **甜蜜點（Sweet Spot）位於 $K = 5,000$**：僅使用約五分之一的特徵量，即達到與全特徵幾乎持平的測試準確率（78.42% vs. 78.52%）；當 $K = 10,000$ 時，剔除低頻雜訊詞更使測試準確率反超全特徵 +1.03%（79.55%）。
- **極低維度下 SVD 勝過 Chi2**：在同樣僅 500 維預算下，密集語意投影 `TruncatedSVD (500)`（75.14%）顯著勝出稀疏詞選擇 `Chi2 (500)`（72.61%）達 **+2.53%**，證明當特徵空間嚴重受壓縮時，LSA 透過聚合近義詞共現結構能保留更多語意資訊。

![圖 2：Chi-square 特徵選擇與 TruncatedSVD 降維準確率權衡曲線](figures/feature_selection_curve.png)

---

## 4. 深度學習、非線性消融與基礎模型評估（Phase 3）

### 4.1 輕量級 TextMLP 與非線性消融研究（Bonus H）
為檢驗影評情感分類之非線性特性，本研究以 TF-IDF（8,000 維，僅於訓練集擬合）作為輸入，建構兩層隱藏層架構 `Linear(8000, 256) → Act/Dropout → Linear(256, 64) → Act/Dropout → Linear(64, 2)`（共 2.06M 參數），於 3 組隨機種子（42、43、44）進行嚴格對照：

| 消融變體（TextMLP, 3 Seeds 平均） | Val Acc | Test Acc (Mean ± Std) | Test F1 | Test AUC | Test Log-Loss | 推論延遲 (ms/ex) |
|---|---:|---:|---:|---:|---:|---:|
| **無非線性（Linear Ablation / Identity）** | **74.92%** | 77.99 ± 0.38% | 77.98% | 0.8633 | 0.4581 | 0.0061 |
| **含 ReLU 非線性激活** | 74.70% | 77.42 ± 0.85% | 77.41% | 0.8599 | 0.4689 | 0.0040 |
| **含 GELU 非線性激活** | 74.70% | **78.21 ± 0.11%** | **78.20%** | **0.8635** | **0.4580** | 0.0032 |

**深度剖析**：
- 在高維稀疏詞袋（Bag-of-Words）空間中，線性超平面本身已具備約 78% 的強基準能力；直接套用 `ReLU` 反而因稀疏輸入引發神經元失活（Dying ReLU）而略降準確率並放大種子變異（±0.85%）；改用平滑可微之 `GELU` 則達成最高平均準確率（**78.21%**）、最低變異（±0.11%）與最低 Log-Loss（0.4580）。
- **核心結論**：影評情感分析從 ~80% 躍升至 ~91% 的關鍵，並非詞袋特徵上的淺層非線性映射，而是 Transformer 透過**多層自注意力（Self-Attention）與深層 GELU** 所建模的**詞序組合、遠距否定與上下文語用非線性**。

### 4.2 純預訓練基礎模型微調與軟投票混合集成
所有 Transformer 皆於相同 8,530 筆訓練資料上微調 3 epochs（`lr=2e-5`, `weight_decay=0.01`, effective batch size = 32, 10% linear warmup），嚴格依驗證集 Macro-F1 挑選最佳檢查點：

| 模型（均為純預訓練權重，無 SST-2 洩漏） | Val Acc | Test Acc | Test F1 | Test AUC | Log-Loss | 參數量 | 訓練時間 (s) | 推論延遲 (ms/ex) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `distilbert-base-uncased` | 85.18% | **83.30%** | 83.30% | 0.9165 | 0.4505 | 67.0M | 296.3 | 4.304 |
| `roberta-base` | 88.37% | **88.46%** | 88.46% | 0.9347 | 0.3252 | 124.6M | 553.0 | 7.796 |
| `Hybrid Ensemble (RoBERTa + Best TF-IDF, w=0.90)` | 88.46% | **88.46%** | 88.46% | 0.9423 | 0.3062 | 124.6M | 553.0 | 7.796 |
| `microsoft/deberta-v3-base` | 91.74% | **90.81%** | 90.81% | **0.9683** | 0.3061 | 184.4M | 1135.5 | 9.925 |
| **`Hybrid Ensemble (DeBERTa-v3 + Best TF-IDF, w=0.72)`** | **91.84%** | **91.09%** | **91.09%** | 0.9601 | **0.2513** | 184.4M | 1135.5 | 9.925 |
| `Ensemble: All Transformers (Soft Voting)` | 89.96% | **89.49%** | 89.49% | 0.9549 | 0.2770 | 376.0M | 1984.8 | 22.025 |

**重要發現**：
1. **架構演進帶來顯著增益**：從 6 層蒸餾模型 `DistilBERT`（83.30%），至動態遮罩大型預訓練 `RoBERTa-base`（88.46%，+5.16%），再到具備解耦相對位置注意力與 ELECTRA 替換詞偵測預訓練之 `DeBERTa-v3-base`（**90.81%**，再 +2.35%，ROC-AUC 高達 **0.9683**）。
2. **手工特徵有效互補並校準深層模型**：將表現最佳之傳統模型（`Negation Word(1,2) + Char(3,5) + LogReg`，80.30%）與 `DeBERTa-v3` 進行軟投票融合（權重 $w_{\text{tr}} = 0.72, w_{\text{tfidf}} = 0.28$ 嚴格於驗證集調參），不僅將官方測試集準確率推進至全研究最高 **91.09%**（+0.28%），更將測試集 Log-Loss 由過度自信的 0.3061 大幅改善至 **0.2513**（降幅 17.9%）；反觀三模型等權集成因納入較弱的 DistilBERT（83.30%）反而拉低至 89.49%。
3. **複雜度與延遲權衡（圖 3）**：Pareto 效率前緣清楚劃分出三大應用區間——極致輕量端點（`Chi2-5K` / `Scratch MNB`，~0.04–0.07 ms/ex，約 78–80%）、高性價比特徵工程端點（`FE LinearSVC/LogReg`，~0.47 ms/ex，80.4%），以及高精度深度模型端點（`DeBERTa-v3` 與 `Hybrid Ensemble`，~9.9 ms/ex，90.8%–91.1%，以約 150× 推論延遲換取 +10.7% 準確率躍升）。

![圖 3：模型複雜度（對數參數量）與推論延遲 vs. 官方測試集準確率之 Pareto 權衡圖](figures/complexity_vs_accuracy.png)

---

## 5. 資料量影響與小資料研究（Phase 4 / Bonus G）

於訓練集依分層抽樣抽取 `1% / 5% / 10% / 25% / 50% / 100%`（85 至 8,530 筆），在官方 `test (1,066)` 上比較 `TF-IDF + MultinomialNB`、`TF-IDF + LogisticRegression` 與純預訓練 `distilbert-base-uncased`：

| 訓練比例 | 訓練筆數 | TF-IDF + LogisticRegression | TF-IDF + MultinomialNB | `distilbert-base-uncased` | DistilBERT vs. LogReg 差距 |
|---:|---:|---:|---:|---:|---:|
| 1% | 85 | 58.35% | 58.82% | **58.91%** | +0.56% |
| **5%** | **426** | 63.32% | 65.67% | **76.08%** | **+12.76%** |
| **10%** | **853** | 66.14% | 68.20% | **78.24%** | **+12.10%** |
| **25%** | **2,132** | 71.86% | 74.58% | **82.65%** | **+10.79%** |
| 50% | 4,265 | 76.64% | 76.83% | **83.77%** | +7.13% |
| 100% | 8,530 | 79.08% | 80.86% | **83.30%** | +4.22% |

**核心洞察**：
- **極端小資料（1%，85 筆）**：三者皆逼近 58%～59%，因 85 筆資料連 Transformer 分類頭都難以充分建立任務邊界。
- **低資源甜蜜區間（5%～25%）**：一旦樣本達到 426 筆（5%），預訓練語言模型爆發壓倒性優勢（**76.08%**，超越 LogReg 達 **+12.76%**）；僅用 **25% 資料（2,132 筆）**，DistilBERT（**82.65%**）即超越 100% 全資料訓練之傳統模型（80.86%），展現約 **4 倍以上的標註資料效率**。
- **生成式 vs. 判別式傳統模型**：在所有資料量下，`MultinomialNB` 均一致領先 `LogisticRegression` 約 1.5%～2.7%，印證經典理論（Ng & Jordan, 2001）：高維稀疏文本上，生成式樸素貝氏因強獨立性歸納偏置（Inductive Bias）在中小樣本階段收斂更快、抗過擬合能力更強。

![圖 4：不同訓練資料規模下傳統模型與 DistilBERT 之測試準確率與 Macro-F1 學習曲線](figures/learning_curve.png)

---

## 6. 進階加分實驗（Phase 5：Bonus F / K / I-J）

### 6.1 Bonus F：領域知識 — 轉折詞後半句加權（Contrastive Clause Weighting）
針對 EDA 發現之 18.3% 轉折評論，本研究設計 `PostContrastiveExtractor`，擷取最後一個轉折詞（`but`/`yet`/`however`/`though`/`although` 等）之後的子句作為額外 TF-IDF 特徵空間並賦予較高權重（於驗證集調得 $w_{\text{post}} = 1.5$）：

| 模型配置 | Val 轉折子集 Acc | Full Test Acc (n=1,066) | Test 轉折子集 Acc (n=221) | Test 轉折子集 F1 |
|---|---:|---:|---:|---:|
| Baseline Word(1,2) + LogReg | 69.34% | **78.52%** | **72.85%** | **72.60%** |
| Domain-Knowledge: Contrastive-Weighted LogReg | **74.53%** (+5.19%) | 77.49% | 66.52% (-6.33%) | 66.43% |
| Baseline Word(1,2) + LinearSVC | 68.87% | **79.46%** | **73.30%** | **73.04%** |
| Domain-Knowledge: Contrastive-Weighted LinearSVC | **74.53%** (+5.66%) | 78.52% | 67.87% (-5.43%) | 67.78% |

**反面實證與方法論反思**：此實驗呈現極具研究價值的現象——在驗證集轉折子集上，後半句加權帶來高達 **+5.19%～+5.66%** 的顯著提升，但在獨立測試集轉折子集上卻下滑約 5%～6%。剖析錯誤句型可發現兩大原因：(1) 英文讓步句同時存在 *"although X, Y"*（結論在後）與 *"X, although Y"*（結論在前）兩種語序，固定加權後半句會將後置輕微讓步過度放大；(2) 將後半句另立獨立詞彙空間，相當於在僅約 1,600 筆訓練轉折句上過度分割稀疏特徵，造成驗證集過擬合。這正反面印證了為何基於句法上下文的 Self-Attention（DeBERTa-v3）能遠勝靜態規則特徵。

### 6.2 Bonus K：遷移學習 — 短評 ↔ 長評跨長度領域適應
以訓練集中位字數（20 字）將語料切分為**短評（≤ 20 字）**與**長評（> 20 字）**兩個子領域，評估 Zero-shot 跨長度遷移與 Few-shot（加入 10% 目標領域樣本）適應效果：

| 模型 | 遷移設定（Source → Target） | 訓練筆數 | 測試筆數 | Test Acc | Test F1 | Test AUC |
|---|---|---:|---:|---:|---:|---:|
| TF-IDF + LogReg | Zero-shot (`Short → Long`) | 4,287 | 524 | 74.05% | 74.01% | 0.8122 |
| TF-IDF + LogReg | Few-shot (`Short + 10% Long → Long`) | 4,711 | 524 | 73.85% | 73.85% | 0.8198 |
| TF-IDF + LogReg | In-domain (`Long → Long`) | 4,243 | 524 | **75.95%** | 75.95% | 0.8272 |
| TF-IDF + LogReg | Zero-shot (`Long → Short`) | 4,243 | 542 | 75.83% | 75.81% | 0.8330 |
| TF-IDF + LogReg | Few-shot (`Long + 10% Short → Short`) | 4,671 | 542 | **77.12%** | 77.07% | 0.8447 |
| TF-IDF + LogReg | In-domain (`Short → Short`) | 4,287 | 542 | 76.75% | 76.75% | 0.8608 |
| **`distilbert-base-uncased`** | **Zero-shot (`Short → Long`)** | 4,287 | 524 | **83.21%** | **83.21%** | **0.8973** |
| `distilbert-base-uncased` | Few-shot (`Short + 10% Long → Long`) | 4,711 | 524 | 82.63% | 82.62% | 0.8952 |

**關鍵發現**：
1. **長評遷移至短評優於短評遷移至長評（不對稱遷移）**：對 TF-IDF 而言，由短評 Zero-shot 遷移至長評會損失 -1.90%（74.05% vs. 75.95%）；反之，由長評搭配 10% 短評遷移至短評達 **77.12%**，甚至超越純短評領域內訓練（76.75%），因長評提供更豐富的詞彙覆蓋度。
2. **基礎模型具備極強跨長度泛化力**：`DistilBERT` 僅在短評（≤ 20 字，4,287 筆）微調後，Zero-shot 測試於長評（> 20 字）即達 **83.21%**，幾乎與全資料集微調表現（83.30%）一致，展現對句長分佈偏移的卓越強健性。

### 6.3 Bonus I/J：LLM 輔助困難樣本分析介面
已於 `src/bonus_experiments.py` 建立完整模組化介面（支援 `GEMINI_API_KEY` / `OPENAI_API_KEY` 環境變數切換），並自動自 `microsoft/deberta-v3-base` 匯出前 50 筆最高信心度誤判評論至 `results/llm_hard_examples_candidates.csv`，可供後續接軌大型語言模型生成推理解釋（Rationale）或語意改寫資料增強。

---

## 7. 錯誤分析、深度討論與結論（Phase 6）

### 7.1 最佳模型混淆矩陣與錯誤分佈
最佳模型 **Hybrid Ensemble (`DeBERTa-v3 + Best TF-IDF`)** 在 1,066 筆官方測試樣本中正確分類 971 筆（**91.09%**），僅誤判 **95 筆（8.91%）**。如圖 5 所示，負類召回率（**91.6%**，488/533，FP=45）與正類召回率（**90.6%**，483/533，FN=50）極為均衡，無顯著類別偏差。

針對全部 95 筆誤判樣本進行啟發式錯誤歸類（`results/error_analysis.csv`）：
- **隱性語意／反諷／標註雜訊（Nuanced / Implicit / Label Noise）**：38 筆（**40.0%**）
- **轉折／正負混合評價（Contrastive / Mixed Sentiment）**：31 筆（**32.6%**）
- **否定詞與委婉表達（Negation / Understatement）**：15 筆（**15.8%**）
- **極短隱晦評論（< 10 字）**：9 筆（**9.5%**）
- **引號／修辭疑問句**：2 筆（**2.1%**）

![圖 5：最佳模型 Hybrid Ensemble (DeBERTa-v3 + Best TF-IDF) 官方測試集混淆矩陣](figures/confusion_matrix_best.png)

### 7.2 高信心度典型誤判案例質性剖析
檢視信心度最高（> 0.89）的誤判樣本，可清楚看見目前 91% 準確率瓶頸的本質來源：

| 錯誤類型 | 信心度 | 原始評論（官方 Test Set） | 真實 / 預測 | 深度語言學成因分析 |
|---|---:|---|---|---|
| **邊界評分雜訊** | 0.968 | *"although i didn't hate this one , it's not very good either . it can be safely recommended as a video/dvd babysitter ."* | 正 / 負 | 文本語意偏負（*"not very good either"*），但原影評給予勉強及格（Fresh）門檻，屬二元化標註雜訊。 |
| **轉折後置批評** | 0.959 | *"the beautiful , unusual music is this film's chief draw , but its dreaminess may lull you to sleep ."* | 負 / 正 | 前半句出現強烈正面詞（*beautiful, chief draw*），後半句以委婉隱喻（*lull you to sleep*）表達枯燥。 |
| **標註主觀性** | 0.949 | *"never again , while nothing special , is pleasant , diverting and modest -- definitely a step in the right direction ."* | 負 / 正 | 通篇幾乎為正面讚美詞（*pleasant, diverting, step in the right direction*），卻標為負面，顯示資料集本身存在約 3%–5% 人類標註天花板。 |
| **戲劇類反諷** | 0.919 | *"the stunt work is top-notch ; the dialogue and drama often food-spittingly funny ."* | 負 / 正 | 字面稱讚 *top-notch* 與 *funny*，但評一部「劇情片（drama）好笑到噴飯」實為嚴厲嘲諷其荒謬。 |
| **流行文化典故反諷** | 0.897 | *"mariah carey gives us another peek at some of the magic we saw in glitter here in wisegirls ."* | 負 / 正 | 需要外部世界知識：電影 *Glitter* 為影史惡名昭彰的爛片，稱讚「重現 *Glitter* 的魔力」實為反話。 |
| **極短語用推論** | 0.896 | *"your children will be occupied for 72 minutes ."* | 正 / 負 | 僅 9 字且毫無情感形容詞，對家長觀眾而言「讓小孩安靜 72 分鐘」屬實用性正面推薦。 |

### 7.3 總結與未來展望
本研究完整實踐了從資料檢驗、手刻演算法、系統化特徵工程、非線性消融、純預訓練基礎模型微調到領域遷移與錯誤分析的端到端機器學習研究流程，歸納出三大實務結論：
1. **模型選擇取決於部署約束**：在極低延遲（`< 0.1 ms/ex`）與可解釋性需求下，`Chi2-5K` 或 `Negation + Word(1,2) + Char(3,5) + LinearSVC/MNB` 可穩定提供 **78.4%–80.4%** 之高性價比方案；若追求最高準確率且具 GPU 資源，純預訓練 `DeBERTa-v3` 結合最佳傳統 TF-IDF 模型之軟投票混合集成可達 **91.09% Test Accuracy** 與 **0.2513 Log-Loss**，證實傳統特徵與深度表徵具備實質互補價值。
2. **資料效率與領域強健性**：在標註資源受限（5%～25% 樣本）或面對句長分佈偏移時，預訓練基礎模型在準確率上領先傳統詞袋模型 **+9% 至 +13%**。
3. **未來改進方向**：剩餘約 8.9% 錯誤中，相當比例涉及**影史世界知識反諷（如 *Glitter*）、隱性語用與邊界標註雜訊**；未來可透過啟用本研究已建置之 LLM Rationale 介面（Bonus I/J）引入外部常識推論，並結合 Label Smoothing 或 Confident Learning 偵測訓練集標註雜訊，進一步逼近人類一致率上限。
