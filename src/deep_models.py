"""Phase 3: Deep Learning, Foundation Models, Nonlinearity Ablation & Hybrid Ensemble (src/deep_models.py)."""

from __future__ import annotations

import copy
import gc
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import TfidfVectorizer
from torch.utils.data import DataLoader, Dataset, TensorDataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.utils import (
    compute_metrics,
    count_torch_params,
    ensure_dirs,
    get_device,
    load_config,
    load_predictions,
    load_rotten_tomatoes_data,
    save_predictions,
    set_seed,
    upsert_metrics_rows,
)


# ----------------------------------------------------------------------
# Part 1: Lightweight TextMLP & Nonlinearity Ablation (Bonus H)
# ----------------------------------------------------------------------
class TextMLP(nn.Module):
    """2-hidden-layer MLP over TF-IDF inputs with toggleable nonlinearity (Bonus H)."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim1: int = 256,
        hidden_dim2: int = 64,
        activation: str = "relu",
        dropout: float = 0.4,
    ) -> None:
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim1)
        self.fc2 = nn.Linear(hidden_dim1, hidden_dim2)
        self.fc3 = nn.Linear(hidden_dim2, 2)
        self.drop = nn.Dropout(dropout)

        if activation == "relu":
            self.act: nn.Module = nn.ReLU()
        elif activation == "gelu":
            self.act = nn.GELU()
        elif activation == "none":
            self.act = nn.Identity()
        else:
            raise ValueError(f"Unsupported activation: {activation}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.drop(self.act(self.fc1(x)))
        x = self.drop(self.act(self.fc2(x)))
        return self.fc3(x)


def train_eval_text_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    activation: str,
    seed: int,
    device: torch.device,
    epochs: int = 12,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
) -> Dict[str, Any]:
    """Train one TextMLP variant, select best epoch on validation, and evaluate on test."""
    set_seed(seed)
    model = TextMLP(input_dim=X_train.shape[1], activation=activation).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()

    train_loader = DataLoader(
        TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long)),
        batch_size=batch_size,
        shuffle=True,
    )
    val_x = torch.tensor(X_val, dtype=torch.float32, device=device)
    test_x = torch.tensor(X_test, dtype=torch.float32, device=device)

    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())

    t0 = time.perf_counter()
    for _ in range(epochs):
        model.train()
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(val_x)
            val_loss = float(criterion(val_logits, torch.tensor(y_val, dtype=torch.long, device=device)).item())
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
    train_time = time.perf_counter() - t0

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_probs = torch.softmax(model(val_x), dim=-1).cpu().numpy()
        val_preds = np.argmax(val_probs, axis=1)

        # Measure inference latency on test set
        _ = model(test_x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_inf0 = time.perf_counter()
        n_rep = 10
        for _ in range(n_rep):
            test_probs = torch.softmax(model(test_x), dim=-1).cpu().numpy()
        if device.type == "cuda":
            torch.cuda.synchronize()
        infer_ms = (time.perf_counter() - t_inf0) / n_rep * 1000.0 / len(y_test)
        test_preds = np.argmax(test_probs, axis=1)

    val_m = compute_metrics(y_val, val_preds, val_probs)
    test_m = compute_metrics(y_test, test_preds, test_probs)
    return {
        "activation": activation,
        "seed": seed,
        "val_acc": val_m["accuracy"],
        "val_f1": val_m["macro_f1"],
        "val_auc": val_m["roc_auc"],
        "val_logloss": val_m["log_loss"],
        "test_acc": test_m["accuracy"],
        "test_f1": test_m["macro_f1"],
        "test_auc": test_m["roc_auc"],
        "test_logloss": test_m["log_loss"],
        "n_params": count_torch_params(model),
        "train_time_sec": train_time,
        "infer_ms_per_sample": infer_ms,
    }


def run_nonlinearity_ablation(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cfg: Dict[str, Any],
    device: torch.device,
) -> List[Dict[str, Any]]:
    """Run Bonus H: TextMLP with vs without nonlinear activation functions across 3 seeds."""
    print("\n[Phase 3 - Bonus H] Running TextMLP Nonlinearity Ablation (3 seeds)...")
    seed = int(cfg["project"]["seed"])
    dirs = ensure_dirs(cfg)

    # Fit TF-IDF strictly on training set (No Data Leakage)
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=8000, min_df=2, sublinear_tf=True)
    X_train = vec.fit_transform(train_df["text"]).toarray().astype(np.float32)
    X_val = vec.transform(val_df["text"]).toarray().astype(np.float32)
    X_test = vec.transform(test_df["text"]).toarray().astype(np.float32)
    y_train = train_df["label"].values
    y_val = val_df["label"].values
    y_test = test_df["label"].values

    ablation_rows: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []
    seeds = [seed, seed + 1, seed + 2]

    for act, display_name in [
        ("none", "TextMLP (No Nonlinearity / Linear Ablation)"),
        ("relu", "TextMLP (With ReLU Nonlinearity)"),
        ("gelu", "TextMLP (With GELU Nonlinearity)"),
    ]:
        runs = []
        for s in seeds:
            res = train_eval_text_mlp(
                X_train, y_train, X_val, y_val, X_test, y_test,
                activation=act, seed=s, device=device,
            )
            runs.append(res)
            ablation_rows.append({"variant": display_name, **res})

        df_r = pd.DataFrame(runs)
        mean_test_acc = float(df_r["test_acc"].mean())
        std_test_acc = float(df_r["test_acc"].std())
        mean_test_f1 = float(df_r["test_f1"].mean())
        print(
            f"  [{display_name:44s}] Test Acc={mean_test_acc:.4f}±{std_test_acc:.4f} | "
            f"F1={mean_test_f1:.4f} | AUC={df_r['test_auc'].mean():.4f} | "
            f"LogLoss={df_r['test_logloss'].mean():.4f}"
        )

        summary_rows.append(
            {
                "phase": "Phase3_Ablation",
                "model_name": display_name,
                "category": "Neural_MLP",
                "cv_acc_mean": np.nan,
                "cv_acc_std": np.nan,
                "cv_f1_mean": np.nan,
                "cv_f1_std": np.nan,
                "val_acc": float(df_r["val_acc"].mean()),
                "val_f1": float(df_r["val_f1"].mean()),
                "val_auc": float(df_r["val_auc"].mean()),
                "val_logloss": float(df_r["val_logloss"].mean()),
                "test_acc": mean_test_acc,
                "test_f1": mean_test_f1,
                "test_auc": float(df_r["test_auc"].mean()),
                "test_logloss": float(df_r["test_logloss"].mean()),
                "n_params_or_features": int(df_r["n_params"].iloc[0]),
                "train_time_sec": round(float(df_r["train_time_sec"].mean()), 4),
                "infer_ms_per_sample": round(float(df_r["infer_ms_per_sample"].mean()), 5),
                "notes": f"Mean over 3 seeds ({seeds}); Test Acc std={std_test_acc:.4f}",
            }
        )

    ablation_df = pd.DataFrame(ablation_rows)
    out_csv = dirs["results"] / "ablation_nonlinearity.csv"
    ablation_df.to_csv(out_csv, index=False)
    print(f"[Phase 3 - Bonus H] Saved nonlinearity ablation details to {out_csv}")
    return summary_rows


# ----------------------------------------------------------------------
# Part 2: Pretrained Transformer Fine-Tuning (Strictly NO SST-2 Models!)
# ----------------------------------------------------------------------
class TextClassificationDataset(Dataset):
    def __init__(self, encodings: Dict[str, List[List[int]]], labels: List[int]) -> None:
        self.encodings = encodings
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = int(self.labels[idx])
        return item


def _predict_transformer(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_probs: List[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(**inputs).logits
            probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
            all_probs.append(probs)
    probs_arr = np.concatenate(all_probs, axis=0)
    preds_arr = np.argmax(probs_arr, axis=1)
    return preds_arr, probs_arr


def finetune_transformer(
    model_name: str,
    train_texts: List[str],
    train_labels: List[int],
    val_texts: List[str],
    val_labels: List[int],
    test_texts: List[str],
    test_labels: List[int],
    cfg: Dict[str, Any],
    device: torch.device,
    epochs_override: Optional[int] = None,
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
    """Fine-tune a pure pretrained Transformer from scratch classification head."""
    # Strict Guardrail #1: Prevent SST-2 contamination
    lower_name = model_name.lower()
    assert "sst" not in lower_name and "finetuned" not in lower_name, (
        f"GUARDRAIL VIOLATION: Cannot use SST-2 or pre-finetuned model '{model_name}'!"
    )

    seed = int(cfg["project"]["seed"])
    set_seed(seed)

    dl_cfg = cfg["deep_learning"]
    max_len = int(dl_cfg["max_length"])
    epochs = int(epochs_override) if epochs_override is not None else int(dl_cfg["epochs"])
    lr = float(dl_cfg["learning_rate"])
    wd = float(dl_cfg["weight_decay"])

    is_deberta = "deberta" in lower_name
    is_roberta = "roberta" in lower_name
    if device.type == "cuda":
        gpu_name = torch.cuda.get_device_name(0).upper()
        has_tensor_cores = not ("GTX" in gpu_name)
        if is_deberta:
            # DeBERTa-v3 on 4GB VRAM: fp32 + gradient checkpointing avoids OOM & NaN overflow
            batch_size = 8
            grad_accum = 4
            use_amp = False
        elif is_roberta:
            # RoBERTa-base (12 layers) fits 4GB VRAM safely at bs=16 x accum=2 in fp32
            batch_size = 16
            grad_accum = 2
            use_amp = bool(dl_cfg.get("fp16", False)) and has_tensor_cores
        else:
            batch_size = int(dl_cfg.get("batch_size", 32))
            grad_accum = int(dl_cfg.get("grad_accum_steps", 1))
            use_amp = bool(dl_cfg.get("fp16", False)) and has_tensor_cores
    else:
        batch_size = 8
        grad_accum = 2
        use_amp = False

    print(
        f"\n[Transformer] Loading '{model_name}' | device={device} | "
        f"bs={batch_size}x{grad_accum} | epochs={epochs} | fp16={use_amp}"
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    train_enc = tokenizer(train_texts, truncation=True, max_length=max_len)
    val_enc = tokenizer(val_texts, truncation=True, max_length=max_len)
    test_enc = tokenizer(test_texts, truncation=True, max_length=max_len)
    collator = DataCollatorWithPadding(tokenizer=tokenizer, pad_to_multiple_of=8 if use_amp else None)

    train_loader = DataLoader(
        TextClassificationDataset(train_enc, train_labels),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collator,
    )
    eval_bs = max(batch_size * 2, 32)
    val_loader = DataLoader(
        TextClassificationDataset(val_enc, val_labels),
        batch_size=eval_bs,
        shuffle=False,
        collate_fn=collator,
    )
    test_loader = DataLoader(
        TextClassificationDataset(test_enc, test_labels),
        batch_size=eval_bs,
        shuffle=False,
        collate_fn=collator,
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=2, dtype=torch.float32
    )
    model = model.float()
    if is_deberta and device.type == "cuda":
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.to(device)
    n_params = count_torch_params(model)

    # AdamW with weight decay excluded from bias and LayerNorm
    no_decay = ["bias", "LayerNorm.weight", "LayerNorm.bias"]
    grouped_params = [
        {
            "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
            "weight_decay": wd,
        },
        {
            "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    optimizer = torch.optim.AdamW(grouped_params, lr=lr)
    total_steps = max(1, (len(train_loader) // grad_accum + 1) * epochs)
    warmup_steps = int(0.1 * total_steps)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    best_val_f1 = -1.0
    best_state_cpu: Optional[Dict[str, torch.Tensor]] = None

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        running_loss = 0.0

        for step, batch in enumerate(train_loader, start=1):
            inputs = {k: v.to(device) for k, v in batch.items()}
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                outputs = model(**inputs)
                loss = outputs.loss / grad_accum

            scaler.scale(loss).backward()
            running_loss += float(outputs.loss.item())

            if step % grad_accum == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()

        val_preds_ep, val_probs_ep = _predict_transformer(model, val_loader, device, use_amp)
        val_m_ep = compute_metrics(val_labels, val_preds_ep, val_probs_ep)
        avg_loss = running_loss / max(1, len(train_loader))
        print(
            f"  Epoch {ep}/{epochs} | train_loss={avg_loss:.4f} | "
            f"val_acc={val_m_ep['accuracy']:.4f} | val_f1={val_m_ep['macro_f1']:.4f} | "
            f"val_loss={val_m_ep['log_loss']:.4f}"
        )

        if val_m_ep["macro_f1"] > best_val_f1:
            best_val_f1 = val_m_ep["macro_f1"]
            best_state_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    train_time = time.perf_counter() - t0

    # Restore best validation checkpoint
    if best_state_cpu is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state_cpu.items()})

    val_preds, val_probs = _predict_transformer(model, val_loader, device, use_amp)

    # Measure inference latency on test set
    if device.type == "cuda":
        torch.cuda.synchronize()
    t_inf0 = time.perf_counter()
    test_preds, test_probs = _predict_transformer(model, test_loader, device, use_amp)
    if device.type == "cuda":
        torch.cuda.synchronize()
    infer_ms = (time.perf_counter() - t_inf0) * 1000.0 / max(1, len(test_labels))

    val_m = compute_metrics(val_labels, val_preds, val_probs)
    test_m = compute_metrics(test_labels, test_preds, test_probs)
    print(
        f"  => [{model_name}] Test Acc={test_m['accuracy']:.4f}, F1={test_m['macro_f1']:.4f}, "
        f"AUC={test_m['roc_auc']:.4f}, LogLoss={test_m['log_loss']:.4f} | "
        f"params={n_params:,} | train={train_time:.1f}s | infer={infer_ms:.3f} ms/ex"
    )

    # Release GPU memory cleanly
    del model, optimizer, scheduler, scaler, best_state_cpu
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    row = {
        "phase": "Phase3_Deep",
        "model_name": model_name,
        "category": "Transformer",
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
        "n_params_or_features": n_params,
        "train_time_sec": round(train_time, 2),
        "infer_ms_per_sample": round(infer_ms, 4),
        "notes": f"Pure pretrained weights; epochs={epochs}, lr={lr}, max_len={max_len}",
    }
    return row, val_probs, test_probs


def _slugify(name: str) -> str:
    return name.lower().replace("/", "_").replace("-", "_")


def run_deep_models() -> None:
    cfg = load_config()
    seed = int(cfg["project"]["seed"])
    set_seed(seed)
    device = get_device()

    train_df, val_df, test_df = load_rotten_tomatoes_data(cfg)
    rows: List[Dict[str, Any]] = []

    # 1. TextMLP Nonlinearity Ablation (Bonus H) — reuse if already computed
    dirs = ensure_dirs(cfg)
    ablation_csv = dirs["results"] / "ablation_nonlinearity.csv"
    summary_csv = dirs["results"] / "metrics_summary.csv"
    existing_summary = pd.read_csv(summary_csv) if summary_csv.exists() else pd.DataFrame()
    has_mlp_summary = (
        not existing_summary.empty
        and "phase" in existing_summary.columns
        and (existing_summary["phase"] == "Phase3_Ablation").any()
    )
    if ablation_csv.exists() and has_mlp_summary:
        print("\n[Phase 3 - Bonus H] Reusing existing TextMLP Nonlinearity Ablation results.")
    else:
        mlp_rows = run_nonlinearity_ablation(train_df, val_df, test_df, cfg, device)
        rows.extend(mlp_rows)
        upsert_metrics_rows(mlp_rows, cfg)

    # 2. Pretrained Foundation Models (Transformers)
    models_to_run = list(cfg["deep_learning"]["models"])
    if device.type == "cpu":
        print("[Hardware Guardrail] CPU detected -> limiting Transformers to distilbert-base-uncased.")
        models_to_run = ["distilbert-base-uncased"]

    transformer_outputs: Dict[str, Dict[str, Any]] = {}
    for m_name in models_to_run:
        slug = _slugify(m_name)
        cached_val = load_predictions(slug, "val", cfg)
        cached_test = load_predictions(slug, "test", cfg)
        cached_row_df = (
            existing_summary[
                (existing_summary["phase"] == "Phase3_Deep") & (existing_summary["model_name"] == m_name)
            ]
            if not existing_summary.empty
            else pd.DataFrame()
        )
        if cached_val is not None and cached_test is not None and not cached_row_df.empty:
            row = cached_row_df.iloc[0].to_dict()
            print(f"\n[Transformer] Reusing cached results for '{m_name}' (Test Acc={row['test_acc']:.4f})")
            transformer_outputs[m_name] = {
                "row": row,
                "val_prob_pos": cached_val["prob_pos"].values,
                "test_prob_pos": cached_test["prob_pos"].values,
            }
            continue

        row, val_probs, test_probs = finetune_transformer(
            model_name=m_name,
            train_texts=train_df["text"].tolist(),
            train_labels=train_df["label"].tolist(),
            val_texts=val_df["text"].tolist(),
            val_labels=val_df["label"].tolist(),
            test_texts=test_df["text"].tolist(),
            test_labels=test_df["label"].tolist(),
            cfg=cfg,
            device=device,
        )
        rows.append(row)
        upsert_metrics_rows([row], cfg)
        save_predictions(
            slug, "val", val_df["text"], val_df["label"], np.argmax(val_probs, axis=1), val_probs, cfg
        )
        save_predictions(
            slug, "test", test_df["text"], test_df["label"], np.argmax(test_probs, axis=1), test_probs, cfg
        )
        transformer_outputs[m_name] = {
            "row": row,
            "val_prob_pos": val_probs[:, 1],
            "test_prob_pos": test_probs[:, 1],
        }

    # 3. Hybrid & Multi-Model Soft-Voting Ensembles (tuned STRICTLY on validation set)
    print("\n[Phase 3 - Ensemble] Running Hybrid & Multi-Model Soft-Voting Ensembles...")
    trad_val = load_predictions("best_traditional", "val", cfg)
    trad_test = load_predictions("best_traditional", "test", cfg)
    y_val = val_df["label"].values
    y_test = test_df["label"].values

    # Identify best single transformer by validation Macro-F1
    best_tr_name = max(transformer_outputs, key=lambda k: transformer_outputs[k]["row"]["val_f1"])
    best_tr = transformer_outputs[best_tr_name]

    if trad_val is not None and trad_test is not None:
        p_tr_val = best_tr["val_prob_pos"]
        p_tr_test = best_tr["test_prob_pos"]
        p_fe_val = trad_val["prob_pos"].values
        p_fe_test = trad_test["prob_pos"].values

        # Grid search weight w in [0.5, 0.95] on validation set (optimize val accuracy, break ties by log-loss)
        best_w = 0.85
        best_score = (-1.0, float("inf"))
        for w in np.linspace(0.50, 0.95, 19):
            blend_val = w * p_tr_val + (1.0 - w) * p_fe_val
            m_val = compute_metrics(y_val, (blend_val >= 0.5).astype(int), blend_val)
            score = (m_val["accuracy"], -m_val["log_loss"])
            if score > best_score:
                best_score = score
                best_w = float(w)

        blend_val_prob = best_w * p_tr_val + (1.0 - best_w) * p_fe_val
        blend_test_prob = best_w * p_tr_test + (1.0 - best_w) * p_fe_test
        val_m = compute_metrics(y_val, (blend_val_prob >= 0.5).astype(int), blend_val_prob)
        test_m = compute_metrics(y_test, (blend_test_prob >= 0.5).astype(int), blend_test_prob)

        hybrid_name = f"Hybrid Ensemble ({best_tr_name} + Best TF-IDF)"
        print(
            f"  [{hybrid_name}] w_tr={best_w:.2f} | Val Acc={val_m['accuracy']:.4f} | "
            f"Test Acc={test_m['accuracy']:.4f}, F1={test_m['macro_f1']:.4f}, AUC={test_m['roc_auc']:.4f}"
        )
        save_predictions(
            "hybrid_best_transformer_tfidf",
            "test",
            test_df["text"],
            y_test,
            (blend_test_prob >= 0.5).astype(int),
            blend_test_prob,
            cfg,
        )
        rows.append(
            {
                "phase": "Phase3_Ensemble",
                "model_name": hybrid_name,
                "category": "Ensemble",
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
                "n_params_or_features": best_tr["row"]["n_params_or_features"],
                "train_time_sec": best_tr["row"]["train_time_sec"],
                "infer_ms_per_sample": best_tr["row"]["infer_ms_per_sample"],
                "notes": f"Soft voting w_transformer={best_w:.2f}, w_tfidf={1-best_w:.2f} (tuned on val)",
            }
        )

    # Multi-Transformer Soft Voting Ensemble (if >= 2 transformers trained)
    if len(transformer_outputs) >= 2:
        val_stack = np.vstack([v["val_prob_pos"] for v in transformer_outputs.values()])
        test_stack = np.vstack([v["test_prob_pos"] for v in transformer_outputs.values()])
        ens_val_prob = val_stack.mean(axis=0)
        ens_test_prob = test_stack.mean(axis=0)

        val_m = compute_metrics(y_val, (ens_val_prob >= 0.5).astype(int), ens_val_prob)
        test_m = compute_metrics(y_test, (ens_test_prob >= 0.5).astype(int), ens_test_prob)
        total_params = sum(v["row"]["n_params_or_features"] for v in transformer_outputs.values())
        total_time = sum(v["row"]["train_time_sec"] for v in transformer_outputs.values())
        total_infer = sum(v["row"]["infer_ms_per_sample"] for v in transformer_outputs.values())

        ens_name = "Ensemble: All Transformers (Soft Voting)"
        print(
            f"  [{ens_name}] Val Acc={val_m['accuracy']:.4f} | "
            f"Test Acc={test_m['accuracy']:.4f}, F1={test_m['macro_f1']:.4f}, AUC={test_m['roc_auc']:.4f}"
        )
        save_predictions(
            "ensemble_all_transformers",
            "test",
            test_df["text"],
            y_test,
            (ens_test_prob >= 0.5).astype(int),
            ens_test_prob,
            cfg,
        )
        rows.append(
            {
                "phase": "Phase3_Ensemble",
                "model_name": ens_name,
                "category": "Ensemble",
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
                "n_params_or_features": int(total_params),
                "train_time_sec": round(float(total_time), 2),
                "infer_ms_per_sample": round(float(total_infer), 4),
                "notes": f"Equal-weight soft voting across {list(transformer_outputs.keys())}",
            }
        )

    upsert_metrics_rows(rows, cfg)


if __name__ == "__main__":
    run_deep_models()
