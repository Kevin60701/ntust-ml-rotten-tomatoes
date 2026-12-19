"""Phase 2 (Custom Implementation Credit): From-scratch TF-IDF & Multinomial Naive Bayes.

Implemented cleanly using NumPy and SciPy sparse matrices following the scikit-learn
BaseEstimator / TransformerMixin / ClassifierMixin API so they can be wrapped directly
inside sklearn.pipeline.Pipeline without data leakage.
"""

from __future__ import annotations

import re
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
from scipy import sparse
from scipy.special import logsumexp
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.utils import load_config, load_rotten_tomatoes_data, set_seed


class ScratchTfidfVectorizer(BaseEstimator, TransformerMixin):
    """From-scratch TF-IDF Vectorizer matching scikit-learn's smooth IDF + L2 norm formulation."""

    def __init__(
        self,
        ngram_range: Tuple[int, int] = (1, 1),
        min_df: int = 1,
        max_df: float = 1.0,
        sublinear_tf: bool = False,
        token_pattern: str = r"(?u)\b\w\w+\b",
        lowercase: bool = True,
    ) -> None:
        self.ngram_range = ngram_range
        self.min_df = min_df
        self.max_df = max_df
        self.sublinear_tf = sublinear_tf
        self.token_pattern = token_pattern
        self.lowercase = lowercase

    def _tokenize(self, text: str) -> List[str]:
        if self.lowercase:
            text = text.lower()
        tokens = self._token_re.findall(text)
        min_n, max_n = self.ngram_range
        if min_n == 1 and max_n == 1:
            return tokens
        ngrams: List[str] = []
        n_tokens = len(tokens)
        for n in range(min_n, max_n + 1):
            if n == 1:
                ngrams.extend(tokens)
            else:
                ngrams.extend(" ".join(tokens[i : i + n]) for i in range(n_tokens - n + 1))
        return ngrams

    def fit(self, raw_documents: Iterable[str], y: Optional[np.ndarray] = None) -> "ScratchTfidfVectorizer":
        docs = list(raw_documents)
        n_docs = len(docs)
        self._token_re = re.compile(self.token_pattern)

        doc_freq: Counter = Counter()
        for doc in docs:
            unique_terms = set(self._tokenize(doc))
            doc_freq.update(unique_terms)

        min_doc_count = self.min_df if isinstance(self.min_df, int) else int(self.min_df * n_docs)
        max_doc_count = (
            int(self.max_df * n_docs) if isinstance(self.max_df, float) else self.max_df
        )

        kept_terms = sorted(
            term for term, df in doc_freq.items() if min_doc_count <= df <= max_doc_count
        )
        self.vocabulary_: Dict[str, int] = {term: idx for idx, term in enumerate(kept_terms)}

        # Smooth IDF: log((1 + N) / (1 + df)) + 1  (exact match with sklearn smooth_idf=True)
        dfs = np.array([doc_freq[term] for term in kept_terms], dtype=np.float64)
        self.idf_: np.ndarray = np.log((1.0 + n_docs) / (1.0 + dfs)) + 1.0
        return self

    def transform(self, raw_documents: Iterable[str]) -> sparse.csr_matrix:
        docs = list(raw_documents)
        n_docs = len(docs)
        n_features = len(self.vocabulary_)

        rows: List[int] = []
        cols: List[int] = []
        vals: List[float] = []

        vocab = self.vocabulary_
        idf = self.idf_
        sublinear = self.sublinear_tf

        for row_idx, doc in enumerate(docs):
            counts = Counter(t for t in self._tokenize(doc) if t in vocab)
            if not counts:
                continue
            col_indices = [vocab[t] for t in counts]
            tfs = np.array(list(counts.values()), dtype=np.float64)
            if sublinear:
                tfs = 1.0 + np.log(tfs)
            weights = tfs * idf[col_indices]
            norm = np.linalg.norm(weights)
            if norm > 0.0:
                weights /= norm
            rows.extend([row_idx] * len(col_indices))
            cols.extend(col_indices)
            vals.extend(weights.tolist())

        return sparse.csr_matrix(
            (np.array(vals, dtype=np.float64), (rows, cols)),
            shape=(n_docs, n_features),
        )


class ScratchMultinomialNB(BaseEstimator, ClassifierMixin):
    """From-scratch Multinomial Naive Bayes with Laplace/Lidstone smoothing (alpha)."""

    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = alpha

    def fit(self, X: sparse.spmatrix | np.ndarray, y: Iterable[int]) -> "ScratchMultinomialNB":
        y_arr = np.asarray(y)
        self.classes_, y_indices = np.unique(y_arr, return_inverse=True)
        n_classes = len(self.classes_)
        n_samples, n_features = X.shape

        # Compute per-class document counts and feature sums
        class_count = np.bincount(y_indices, minlength=n_classes).astype(np.float64)
        self.class_count_ = class_count
        self.class_log_prior_ = np.log(class_count) - np.log(float(n_samples))

        # One-hot class indicator matrix (n_classes, n_samples) @ X -> (n_classes, n_features)
        Y_onehot = sparse.csr_matrix(
            (np.ones(n_samples, dtype=np.float64), (y_indices, np.arange(n_samples))),
            shape=(n_classes, n_samples),
        )
        feature_count = np.asarray((Y_onehot @ X).todense() if sparse.issparse(X) else (Y_onehot @ X), dtype=np.float64)
        self.feature_count_ = feature_count

        # Laplace / Lidstone smoothed log-likelihood:
        # log P(w_j | c) = log((count(c, j) + alpha) / (sum_k count(c, k) + alpha * V))
        smoothed_fc = feature_count + self.alpha
        smoothed_cc = smoothed_fc.sum(axis=1, keepdims=True)
        self.feature_log_prob_ = np.log(smoothed_fc) - np.log(smoothed_cc)
        return self

    def _joint_log_likelihood(self, X: sparse.spmatrix | np.ndarray) -> np.ndarray:
        jll = X @ self.feature_log_prob_.T
        if sparse.issparse(jll):
            jll = jll.toarray()
        return np.asarray(jll, dtype=np.float64) + self.class_log_prior_

    def predict_log_proba(self, X: sparse.spmatrix | np.ndarray) -> np.ndarray:
        jll = self._joint_log_likelihood(X)
        log_prob_x = logsumexp(jll, axis=1, keepdims=True)
        return jll - log_prob_x

    def predict_proba(self, X: sparse.spmatrix | np.ndarray) -> np.ndarray:
        return np.exp(self.predict_log_proba(X))

    def predict(self, X: sparse.spmatrix | np.ndarray) -> np.ndarray:
        jll = self._joint_log_likelihood(X)
        return self.classes_[np.argmax(jll, axis=1)]


def verify_scratch_vs_sklearn() -> Dict[str, float]:
    """Verify ScratchTfidfVectorizer + ScratchMultinomialNB parity with scikit-learn (<0.5% diff)."""
    cfg = load_config()
    set_seed(int(cfg["project"]["seed"]))
    train_df, _, test_df = load_rotten_tomatoes_data(cfg)

    pipe_scratch = Pipeline(
        [
            ("tfidf", ScratchTfidfVectorizer(ngram_range=(1, 1), min_df=1)),
            ("nb", ScratchMultinomialNB(alpha=1.0)),
        ]
    )
    pipe_sklearn = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 1), min_df=1)),
            ("nb", MultinomialNB(alpha=1.0)),
        ]
    )

    pipe_scratch.fit(train_df["text"], train_df["label"])
    pipe_sklearn.fit(train_df["text"], train_df["label"])

    pred_scratch = pipe_scratch.predict(test_df["text"])
    pred_sklearn = pipe_sklearn.predict(test_df["text"])
    prob_scratch = pipe_scratch.predict_proba(test_df["text"])[:, 1]
    prob_sklearn = pipe_sklearn.predict_proba(test_df["text"])[:, 1]

    acc_scratch = float(accuracy_score(test_df["label"], pred_scratch))
    acc_sklearn = float(accuracy_score(test_df["label"], pred_sklearn))
    acc_diff = abs(acc_scratch - acc_sklearn)
    max_prob_diff = float(np.max(np.abs(prob_scratch - prob_sklearn)))

    print("=== Custom Implementation Parity Check ===")
    print(f"  Scratch TF-IDF + Scratch MNB Test Acc: {acc_scratch:.6f}")
    print(f"  Sklearn TF-IDF + Sklearn MNB Test Acc: {acc_sklearn:.6f}")
    print(f"  Absolute Accuracy Diff:                {acc_diff:.6f} (Threshold < 0.005)")
    print(f"  Max Predicted Probability Diff:        {max_prob_diff:.2e}")
    assert acc_diff < 0.005, f"Parity check failed: acc_diff={acc_diff:.6f} >= 0.005"

    return {
        "acc_scratch": acc_scratch,
        "acc_sklearn": acc_sklearn,
        "acc_diff": acc_diff,
        "max_prob_diff": max_prob_diff,
    }


if __name__ == "__main__":
    verify_scratch_vs_sklearn()
