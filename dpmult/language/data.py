"""Deterministic, no-padding text front ends for AG News and IMDb.

Matches Section 6.1 and Appendix B of the paper:
- Window front end (Tiny-12, Mini-12, CNN-12, Tiny-24): tokenize without special
  tokens, drop records shorter than T tokens or containing forbidden IDs
  {0, 100, 101, 102, 103}, deduplicate training windows, remove training windows
  that match any test window, hold out 10% of eligible training records for
  validation, concatenate the frozen BERT embeddings of the first T tokens, and
  project each vector onto the sphere of radius s = 1.
- Full-document front end (DAN): average frozen BERT-base word embeddings across
  all non-forbidden tokens, project onto the sphere of radius s = 1, hold out
  10% of training records for validation, and evaluate on the official test set.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn

from dpmult.attacks.recovery import FORBIDDEN_TOKEN_IDS
from dpmult.language.models import TextTaskSpec
from dpmult.utils import project_rows_l2

HF_DATASET_MAP = {
    "ag_news": "fancyzhx/ag_news",
    "imdb": "stanfordnlp/imdb",
}


@dataclass
class PreparedTextSplits:
    train_x: torch.Tensor
    train_y: torch.Tensor
    val_x: torch.Tensor
    val_y: torch.Tensor
    test_x: torch.Tensor
    test_y: torch.Tensor
    train_ids: torch.Tensor | None = None
    test_ids: torch.Tensor | None = None


def filter_and_deduplicate_windows(
    train_prefixes: np.ndarray,
    train_labels: np.ndarray,
    test_prefixes: np.ndarray,
    test_labels: np.ndarray,
    *,
    val_ratio: float = 0.1,
    split_seed: int = 42,
    forbidden_ids: Sequence[int] = FORBIDDEN_TOKEN_IDS,
) -> dict[str, np.ndarray]:
    """Apply the no-padding window eligibility, deduplication, and split rules.

    Parameters
    ----------
    train_prefixes, test_prefixes : ndarray of shape (N, T)
        Token ID prefixes (0 marks missing positions when a document has < T tokens).
    """
    forbidden = set(int(x) for x in forbidden_ids)

    def _valid_mask(arr: np.ndarray) -> np.ndarray:
        return ~np.isin(arr, list(forbidden)).any(axis=1)

    test_valid_idx = np.flatnonzero(_valid_mask(test_prefixes))
    test_keys = {test_prefixes[i].tobytes() for i in test_valid_idx}

    seen_train: set[bytes] = set()
    kept_train: list[int] = []
    for idx in np.flatnonzero(_valid_mask(train_prefixes)):
        key = train_prefixes[idx].tobytes()
        if key in test_keys or key in seen_train:
            continue
        seen_train.add(key)
        kept_train.append(int(idx))

    rng = np.random.default_rng(split_seed)
    perm = rng.permutation(np.asarray(kept_train, dtype=np.int64))
    n_val = max(1, int(round(len(perm) * val_ratio)))
    val_idx = perm[:n_val]
    train_idx = perm[n_val:]

    # Unique test windows (used for exact 12-token reconstruction evaluation).
    seen_risk: set[bytes] = set()
    risk_idx: list[int] = []
    for idx in test_valid_idx:
        key = test_prefixes[idx].tobytes()
        if key not in seen_risk:
            seen_risk.add(key)
            risk_idx.append(int(idx))

    return {
        "train": train_idx,
        "val": val_idx,
        "test": test_valid_idx.astype(np.int64),
        "risk": np.asarray(risk_idx, dtype=np.int64),
    }


@torch.inference_mode()
def encode_window_features(
    token_prefixes: torch.Tensor,
    embeddings: nn.Module,
    *,
    radius: float = 1.0,
    batch_size: int = 512,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Concatenate frozen BERT embeddings for ``(N, T)`` token IDs and project onto radius ``s``."""
    embeddings = embeddings.to(device).eval()
    chunks: list[torch.Tensor] = []
    for start in range(0, len(token_prefixes), batch_size):
        ids = token_prefixes[start : start + batch_size].long().to(device)
        flat = embeddings(input_ids=ids).flatten(1)
        chunks.append(project_rows_l2(flat, radius=radius).cpu())
    return torch.cat(chunks, dim=0)


@torch.inference_mode()
def encode_full_document_features(
    token_id_lists: Sequence[Sequence[int]],
    word_embeddings: torch.Tensor,
    *,
    radius: float = 1.0,
    forbidden_ids: Sequence[int] = FORBIDDEN_TOKEN_IDS,
) -> torch.Tensor:
    """Average frozen word embeddings over non-forbidden tokens and project onto radius ``s``."""
    forbidden = set(int(x) for x in forbidden_ids)
    weight = word_embeddings.detach().cpu().float()
    dim = weight.shape[1]
    vectors = torch.zeros((len(token_id_lists), dim), dtype=torch.float32)
    for row_idx, seq in enumerate(token_id_lists):
        kept = [tid for tid in seq if tid not in forbidden]
        if kept:
            vectors[row_idx] = weight[kept].mean(dim=0)
    return project_rows_l2(vectors, radius=radius)


def prepare_text_splits(
    spec: TextTaskSpec,
    *,
    val_ratio: float = 0.1,
    split_seed: int = 42,
    radius: float = 1.0,
    device: torch.device | str = "cpu",
    local_files_only: bool = False,
) -> PreparedTextSplits:
    """Load AG News or IMDb from Hugging Face and build deterministic sphere-projected splits."""
    from datasets import load_dataset
    from transformers import AutoTokenizer, BertModel

    hf_name = HF_DATASET_MAP[spec.dataset]
    raw = load_dataset(hf_name)
    train_texts = list(raw["train"]["text"])
    train_labels = np.asarray(raw["train"]["label"], dtype=np.int64)
    test_texts = list(raw["test"]["text"])
    test_labels = np.asarray(raw["test"]["label"], dtype=np.int64)

    tokenizer = AutoTokenizer.from_pretrained(
        spec.embedding_model, use_fast=True, local_files_only=local_files_only
    )
    bert = BertModel.from_pretrained(spec.embedding_model, local_files_only=local_files_only).eval()
    for p in bert.parameters():
        p.requires_grad_(False)

    if spec.frontend == "window":
        seq_len = spec.seq_len

        def _prefixes(texts: list[str]) -> np.ndarray:
            arr = np.zeros((len(texts), seq_len), dtype=np.int32)
            for start in range(0, len(texts), 512):
                enc = tokenizer(
                    texts[start : start + 512],
                    add_special_tokens=False,
                    truncation=True,
                    max_length=seq_len,
                )["input_ids"]
                for offset, ids in enumerate(enc):
                    arr[start + offset, : len(ids)] = ids
            return arr

        tr_pref = _prefixes(train_texts)
        te_pref = _prefixes(test_texts)
        idx = filter_and_deduplicate_windows(
            tr_pref, train_labels, te_pref, test_labels, val_ratio=val_ratio, split_seed=split_seed
        )
        tr_ids = torch.from_numpy(tr_pref[idx["train"]])
        va_ids = torch.from_numpy(tr_pref[idx["val"]])
        te_ids = torch.from_numpy(te_pref[idx["test"]])

        train_x = encode_window_features(tr_ids, bert.embeddings, radius=radius, device=device)
        val_x = encode_window_features(va_ids, bert.embeddings, radius=radius, device=device)
        test_x = encode_window_features(te_ids, bert.embeddings, radius=radius, device=device)
        return PreparedTextSplits(
            train_x=train_x,
            train_y=torch.from_numpy(train_labels[idx["train"]]).long(),
            val_x=val_x,
            val_y=torch.from_numpy(train_labels[idx["val"]]).long(),
            test_x=test_x,
            test_y=torch.from_numpy(test_labels[idx["test"]]).long(),
            train_ids=tr_ids,
            test_ids=te_ids,
        )

    # Full-document averaging front end (DAN).
    def _all_ids(texts: list[str]) -> list[list[int]]:
        out: list[list[int]] = []
        for start in range(0, len(texts), 512):
            out.extend(
                tokenizer(texts[start : start + 512], add_special_tokens=False, truncation=False)[
                    "input_ids"
                ]
            )
        return out

    tr_seqs = _all_ids(train_texts)
    te_seqs = _all_ids(test_texts)
    word_weight = bert.embeddings.word_embeddings.weight
    all_train_x = encode_full_document_features(tr_seqs, word_weight, radius=radius)
    test_x = encode_full_document_features(te_seqs, word_weight, radius=radius)

    rng = np.random.default_rng(split_seed)
    perm = rng.permutation(len(train_labels))
    n_val = max(1, int(round(len(perm) * val_ratio)))
    val_idx, train_idx = perm[:n_val], perm[n_val:]

    return PreparedTextSplits(
        train_x=all_train_x[train_idx],
        train_y=torch.from_numpy(train_labels[train_idx]).long(),
        val_x=all_train_x[val_idx],
        val_y=torch.from_numpy(train_labels[val_idx]).long(),
        test_x=test_x,
        test_y=torch.from_numpy(test_labels).long(),
    )
