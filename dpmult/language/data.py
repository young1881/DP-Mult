"""Deterministic, no-padding text front ends for AG News and IMDb.

Matches Section 6.1 and Appendix B of the paper:
- Window front end (Tiny-12, Mini-12, CNN-12, Tiny-24, Mini-24, CNN-24): tokenize without special
  tokens, drop records shorter than T tokens or containing forbidden IDs
  {0, 100, 101, 102, 103}, deduplicate training windows, remove training windows
  that match any test window or have conflicting labels, reserve 4,096 public
  windows, then hold out 10% of the remaining eligible training records for
  validation, concatenate the frozen BERT embeddings of the first T tokens, and
  project each vector onto the sphere of radius s = 1.
- Full-document front end (DAN): average frozen BERT-base word embeddings across
  all non-forbidden tokens, project onto the sphere of radius s = 1, hold out
  10% of training records for validation, and evaluate on the official test set.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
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

    public_x: torch.Tensor | None = None
    unpaired_x: torch.Tensor | None = None
    paired_x: torch.Tensor | None = None


def paper_indices(spec: TextTaskSpec) -> dict[str, np.ndarray]:
    """Zero-based row indices into the official splits, in the original experiment order."""
    path = Path(__file__).with_name("splits") / f"{spec.split_name}.npz"
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def verify_dataset_order(dataset, train_texts, train_labels, test_texts, test_labels):
    expected = {
        "ag_news": "250e02e282edd72b0e4392b3403cce299e49332ff0e093a91033d3284ad6d0a7",
        "imdb": "1ded882df31624f74a9b8aea2293d79b55f3d4a90f6d48d245b5e5340a8dfcf0",
    }
    digest = hashlib.sha256()
    for texts, labels in ((train_texts, train_labels), (test_texts, test_labels)):
        for text, label in zip(texts, labels, strict=True):
            digest.update(bytes([int(label)]) + text.encode() + b"\0")
    if digest.hexdigest() != expected[dataset]:
        raise ValueError(f"{dataset} contents or row order differ from the paper splits")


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
    recovery: bool = False,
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

    verify_dataset_order(spec.dataset, train_texts, train_labels, test_texts, test_labels)
    idx = paper_indices(spec)
    tokenizer = AutoTokenizer.from_pretrained(
        spec.embedding_model,
        revision=spec.revision,
        use_fast=True,
        local_files_only=local_files_only,
    )
    bert = BertModel.from_pretrained(
        spec.embedding_model, revision=spec.revision, local_files_only=local_files_only
    ).eval()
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
        if recovery:
            if spec.name != "ag_tiny12":
                raise ValueError("Recovery requires AG News Tiny-12")
            idx["test"] = idx["risk"]
        for matrix, keys in ((tr_pref, ("train", "val", "public")), (te_pref, ("test",))):
            for key in keys:
                if key in idx and np.isin(matrix[idx[key]], FORBIDDEN_TOKEN_IDS).any():
                    raise ValueError(f"Unexpected forbidden token in {key} windows")
        tr_ids = torch.from_numpy(tr_pref[idx["train"]])
        va_ids = torch.from_numpy(tr_pref[idx["val"]])
        te_ids = torch.from_numpy(te_pref[idx["test"]])

        train_x = encode_window_features(tr_ids, bert.embeddings, radius=radius, device=device)
        val_x = encode_window_features(va_ids, bert.embeddings, radius=radius, device=device)
        test_x = encode_window_features(te_ids, bert.embeddings, radius=radius, device=device)
        extra = {}
        if recovery:
            positions = np.full(len(tr_pref), -1, dtype=np.int64)
            positions[idx["train"]] = np.arange(len(train_x))
            extra["public_x"] = encode_window_features(
                torch.from_numpy(tr_pref[idx["public"]]),
                bert.embeddings,
                radius=radius,
                device=device,
            )
            for key in ("unpaired", "paired"):
                subset = positions[idx[key]]
                if (subset < 0).any():
                    raise ValueError(f"Invalid recovery subset: {key}")
                extra[key + "_x"] = train_x[subset]
        return PreparedTextSplits(
            **extra,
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

    val_idx, train_idx = idx["val"], idx["train"]

    return PreparedTextSplits(
        train_x=all_train_x[train_idx],
        train_y=torch.from_numpy(train_labels[train_idx]).long(),
        val_x=all_train_x[val_idx],
        val_y=torch.from_numpy(train_labels[val_idx]).long(),
        test_x=test_x,
        test_y=torch.from_numpy(test_labels).long(),
    )
