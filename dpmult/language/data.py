"""Language dataset: SST-2 from the GLUE benchmark.

Loaded from its official Hugging Face source on first use. The GLUE test split
is unlabelled, so -- as is standard for this benchmark -- the validation split
(872 sentences) is used for evaluation and the reported accuracies are
validation accuracies.

Sequences are padded and truncated to a fixed `max_seq_length` (64 in the
paper), which fixes the released dimension at p = max_seq_length * 768.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset


@dataclass(frozen=True)
class LanguageSpec:
    name: str
    num_classes: int
    hidden_size: int = 768

    def input_dim(self, max_seq_length: int) -> int:
        """Released dimension p: the flattened token block."""
        return int(max_seq_length) * self.hidden_size


LANGUAGE_SPECS: dict[str, LanguageSpec] = {
    "sst2": LanguageSpec("sst2", num_classes=2),
}

# (sentence key, HF path, HF subset, evaluation split)
_TASK_CONFIG = {
    "sst2": ("sentence", "nyu-mll/glue", "sst2", "validation"),
}


def _normalize_dataset_name(name: str) -> str:
    compact = name.strip().lower().replace("-", "").replace("_", "")
    if compact not in LANGUAGE_SPECS:
        supported = ", ".join(sorted(LANGUAGE_SPECS))
        raise ValueError(f"Unsupported language dataset '{name}'. Supported: {supported}")
    return compact


def get_language_spec(name: str) -> LanguageSpec:
    return LANGUAGE_SPECS[_normalize_dataset_name(name)]


class TokenizedDataset(Dataset):
    """Wraps pre-tokenized input_ids / attention_mask / labels tensors."""

    def __init__(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor,
    ):
        self.input_ids = input_ids
        self.attention_mask = attention_mask
        self.labels = labels

    def __len__(self) -> int:
        return self.input_ids.size(0)

    def __getitem__(self, idx: int) -> dict:
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "labels": self.labels[idx],
        }


def create_language_datasets(
    dataset: str,
    model_name: str = "bert-base-uncased",
    max_seq_length: int = 64,
    cache_dir: str | Path | None = None,
) -> tuple[TokenizedDataset, TokenizedDataset, LanguageSpec]:
    try:
        from datasets import load_dataset as hf_load_dataset
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise ImportError(
            "transformers and datasets are required for the language task. "
            "Install with: pip install transformers datasets"
        ) from exc

    dataset_key = _normalize_dataset_name(dataset)
    spec = LANGUAGE_SPECS[dataset_key]
    sentence_key, hf_path, hf_subset, eval_split = _TASK_CONFIG[dataset_key]

    tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=cache_dir)
    raw_datasets = hf_load_dataset(
        hf_path, hf_subset, revision="bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c", cache_dir=cache_dir
    )

    def tokenize_fn(examples):
        return tokenizer(
            examples[sentence_key],
            padding="max_length",
            max_length=max_seq_length,
            truncation=True,
        )

    tokenized = raw_datasets.map(tokenize_fn, batched=True, desc="Tokenizing")

    def to_tensor_dataset(split_data) -> TokenizedDataset:
        return TokenizedDataset(
            input_ids=torch.tensor(split_data["input_ids"], dtype=torch.long),
            attention_mask=torch.tensor(split_data["attention_mask"], dtype=torch.long),
            labels=torch.tensor(split_data["label"], dtype=torch.long),
        )

    return (
        to_tensor_dataset(tokenized["train"]),
        to_tensor_dataset(tokenized[eval_split]),
        spec,
    )


def create_language_dataloaders(
    dataset: str,
    model_name: str = "bert-base-uncased",
    max_seq_length: int = 64,
    batch_size: int = 32,
    eval_batch_size: int | None = None,
    num_workers: int = 2,
    pin_memory: bool = True,
    cache_dir: str | Path | None = None,
) -> tuple[DataLoader, DataLoader, LanguageSpec]:
    train_set, eval_set, spec = create_language_datasets(
        dataset=dataset,
        model_name=model_name,
        max_seq_length=max_seq_length,
        cache_dir=cache_dir,
    )
    eval_bs = eval_batch_size if eval_batch_size is not None else batch_size
    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    eval_loader = DataLoader(
        eval_set,
        batch_size=eval_bs,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, eval_loader, spec
