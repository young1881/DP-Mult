"""Text classifier backends for the eight paper language settings.

Supported tasks (Section 6.1 and Appendix B):

    ag_tiny12    AG News, 12x128 frozen BERT-Tiny window  (p = 1,536), BERT-Tiny encoder
    ag_mini12    AG News, 12x256 frozen BERT-Mini window  (p = 3,072), BERT-Mini encoder
    ag_cnn12     AG News, 12x128 frozen BERT-Tiny window  (p = 1,536), TextCNN (widths 3,4,5)
    ag_dan       AG News, full-document BERT-base average (p =   768), 2x256 DAN
    imdb_tiny24  IMDb,    24x128 frozen BERT-Tiny window  (p = 3,072), BERT-Tiny encoder
    imdb_mini24  IMDb,    24x256 frozen BERT-Mini window  (p = 6,144), BERT-Mini encoder
    imdb_cnn24   IMDb,    24x128 frozen BERT-Tiny window  (p = 3,072), TextCNN (widths 3,4,5)
    imdb_dan     IMDb,    full-document BERT-base average (p =   768), 2x256 DAN

Each backend receives a unit-sphere release y and rescales coordinates to unit
root mean square (multiplied by sqrt(p)) before the downstream network layers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class TextTaskSpec:
    name: str
    dataset: str  # "ag_news" | "imdb"
    frontend: str  # "window" | "full_doc"
    architecture: str  # "tiny" | "mini" | "textcnn" | "dan"
    embedding_model: str  # Hugging Face model ID for frozen enclave embeddings
    seq_len: int  # T (12, 24, or 1 for DAN)
    hidden_dim: int  # d (128, 256, or 768)
    num_classes: int  # 4 for AG News, 2 for IMDb
    default_lr: float  # 2e-5 for Transformers, 1e-3 for TextCNN & DAN

    @property
    def archive_name(self) -> str:
        return {
            "ag_tiny12": "ag12",
            "ag_cnn12": "cnn",
            "ag_mini12": "mini",
            "ag_dan": "agfull",
            "imdb_tiny24": "imdb24",
            "imdb_mini24": "imdbmini24",
            "imdb_cnn24": "imdbcnn24",
            "imdb_dan": "imdbfull",
        }[self.name]

    @property
    def split_name(self) -> str:
        if self.frontend == "window":
            return "ag12" if self.dataset == "ag_news" else "imdb24"
        return self.archive_name

    @property
    def revision(self) -> str:
        if self.architecture == "mini":
            return "387825ce42dbb39b87911cdf8e383ee3b25184f8"
        if self.architecture == "dan":
            return "86b5e0934494bd15c9632b12f734a8a67f723594"
        return "30b0a37ccaaa32f332884b96992754e246e48c5f"

    @property
    def input_dim(self) -> int:
        return self.seq_len * self.hidden_dim


TEXT_TASKS: dict[str, TextTaskSpec] = {
    "ag_tiny12": TextTaskSpec(
        name="ag_tiny12",
        dataset="ag_news",
        frontend="window",
        architecture="tiny",
        embedding_model="google/bert_uncased_L-2_H-128_A-2",
        seq_len=12,
        hidden_dim=128,
        num_classes=4,
        default_lr=2e-5,
    ),
    "ag_mini12": TextTaskSpec(
        name="ag_mini12",
        dataset="ag_news",
        frontend="window",
        architecture="mini",
        embedding_model="google/bert_uncased_L-4_H-256_A-4",
        seq_len=12,
        hidden_dim=256,
        num_classes=4,
        default_lr=2e-5,
    ),
    "ag_cnn12": TextTaskSpec(
        name="ag_cnn12",
        dataset="ag_news",
        frontend="window",
        architecture="textcnn",
        embedding_model="google/bert_uncased_L-2_H-128_A-2",
        seq_len=12,
        hidden_dim=128,
        num_classes=4,
        default_lr=1e-3,
    ),
    "ag_dan": TextTaskSpec(
        name="ag_dan",
        dataset="ag_news",
        frontend="full_doc",
        architecture="dan",
        embedding_model="google-bert/bert-base-uncased",
        seq_len=1,
        hidden_dim=768,
        num_classes=4,
        default_lr=1e-3,
    ),
    "imdb_tiny24": TextTaskSpec(
        name="imdb_tiny24",
        dataset="imdb",
        frontend="window",
        architecture="tiny",
        embedding_model="google/bert_uncased_L-2_H-128_A-2",
        seq_len=24,
        hidden_dim=128,
        num_classes=2,
        default_lr=2e-5,
    ),
    "imdb_mini24": TextTaskSpec(
        name="imdb_mini24",
        dataset="imdb",
        frontend="window",
        architecture="mini",
        embedding_model="google/bert_uncased_L-4_H-256_A-4",
        seq_len=24,
        hidden_dim=256,
        num_classes=2,
        default_lr=2e-5,
    ),
    "imdb_cnn24": TextTaskSpec(
        name="imdb_cnn24",
        dataset="imdb",
        frontend="window",
        architecture="textcnn",
        embedding_model="google/bert_uncased_L-2_H-128_A-2",
        seq_len=24,
        hidden_dim=128,
        num_classes=2,
        default_lr=1e-3,
    ),
    "imdb_dan": TextTaskSpec(
        name="imdb_dan",
        dataset="imdb",
        frontend="full_doc",
        architecture="dan",
        embedding_model="google-bert/bert-base-uncased",
        seq_len=1,
        hidden_dim=768,
        num_classes=2,
        default_lr=1e-3,
    ),
}


def get_text_task(name: str) -> TextTaskSpec:
    key = name.strip().lower().replace("-", "_")
    if key not in TEXT_TASKS:
        supported = ", ".join(sorted(TEXT_TASKS))
        raise ValueError(f"Unsupported text task '{name}'. Supported: {supported}")
    return TEXT_TASKS[key]


class TextClassifierBackend(nn.Module):
    """GPU-side classifier consuming flat ``(B, T * d)`` releases."""

    def __init__(
        self,
        spec: TextTaskSpec,
        encoder: Optional[nn.Module] = None,
    ):
        super().__init__()
        self.spec = spec
        self.seq_len = spec.seq_len
        self.hidden_dim = spec.hidden_dim
        self.architecture = spec.architecture

        if self.architecture in ("tiny", "mini"):
            if encoder is None:
                raise ValueError("Transformer backends require a pretrained BERT encoder module.")
            self.encoder = encoder
            self.dropout = nn.Dropout(0.1)
            self.head = nn.Linear(self.hidden_dim, spec.num_classes)
        elif self.architecture == "textcnn":
            self.conv = nn.ModuleList(
                nn.Conv1d(self.hidden_dim, 100, kernel_size=k) for k in (3, 4, 5)
            )
            self.dropout = nn.Dropout(0.5)
            self.head = nn.Linear(300, spec.num_classes)
        elif self.architecture == "dan":
            self.head = nn.Sequential(
                nn.Linear(self.hidden_dim, 256),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(256, 256),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(256, spec.num_classes),
            )
        else:
            raise ValueError(f"Unknown text architecture: {self.architecture}")

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        y = y * math.sqrt(self.seq_len * self.hidden_dim)
        if self.architecture in ("tiny", "mini"):
            hidden = self.encoder(
                y.reshape(-1, self.seq_len, self.hidden_dim),
                attention_mask=None,
                return_dict=False,
            )[0]
            return self.head(self.dropout(hidden.mean(dim=1)))
        if self.architecture == "textcnn":
            z = y.reshape(-1, self.seq_len, self.hidden_dim).transpose(1, 2)
            features = torch.cat([F.relu(conv(z)).amax(dim=2) for conv in self.conv], dim=1)
            return self.head(self.dropout(features))
        return self.head(y)


def build_text_backend(
    spec: TextTaskSpec,
    *,
    pretrained: bool = True,
    local_files_only: bool = False,
) -> TextClassifierBackend:
    """Instantiate the GPU-side text classifier backend for ``spec``."""
    encoder: Optional[nn.Module] = None
    if spec.architecture in ("tiny", "mini"):
        from transformers import BertConfig, BertModel

        if pretrained:
            bert = BertModel.from_pretrained(
                spec.embedding_model, revision=spec.revision, local_files_only=local_files_only
            )
        else:
            cfg = BertConfig(
                hidden_size=spec.hidden_dim,
                num_hidden_layers=2 if spec.architecture == "tiny" else 4,
                num_attention_heads=2 if spec.architecture == "tiny" else 4,
                intermediate_size=spec.hidden_dim * 4,
            )
            bert = BertModel(cfg)
        encoder = bert.encoder
    return TextClassifierBackend(spec=spec, encoder=encoder)
