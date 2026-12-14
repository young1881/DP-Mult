"""Explicit frozen-embedding release adapters for supplementary NLP runs."""

import torch
from torch import nn

from dpmult.obfuscators import FlatDPMultAdaptObfuscator

from .experimental_textcnn import ReleasedTextCNN


def project_embedding_sphere(x, radius):
    """Project one entire padded sequence per row, with a fixed pole for zero rows."""
    flat = x.flatten(1)
    norms = flat.norm(dim=1, keepdim=True)
    projected = flat * (radius / norms.clamp_min(1e-12))
    pole = torch.zeros_like(flat[:1])
    pole[:, 0] = radius
    return torch.where(norms <= 1e-12, pole, projected).reshape_as(x)


class EvaluationCachedFlatDPMultAdapt(FlatDPMultAdaptObfuscator):
    """Reuse CSR only while values are unchanged; training uses the original path."""

    def train(self, mode=True):
        if mode:
            self._eval_csr = None
        return super().train(mode)

    def forward(self, x):
        if self.training:
            return super().forward(x)
        key = (self._delta_values._version, x.device, x.dtype)
        if getattr(self, "_eval_key", None) != key or getattr(self, "_eval_csr", None) is None:
            delta = self._get_delta().to(device=x.device, dtype=x.dtype)
            self._eval_csr = delta.t().coalesce().to_sparse_csr()
            self._eval_key = key
        flat = x.reshape(x.shape[0], -1)
        return (flat + torch.sparse.mm(self._eval_csr, flat.t()).t()).reshape_as(x)


class ReleasedClassifier(nn.Module):
    """All heads consume a perturbation of the complete frozen embedding output."""

    def __init__(self, model_path, family, num_classes, seed=0):
        super().__init__()
        from transformers import AutoModel

        torch.manual_seed(seed)
        native = AutoModel.from_pretrained(model_path, local_files_only=True)
        self.family = family
        self.embeddings = native.embeddings
        for parameter in self.embeddings.parameters():
            parameter.requires_grad_(False)
        self.hidden_size = native.config.hidden_size
        self.dropout = nn.Dropout(0.1)
        if family == "textcnn":
            self.encoder = ReleasedTextCNN(self.hidden_size, num_classes)
        else:
            self.encoder = native.transformer if family == "distilbert" else native.encoder
            self.pooler = native.pooler if family == "bert" else None
            self.classifier = nn.Linear(self.hidden_size, num_classes)
        self.obfuscator = None
        self.radius = 1.0

    def frozen_embedding(self, input_ids):
        with torch.no_grad():
            return self.embeddings(input_ids)

    def prepare_embedding(self, x):
        return project_embedding_sphere(x, self.radius)

    def forward(self, input_ids, attention_mask):
        x = self.prepare_embedding(self.frozen_embedding(input_ids))
        y = self.obfuscator(x)
        if self.family == "textcnn":
            return self.encoder(y, attention_mask)
        if self.family == "distilbert":
            hidden = self.encoder(
                x=y,
                attn_mask=attention_mask,
                head_mask=[None] * len(self.encoder.layer),
                return_dict=False,
            )[0]
            pooled = hidden[:, 0]
        else:
            mask = (1.0 - attention_mask[:, None, None, :].to(y.dtype)) * torch.finfo(y.dtype).min
            hidden = self.encoder(y, attention_mask=mask, return_dict=False)[0]
            pooled = self.pooler(hidden) if self.pooler is not None else hidden[:, 0]
        return self.classifier(self.dropout(pooled))
