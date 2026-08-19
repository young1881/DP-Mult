"""BERT split at the embedding layer, mirroring the trust boundary.

    BertEmbeddingLayer   inside the enclave: the frozen embedding lookup that
                         produces the (seq_len x 768) token block. Frozen both
                         because the enclave does no backward pass and because
                         a trainable lookup would leak through its gradients.

    BertEncoderWithHead  on the untrusted GPU: the 12 encoder layers, the
                         pooler, and the classification head. Fully trainable,
                         and it only ever sees the released (noised) block.

The obfuscator sits between the two, so the encoder's input is exactly what the
untrusted side receives.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class BertEmbeddingLayer(nn.Module):
    """BERT's embedding layer only (word + position + token_type, LayerNorm, dropout).

    Always frozen: this stands for the enclave-side lookup.
    Output shape: (batch, seq_len, 768).
    """

    def __init__(
        self,
        model_name: str = "bert-base-uncased",
        cache_dir: str | None = None,
    ):
        super().__init__()
        try:
            from transformers import BertModel
        except ImportError as exc:
            raise ImportError(
                "transformers is required for the language task. "
                "Install with: pip install transformers"
            ) from exc

        bert = BertModel.from_pretrained(model_name, cache_dir=cache_dir)
        self.embeddings = bert.embeddings
        self.hidden_size: int = bert.config.hidden_size

        for param in self.embeddings.parameters():
            param.requires_grad = False

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        token_type_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.embeddings(
            input_ids=input_ids,
            token_type_ids=token_type_ids,
            position_ids=None,
        )


class BertEncoderWithHead(nn.Module):
    """BERT's 12 encoder layers + pooler + linear classifier.

    This is the untrusted side: it consumes the released token block and is
    trained normally. Input: (batch, seq_len, 768). Output: (batch, num_classes).
    """

    def __init__(
        self,
        model_name: str = "bert-base-uncased",
        num_classes: int = 2,
        dropout: float = 0.1,
        cache_dir: str | None = None,
    ):
        super().__init__()
        try:
            from transformers import BertModel
        except ImportError as exc:
            raise ImportError(
                "transformers is required for the language task. "
                "Install with: pip install transformers"
            ) from exc

        bert = BertModel.from_pretrained(model_name, cache_dir=cache_dir)
        self.encoder = bert.encoder
        self.pooler = bert.pooler
        self.hidden_size: int = bert.config.hidden_size

        self.dropout = nn.Dropout(p=dropout)
        self.classifier = nn.Linear(self.hidden_size, num_classes)

        for param in self.encoder.parameters():
            param.requires_grad = True
        for param in self.pooler.parameters():
            param.requires_grad = True

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if attention_mask is not None:
            # 0/1 padding mask -> additive (-inf / 0) mask of shape (B, 1, 1, L)
            extended_mask = attention_mask[:, None, None, :]
            extended_mask = (
                (1.0 - extended_mask.float()) * torch.finfo(hidden_states.dtype).min
            )
        else:
            extended_mask = None

        encoder_outputs = self.encoder(hidden_states, attention_mask=extended_mask)
        sequence_output = encoder_outputs[0]
        pooled_output = self.pooler(sequence_output)
        return self.classifier(self.dropout(pooled_output))


def split_encoder_params_for_optimizer(
    encoder: BertEncoderWithHead,
) -> dict[str, list[nn.Parameter]]:
    """Split the untrusted-side model into `backbone` and `head` groups.

    The pretrained encoder and pooler take the backbone learning rate; the
    freshly initialized classifier takes the head rate.
    """
    head_params = [p for p in encoder.classifier.parameters() if p.requires_grad]
    head_ids = {id(p) for p in head_params}
    backbone_params = [
        p for p in encoder.parameters() if p.requires_grad and id(p) not in head_ids
    ]
    return {"backbone": backbone_params, "head": head_params}
