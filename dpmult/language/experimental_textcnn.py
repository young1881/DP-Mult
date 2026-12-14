"""Optional non-Transformer head consuming released (B,L,H) representations.

This is a preparation module, not registered in the original training CLI.
It uses the same frozen embedding/release interface as the existing BERT task.
"""

import torch
from torch import nn
from torch.nn import functional as F


class ReleasedTextCNN(nn.Module):
    def __init__(self, hidden_size=768, num_classes=2, channels=128, dropout=0.1):
        super().__init__()
        self.convs = nn.ModuleList([nn.Conv1d(hidden_size, channels, k) for k in (3, 4, 5)])
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(channels * 3, num_classes)

    def forward(self, hidden_states, attention_mask=None):
        if attention_mask is None:
            attention_mask = torch.ones(hidden_states.shape[:2], device=hidden_states.device)
        hidden_states = hidden_states * attention_mask.unsqueeze(-1).to(hidden_states.dtype)
        x = hidden_states.transpose(1, 2)
        if x.shape[-1] < 5:
            padding = 5 - x.shape[-1]
            x = F.pad(x, (0, padding))
            attention_mask = F.pad(attention_mask, (0, padding))
        pooled = []
        for conv in self.convs:
            features = F.relu(conv(x))
            valid = attention_mask.unfold(-1, conv.kernel_size[0], 1).bool().any(-1)
            masked = features.masked_fill(~valid.unsqueeze(1), torch.finfo(features.dtype).min)
            vector = masked.amax(-1)
            vector = torch.where(valid.any(-1, keepdim=True), vector, torch.zeros_like(vector))
            pooled.append(vector)
        return self.classifier(self.dropout(torch.cat(pooled, dim=1)))


if __name__ == "__main__":
    torch.set_num_threads(2)
    for classes in [2, 4]:
        model = ReleasedTextCNN(num_classes=classes)
        x = torch.randn(2, 64, 768, requires_grad=True)
        mask = torch.zeros(2, 64, dtype=torch.long)
        mask[0, :9] = 1
        mask[1, :22] = 1
        out = model(x, mask)
        assert out.shape == (2, classes) and torch.isfinite(out).all()
        out.sum().backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()
        assert x.grad[mask == 0].abs().max() == 0
    print("CPU shape/gradient/padding checks passed; no training run")
