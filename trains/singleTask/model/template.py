import torch
import torch.nn as nn
import torch.nn.functional as F


class TemplateBank(nn.Module):
    def __init__(self, num_templates, channels, seq_len, d_key=64):
        super().__init__()
        self.K = num_templates
        self.C = channels
        self.T = seq_len

        self.templates = nn.Parameter(F.normalize(torch.randn(self.K, self.C, self.T), dim=1))
        self.keys = nn.Parameter(torch.randn(self.K, d_key))

        self.q_ln = nn.LayerNorm(channels)
        self.q_mlp = nn.Sequential(
            nn.Linear(channels, d_key),
            nn.ReLU(inplace=True),
            nn.Linear(d_key, d_key),
        )

        self.g_ln = nn.LayerNorm(channels * 2)
        self.g_mlp = nn.Sequential(
            nn.Linear(channels * 2, channels),
            nn.ReLU(inplace=True),
            nn.Linear(channels, channels),
            nn.Sigmoid(),
        )

    def forward(self, q):
        B, C, T = q.shape
        if T != self.T:
            q = F.interpolate(q, size=self.T, mode="linear", align_corners=False)

        z = self.q_ln(q.transpose(1, 2)).mean(dim=1)
        query = self.q_mlp(z)

        logits = torch.matmul(query, self.keys.t())
        weight = F.softmax(logits, dim=1)

        context = torch.einsum("bk,kct->bct", weight, self.templates)

        zq = q.mean(dim=2)
        zc = context.mean(dim=2)
        zg = torch.cat([zq, zc], dim=1).contiguous()
        zg = self.g_ln(zg)
        alpha = self.g_mlp(zg).unsqueeze(-1)

        h_tilde = alpha * q + (1 - alpha) * context
        return h_tilde, weight
