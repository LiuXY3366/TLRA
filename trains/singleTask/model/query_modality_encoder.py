import torch
import torch.nn as nn
import torch.nn.functional as F

from .complete_modality_encoder import DepthwisePointwiseBlock, MHSA1DBlock, FFN1DBlock


class AntiAliasedResize1d(nn.Module):
    def __init__(self, channels: int, filt_size: int = 9):
        super().__init__()
        assert filt_size % 2 == 1
        window = torch.hann_window(filt_size)
        kernel = (window / window.sum()).view(1, 1, -1).repeat(channels, 1, 1)
        self.register_buffer("kernel", kernel)
        self.pad = filt_size // 2
        self.channels = channels

    def forward(self, x: torch.Tensor, target_len: int) -> torch.Tensor:
        B, C, T = x.shape
        if T == target_len:
            return x
        x = F.conv1d(x, self.kernel, padding=self.pad, groups=self.channels)
        x = F.interpolate(x, size=target_len, mode="linear", align_corners=False)
        return x


class LearnablePos1D(nn.Module):
    def __init__(self, d_model: int, max_len: int = 4096, init_std: float = 1e-2):
        super().__init__()
        self.pe = nn.Parameter(torch.randn(1, d_model, max_len) * init_std)
        self.max_len = max_len

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        T = x.size(-1)
        if T > self.max_len:
            pe = F.interpolate(self.pe, size=T, mode="linear", align_corners=False)
        else:
            pe = self.pe[..., :T]
        return x + pe


class FiLM(nn.Module):
    def __init__(self, cond_dim: int, d_model: int, hidden: int = None, zero_init: bool = True):
        super().__init__()
        hidden = hidden or (2 * d_model)
        self.mlp = nn.Sequential(
            nn.Linear(cond_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, 2 * d_model),
        )
        if zero_init:
            nn.init.zeros_(self.mlp[-1].weight)
            nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.mlp(cond).chunk(2, dim=-1)
        gamma = gamma.unsqueeze(-1)
        beta = beta.unsqueeze(-1)
        return x * (1.0 + gamma) + beta


class XMorph(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        out_len: int = None,
        num_heads: int = 4,
        dropout: float = 0.1,
        use_pos: bool = True,
        cond_dim: int = 0,
        out_uncertainty: bool = False,
        max_len: int = 4096,
    ):
        super().__init__()
        self.out_channels = out_channels
        self.out_len = out_len
        self.out_uncertainty = out_uncertainty

        self.in_proj = nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False)
        self.pre_ln = nn.LayerNorm(out_channels)
        self.pre_act = nn.GELU()

        self.aa_resize = AntiAliasedResize1d(out_channels)

        self.use_film = cond_dim > 0
        self.film = FiLM(cond_dim, out_channels) if self.use_film else None

        self.dw_pw = DepthwisePointwiseBlock(out_channels, kernel_size=3, dilation=1, dropout=dropout)
        self.pos = LearnablePos1D(out_channels, max_len=max_len) if use_pos else nn.Identity()
        self.mhsa = MHSA1DBlock(out_channels, num_heads=num_heads, dropout=dropout)
        self.ffn = FFN1DBlock(out_channels, dropout=dropout, expand_ratio=4)

        out_dim = (2 * out_channels) if out_uncertainty else out_channels
        self.out_proj = nn.Conv1d(out_channels, out_dim, kernel_size=1, bias=False)

    @torch.no_grad()
    def _maybe_resize(self, y: torch.Tensor, tgt_len: int) -> torch.Tensor:
        if tgt_len is None or tgt_len == y.size(-1):
            return y
        return self.aa_resize(y, tgt_len)

    def forward(self, x: torch.Tensor, target_len: int = None, cond: torch.Tensor = None):
        y = self.in_proj(x)
        y = self.pre_ln(y.transpose(1, 2)).transpose(1, 2)
        y = self.pre_act(y)

        tgt_len = target_len if target_len is not None else self.out_len
        y = self._maybe_resize(y, tgt_len)

        if self.use_film:
            assert cond is not None
            y = self.film(y, cond)

        y = self.dw_pw(y)
        y = self.pos(y)
        y = self.mhsa(y)
        y = self.ffn(y)

        out = self.out_proj(y)
        if self.out_uncertainty:
            mu, log_var = out.chunk(2, dim=1)
            return mu, log_var
        return out


class QueryModalityEncoder(nn.Module):
    def __init__(self, d_l, d_a, d_v, len_l, len_a, len_v, nheads, model_dropout):
        super().__init__()

        def qnet(in_c, out_c, out_len):
            return XMorph(in_c, out_c, out_len=out_len, num_heads=nheads, dropout=model_dropout)

        self.q_l2a = qnet(d_l, d_a, len_a)
        self.q_l2v = qnet(d_l, d_v, len_v)
        self.q_a2l = qnet(d_a, d_l, len_l)
        self.q_a2v = qnet(d_a, d_v, len_v)
        self.q_v2l = qnet(d_v, d_l, len_l)
        self.q_v2a = qnet(d_v, d_a, len_a)

    @staticmethod
    def energy_fuse(tensors):
        if len(tensors) == 0:
            return None, None
        if len(tensors) == 1:
            B = tensors[0].size(0)
            return tensors[0], torch.ones(B, 1, device=tensors[0].device)
        scores = torch.stack([t.pow(2).mean(dim=(1, 2)) for t in tensors], dim=1)
        ws = F.softmax(scores, dim=1)
        fused = 0.0
        for i, t in enumerate(tensors):
            fused = fused + ws[:, i].unsqueeze(1).unsqueeze(2) * t
        return fused, ws

    def forward(self, h_l, h_a, h_v, len_l, len_a, len_v):
        pre_l_list = []
        if torch.any(h_a.abs() != 0):
            pre_l_list.append(self.q_a2l(h_a, target_len=len_l))
        if torch.any(h_v.abs() != 0):
            pre_l_list.append(self.q_v2l(h_v, target_len=len_l))
        pre_l_fused, _wL = self.energy_fuse(pre_l_list) if len(pre_l_list) > 0 else (None, None)

        pre_a_list = []
        if torch.any(h_l.abs() != 0):
            pre_a_list.append(self.q_l2a(h_l, target_len=len_a))
        if torch.any(h_v.abs() != 0):
            pre_a_list.append(self.q_v2a(h_v, target_len=len_a))
        pre_a_fused, _wA = self.energy_fuse(pre_a_list) if len(pre_a_list) > 0 else (None, None)

        pre_v_list = []
        if torch.any(h_l.abs() != 0):
            pre_v_list.append(self.q_l2v(h_l, target_len=len_v))
        if torch.any(h_a.abs() != 0):
            pre_v_list.append(self.q_a2v(h_a, target_len=len_v))
        pre_v_fused, _wV = self.energy_fuse(pre_v_list) if len(pre_v_list) > 0 else (None, None)

        return {
            "pre_l_fused": pre_l_fused,
            "pre_a_fused": pre_a_fused,
            "pre_v_fused": pre_v_fused,
        }
