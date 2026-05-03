import torch
import torch.nn as nn
import torch.nn.functional as F


class DepthwisePointwiseBlock(nn.Module):
    def __init__(self, channels, kernel_size=3, dilation=1, dropout=0.1):
        super().__init__()
        padding = (kernel_size - 1) // 2 * dilation
        self.dw = nn.Conv1d(
            channels, channels, kernel_size=kernel_size,
            padding=padding, dilation=dilation, groups=channels, bias=False
        )
        self.pw = nn.Conv1d(channels, channels, kernel_size=1, bias=False)
        self.drop = nn.Dropout(dropout)
        self.ln = nn.LayerNorm(channels)

    def forward(self, x):
        res = x
        y = self.dw(x)
        y = self.pw(y)
        y = self.drop(y)
        y = (res + y).transpose(1, 2)
        y = self.ln(y).transpose(1, 2)
        return y


class MHSA1DBlock(nn.Module):
    def __init__(self, channels, num_heads=4, dropout=0.1):
        super().__init__()
        self.mha = nn.MultiheadAttention(
            embed_dim=channels, num_heads=num_heads,
            batch_first=False, dropout=dropout
        )
        self.drop = nn.Dropout(dropout)
        self.ln = nn.LayerNorm(channels)

    def forward(self, x):
        res = x
        qkv = x.permute(2, 0, 1)
        attn, _ = self.mha(qkv, qkv, qkv, need_weights=False)
        attn = self.drop(attn)
        y = res.permute(2, 0, 1) + attn
        y = self.ln(y).permute(1, 2, 0)
        return y


class FFN1DBlock(nn.Module):
    def __init__(self, channels, dropout=0.1, expand_ratio=4):
        super().__init__()
        hidden = channels * expand_ratio
        self.fc1 = nn.Conv1d(channels, hidden, kernel_size=1, bias=False)
        self.fc2 = nn.Conv1d(hidden, channels, kernel_size=1, bias=False)
        self.drop = nn.Dropout(dropout)
        self.ln = nn.LayerNorm(channels)

    def forward(self, x):
        res = x
        y = self.fc1(x)
        y = F.gelu(y)
        y = self.fc2(y)
        y = self.drop(y)
        y = (res + y).transpose(1, 2)
        y = self.ln(y).transpose(1, 2)
        return y


class PivotNet(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        tcn_layers: int = 3,
        num_heads: int = 4,
        dropout: float = 0.1,
        tcn_kernel: int = 3,
        max_len: int = 4096,
        use_pos: bool = True,
    ):
        super().__init__()
        self.in_proj = nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False)
        self.pre_ln = nn.LayerNorm(out_channels)
        self.pre_act = nn.GELU()

        blocks = []
        for i in range(tcn_layers):
            dilation = 2 ** i
            blocks.append(
                DepthwisePointwiseBlock(
                    out_channels, kernel_size=tcn_kernel,
                    dilation=dilation, dropout=dropout
                )
            )
        self.tcn = nn.Sequential(*blocks)

        self.use_pos = bool(use_pos)
        if self.use_pos:
            from .query_modality_encoder import LearnablePos1D
            self.pos = LearnablePos1D(out_channels, max_len=max_len)
        else:
            self.pos = nn.Identity()

        self.mhsa = MHSA1DBlock(out_channels, num_heads=num_heads, dropout=dropout)
        self.ffn = FFN1DBlock(out_channels, dropout=dropout, expand_ratio=4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.in_proj(x)
        y = self.pre_ln(y.transpose(1, 2)).transpose(1, 2)
        y = self.pre_act(y)
        y = self.tcn(y)
        y = self.pos(y)
        y = self.mhsa(y)
        y = self.ffn(y)
        return y


class CompleteModalityEncoder(nn.Module):
    def __init__(self, args, d_l, d_a, d_v, nheads, model_dropout, max_len=4096):
        super().__init__()
        self.args = args

        self.use_bert = bool(getattr(args, "use_bert", False))
        self.text_model = None
        if self.use_bert:
            from ...subNets import BertTextEncoder
            self.text_model = BertTextEncoder(
                use_finetune=args.use_finetune,
                transformers=args.transformers,
                pretrained=args.pretrained,
            )

        self.text_dropout = float(getattr(args, "text_dropout", 0.1))

        self.orig_d_l, self.orig_d_a, self.orig_d_v = args.feature_dims
        self.d_l, self.d_a, self.d_v = d_l, d_a, d_v

        self.proj_l = nn.Conv1d(self.orig_d_l, self.d_l, kernel_size=1, padding=0, bias=False)
        self.proj_a = nn.Conv1d(self.orig_d_a, self.d_a, kernel_size=1, padding=0, bias=False)
        self.proj_v = nn.Conv1d(self.orig_d_v, self.d_v, kernel_size=1, padding=0, bias=False)

        tcn_layers_l = int(getattr(args, "tcn_layers_l", 2))
        tcn_layers_a = int(getattr(args, "tcn_layers_a", 3))
        tcn_layers_v = int(getattr(args, "tcn_layers_v", 3))

        self.pivot_l = PivotNet(self.d_l, self.d_l, tcn_layers=tcn_layers_l, num_heads=nheads, dropout=model_dropout, max_len=max_len)
        self.pivot_a = PivotNet(self.d_a, self.d_a, tcn_layers=tcn_layers_a, num_heads=nheads, dropout=model_dropout, max_len=max_len)
        self.pivot_v = PivotNet(self.d_v, self.d_v, tcn_layers=tcn_layers_v, num_heads=nheads, dropout=model_dropout, max_len=max_len)

    @staticmethod
    def _parse_keep(keep_modes: str):
        keep_modes = (keep_modes or "TAV").upper()
        has_T = "T" in keep_modes
        has_A = "A" in keep_modes
        has_V = "V" in keep_modes
        return has_T, has_A, has_V

    def _to_BCT_text(self, text):
        if text.dim() == 3 and text.size(2) == self.orig_d_l:
            x_l = text.transpose(1, 2)
        else:
            x_l = text.unsqueeze(1) if text.dim() == 2 else text
            if x_l.size(1) != self.orig_d_l:
                x_l = x_l.transpose(1, 2) if x_l.size(2) == self.orig_d_l else x_l
        x_l = F.dropout(x_l, p=self.text_dropout, training=self.training)
        return x_l

    def _to_BCT_av(self, audio, video):
        if audio.dim() == 2:
            audio = audio.unsqueeze(1)
        if video.dim() == 2:
            video = video.unsqueeze(1)

        x_a = audio.transpose(1, 2) if audio.size(1) != self.orig_d_a else audio
        x_v = video.transpose(1, 2) if video.size(1) != self.orig_d_v else video
        return x_a, x_v

    def forward(self, text, audio, video, role="complete", keep_modes="TAV"):
        role = (role or "complete").lower()
        if self.use_bert:
            text = self.text_model(text)

        x_l = self._to_BCT_text(text)
        x_a, x_v = self._to_BCT_av(audio, video)

        if role == "missing":
            has_T, has_A, has_V = self._parse_keep(keep_modes)
            if not has_T:
                x_l = torch.zeros_like(x_l)
            if not has_A:
                x_a = torch.zeros_like(x_a)
            if not has_V:
                x_v = torch.zeros_like(x_v)
        else:
            has_T, has_A, has_V = True, True, True

        p_l = self.proj_l(x_l)
        p_a = self.proj_a(x_a)
        p_v = self.proj_v(x_v)

        h_l = self.pivot_l(p_l)
        h_a = self.pivot_a(p_a)
        h_v = self.pivot_v(p_v)

        return {
            "h_l": h_l,
            "h_a": h_a,
            "h_v": h_v,
            "has_T": has_T,
            "has_A": has_A,
            "has_V": has_V,
        }
