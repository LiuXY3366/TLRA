import torch
import torch.nn as nn
import torch.nn.functional as F

from .complete_modality_encoder import CompleteModalityEncoder
from .query_modality_encoder import QueryModalityEncoder
from .template import TemplateBank
from .prototype_retrieval_stage1 import PrototypeRetrievalStage1
from .prototype_retrieval_stage2 import PrototypeRetrievalStage2


class TLRA(nn.Module):
    def __init__(self, args, num_classes=3, momentum=0.9, out_dim=None, task_type: str = "regression"):
        super().__init__()
        self.args = args
        self.task_type = (task_type or "regression").lower()
        self.momentum = float(momentum)
        self.phase2 = False

        self.bank_classes = int(getattr(args, "memory_bank_classes", 3))
        self.protos_per_class = int(getattr(args, "protos_per_class", 3))
        self.bank_k = self.bank_classes * self.protos_per_class

        self.phase2_tau = float(getattr(args, "phase2_tau", 0.5))
        self.phase2_lambda_min = float(getattr(args, "phase2_lambda_min", 0.5))
        self.phase2_lambda_max = float(getattr(args, "phase2_lambda_max", 0.9))
        self.phase2_conf_thresh = float(getattr(args, "phase2_conf_thresh", 0.3))
        self.momentum_phase2 = float(getattr(args, "momentum_phase2", 0.5))

        if hasattr(args, "dst_feature_dim_nheads"):
            dst_feature_dims, maybe_heads = args.dst_feature_dim_nheads
            cand_heads = int(getattr(args, "nheads", maybe_heads))
        else:
            dst_feature_dims = int(getattr(args, "dst_feature_dims", 64))
            cand_heads = int(getattr(args, "nheads", 4))

        if args.dataset_name == "mosi":
            if args.need_data_aligned:
                self.len_l, self.len_v, self.len_a = 50, 50, 50
            else:
                self.len_l, self.len_v, self.len_a = 50, 500, 375
        elif args.dataset_name == "mosei":
            if args.need_data_aligned:
                self.len_l, self.len_v, self.len_a = 50, 50, 50
            else:
                self.len_l, self.len_v, self.len_a = 50, 500, 500
        else:
            self.len_l, self.len_v, self.len_a = 50, 50, 50

        self.orig_d_l, self.orig_d_a, self.orig_d_v = args.feature_dims
        self.d_l = self.d_a = self.d_v = int(dst_feature_dims)

        def _fit_heads(dim: int, prefer: int) -> int:
            prefer = max(1, min(prefer, dim))
            if dim % prefer == 0:
                return prefer
            for h in range(prefer - 1, 0, -1):
                if dim % h == 0:
                    return h
            return 1

        self.nheads = _fit_heads(self.d_l, cand_heads)

        self.output_dropout = float(getattr(args, "output_dropout", 0.1))
        model_dropout = float(getattr(args, "model_dropout", 0.1))
        self.sim_bank_mix_scale = float(getattr(args, "sim_bank_mix_scale", 1.0))

        self.encoder_complete = CompleteModalityEncoder(
            args=args,
            d_l=self.d_l, d_a=self.d_a, d_v=self.d_v,
            nheads=self.nheads,
            model_dropout=model_dropout,
        )

        self.encoder_query = QueryModalityEncoder(
            d_l=self.d_l, d_a=self.d_a, d_v=self.d_v,
            len_l=self.len_l, len_a=self.len_a, len_v=self.len_v,
            nheads=self.nheads,
            model_dropout=model_dropout,
        )

        K = int(getattr(args, "template_k", self.bank_k))
        d_key = int(getattr(args, "template_d_key", 64))
        self.temp_l = TemplateBank(num_templates=K, channels=self.d_l, seq_len=self.len_l, d_key=d_key)
        self.temp_a = TemplateBank(num_templates=K, channels=self.d_a, seq_len=self.len_a, d_key=d_key)
        self.temp_v = TemplateBank(num_templates=K, channels=self.d_v, seq_len=self.len_v, d_key=d_key)

        self.feature_dim_l = self.d_l * self.len_l
        self.feature_dim_v = self.d_v * self.len_v
        self.feature_dim_a = self.d_a * self.len_a

        self.register_buffer("memory_bank_l", F.normalize(torch.randn(self.bank_k, self.feature_dim_l), dim=1))
        self.register_buffer("memory_bank_v", F.normalize(torch.randn(self.bank_k, self.feature_dim_v), dim=1))
        self.register_buffer("memory_bank_a", F.normalize(torch.randn(self.bank_k, self.feature_dim_a), dim=1))

        self.stage1 = PrototypeRetrievalStage1(
            bank_classes=self.bank_classes,
            protos_per_class=self.protos_per_class,
            sim_bank_mix_scale=self.sim_bank_mix_scale,
        )

        self.stage2 = PrototypeRetrievalStage2(
            protos_per_class=self.protos_per_class,
            tau=self.phase2_tau,
            lam_min=self.phase2_lambda_min,
            lam_max=self.phase2_lambda_max,
            conf_thresh=self.phase2_conf_thresh,
        )

        self.proj1_l_high = nn.Linear(self.feature_dim_l, self.feature_dim_l)
        self.proj2_l_high = nn.Linear(self.feature_dim_l, self.feature_dim_l)
        self.out_layer_l_high = nn.Linear(self.feature_dim_l, 1)

        self.proj1_v_high = nn.Linear(self.feature_dim_v, self.feature_dim_v)
        self.proj2_v_high = nn.Linear(self.feature_dim_v, self.feature_dim_v)
        self.out_layer_v_high = nn.Linear(self.feature_dim_v, 1)

        self.proj1_a_high = nn.Linear(self.feature_dim_a, self.feature_dim_a)
        self.proj2_a_high = nn.Linear(self.feature_dim_a, self.feature_dim_a)
        self.out_layer_a_high = nn.Linear(self.feature_dim_a, 1)

        combined_dim = self.feature_dim_l + self.feature_dim_v + self.feature_dim_a
        self.fusion_shared = nn.Sequential(
            nn.Linear(combined_dim, 128),
            nn.ReLU(inplace=False),
            nn.Dropout(0.3),
        )
        self.head_reg = nn.Linear(128, 1)
        self.head_2 = nn.Linear(128, 2)
        self.head_5 = nn.Linear(128, 5)
        self.head_7 = nn.Linear(128, 7)

        self.align_c_l = nn.Linear(self.feature_dim_l, self.d_l)
        self.align_c_v = nn.Linear(self.feature_dim_v, self.d_v)
        self.align_c_a = nn.Linear(self.feature_dim_a, self.d_a)

        self.loss_logvars = nn.Parameter(torch.zeros(3))

    def forward(self, text, audio, video, role: str = "complete", keep_modes: str = "TAV", **kwargs):
        role = (role or "complete").lower()
        keep_modes = kwargs.get("missing_keep", keep_modes)

        enc = self.encoder_complete(text, audio, video, role=role, keep_modes=keep_modes)
        h_l, h_a, h_v = enc["h_l"], enc["h_a"], enc["h_v"]
        has_T, has_A, has_V = enc["has_T"], enc["has_A"], enc["has_V"]

        q = self.encoder_query(h_l, h_a, h_v, self.len_l, self.len_a, self.len_v)
        pre_l_fused = q["pre_l_fused"]
        pre_a_fused = q["pre_a_fused"]
        pre_v_fused = q["pre_v_fused"]

        sim_l_final, tpl_w_l = (self.temp_l(pre_l_fused) if pre_l_fused is not None else (None, None))
        sim_a_final, tpl_w_a = (self.temp_a(pre_a_fused) if pre_a_fused is not None else (None, None))
        sim_v_final, tpl_w_v = (self.temp_v(pre_v_fused) if pre_v_fused is not None else (None, None))

        s1 = self.stage1(
            role=role,
            keep_modes=keep_modes,
            memory_bank_l=self.memory_bank_l,
            memory_bank_a=self.memory_bank_a,
            memory_bank_v=self.memory_bank_v,
            h_l=h_l, h_a=h_a, h_v=h_v,
            sim_l_final=sim_l_final,
            sim_a_final=sim_a_final,
            sim_v_final=sim_v_final,
        )

        mixed_l = s1["mixed_l"]
        mixed_a = s1["mixed_a"]
        mixed_v = s1["mixed_v"]

        mask_v = torch.zeros(mixed_v.size(0), dtype=torch.bool, device=mixed_v.device)
        mask_a = torch.zeros_like(mask_v)
        conf = torch.zeros_like(s1["w_l"])
        idx_v_target = None
        idx_a_target = None

        if self.phase2:
            mixed_a, mixed_v, p2pack = self.stage2(
                class_sim_l=s1["class_sim_l"],
                class_sim_a=s1["class_sim_a"],
                class_sim_v=s1["class_sim_v"],
                sim_a=s1["sim_a"],
                sim_v=s1["sim_v"],
                x_a_flat=s1["x_a_flat"],
                x_v_flat=s1["x_v_flat"],
                mixed_a=mixed_a,
                mixed_v=mixed_v,
                memory_bank_a=self.memory_bank_a,
                memory_bank_v=self.memory_bank_v,
            )
            mask_v = p2pack["mask_v"]
            mask_a = p2pack["mask_a"]
            conf = p2pack["conf"]
            idx_v_target = p2pack["idx_v_target"]
            idx_a_target = p2pack["idx_a_target"]

        hs_proj_l_high = self.proj2_l_high(
            F.dropout(F.relu(self.proj1_l_high(mixed_l), inplace=False), p=self.output_dropout, training=self.training)
        )
        hs_proj_l_high = hs_proj_l_high + mixed_l
        logits_l_hetero = self.out_layer_l_high(hs_proj_l_high)

        hs_proj_v_high = self.proj2_v_high(
            F.dropout(F.relu(self.proj1_v_high(mixed_v), inplace=False), p=self.output_dropout, training=self.training)
        )
        hs_proj_v_high = hs_proj_v_high + mixed_v
        logits_v_hetero = self.out_layer_v_high(hs_proj_v_high)

        hs_proj_a_high = self.proj2_a_high(
            F.dropout(F.relu(self.proj1_a_high(mixed_a), inplace=False), p=self.output_dropout, training=self.training)
        )
        hs_proj_a_high = hs_proj_a_high + mixed_a
        logits_a_hetero = self.out_layer_a_high(hs_proj_a_high)

        fused_features = torch.cat([mixed_l, mixed_v, mixed_a], dim=1)
        shared = self.fusion_shared(fused_features)

        logit_reg = self.head_reg(shared)
        logit_2 = self.head_2(shared)
        logit_5 = self.head_5(shared)
        logit_7 = self.head_7(shared)

        c_l_sim = self.align_c_l(mixed_l)
        c_v_sim = self.align_c_v(mixed_v)
        c_a_sim = self.align_c_a(mixed_a)

        mb_update = {
            "idx_l": s1["idx_l"].detach(),
            "idx_v": s1["idx_v"].detach(),
            "idx_a": s1["idx_a"].detach(),
            "mixed_l": mixed_l.detach(),
            "mixed_v": mixed_v.detach(),
            "mixed_a": mixed_a.detach(),
            "x_v_flat": s1["x_v_flat"].detach(),
            "x_a_flat": s1["x_a_flat"].detach(),
            "phase2": bool(self.phase2),
            "mask_v": (mask_v.detach() if isinstance(mask_v, torch.Tensor) else mask_v),
            "mask_a": (mask_a.detach() if isinstance(mask_a, torch.Tensor) else mask_a),
            "conf": conf.detach(),
            "idx_v_target": (idx_v_target.detach() if idx_v_target is not None else None),
            "idx_a_target": (idx_a_target.detach() if idx_a_target is not None else None),
        }

        ret = {
            "h_l": h_l, "h_a": h_a, "h_v": h_v,

            "sim_l_final": sim_l_final,
            "sim_a_final": sim_a_final,
            "sim_v_final": sim_v_final,

            "tpl_w_l": tpl_w_l, "tpl_w_a": tpl_w_a, "tpl_w_v": tpl_w_v,
            "template_weights_l": tpl_w_l, "template_weights_a": tpl_w_a, "template_weights_v": tpl_w_v,

            "z_l": s1["z_l"], "z_a": s1["z_a"], "z_v": s1["z_v"],

            "mixed_l": mixed_l, "mixed_v": mixed_v, "mixed_a": mixed_a,
            "sim_l": s1["sim_l"], "sim_v": s1["sim_v"], "sim_a": s1["sim_a"],
            "class_sim_l": s1["class_sim_l"], "class_sim_v": s1["class_sim_v"], "class_sim_a": s1["class_sim_a"],
            "idx_l": s1["idx_l"], "idx_v": s1["idx_v"], "idx_a": s1["idx_a"],
            "w_l": s1["w_l"], "w_v": s1["w_v"], "w_a": s1["w_a"],
            "cls_l": s1["cls_l"],

            "output_logit": logit_reg,
            "fusion_logits": logit_reg,
            "logits_c": logit_reg,

            "logits_2": logit_2,
            "logits_5": logit_5,
            "logits_7": logit_7,

            "logits_l_hetero": logits_l_hetero,
            "logits_v_hetero": logits_v_hetero,
            "logits_a_hetero": logits_a_hetero,

            "c_l_sim": c_l_sim, "c_v_sim": c_v_sim, "c_a_sim": c_a_sim,

            "loss_logvars": self.loss_logvars,

            "mb_update": mb_update,
        }
        return ret

    @torch.no_grad()
    def update_memory(self, mb):
        idx_l = mb["idx_l"]
        idx_v = mb["idx_v"]
        idx_a = mb["idx_a"]
        mixed_l = mb["mixed_l"]
        mixed_v = mb["mixed_v"]
        mixed_a = mb["mixed_a"]
        x_v_flat = mb["x_v_flat"]
        x_a_flat = mb["x_a_flat"]
        phase2 = mb["phase2"]
        mask_v = mb["mask_v"]
        mask_a = mb["mask_a"]
        idx_v_target = mb.get("idx_v_target", None)
        idx_a_target = mb.get("idx_a_target", None)

        B = mixed_l.size(0)

        for i in range(B):
            k = int(idx_l[i].item())
            new_row = self.momentum * self.memory_bank_l[k] + (1 - self.momentum) * mixed_l[i]
            self.memory_bank_l[k] = F.normalize(new_row, dim=0)

        for i in range(B):
            if phase2 and bool(mask_v[i]) and (idx_v_target is not None):
                k = int(idx_v_target[i].item())
                new_row = self.momentum_phase2 * self.memory_bank_v[k] + (1 - self.momentum_phase2) * x_v_flat[i]
                self.memory_bank_v[k] = F.normalize(new_row, dim=0)
            else:
                k = int(idx_v[i].item())
                new_row = self.momentum * self.memory_bank_v[k] + (1 - self.momentum) * mixed_v[i]
                self.memory_bank_v[k] = F.normalize(new_row, dim=0)

        for i in range(B):
            if phase2 and bool(mask_a[i]) and (idx_a_target is not None):
                k = int(idx_a_target[i].item())
                new_row = self.momentum_phase2 * self.memory_bank_a[k] + (1 - self.momentum_phase2) * x_a_flat[i]
                self.memory_bank_a[k] = F.normalize(new_row, dim=0)
            else:
                k = int(idx_a[i].item())
                new_row = self.momentum * self.memory_bank_a[k] + (1 - self.momentum) * mixed_a[i]
                self.memory_bank_a[k] = F.normalize(new_row, dim=0)
