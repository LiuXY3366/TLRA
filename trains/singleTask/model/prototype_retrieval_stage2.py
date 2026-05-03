import torch
import torch.nn as nn


class PrototypeRetrievalStage2(nn.Module):
    def __init__(self, protos_per_class, tau=0.5, lam_min=0.5, lam_max=0.9, conf_thresh=0.3):
        super().__init__()
        self.M = int(protos_per_class)
        self.tau = float(tau)
        self.lam_min = float(lam_min)
        self.lam_max = float(lam_max)
        self.conf_thresh = float(conf_thresh)

    def forward(self, class_sim_l, class_sim_a, class_sim_v, sim_a, sim_v, x_a_flat, x_v_flat, mixed_a, mixed_v, memory_bank_a, memory_bank_v):
        device = mixed_v.device
        mask_v = torch.zeros(mixed_v.size(0), dtype=torch.bool, device=device)
        mask_a = torch.zeros_like(mask_v)
        conf = torch.zeros(mixed_v.size(0), device=device)

        proto_v_target = None
        proto_a_target = None
        idx_v_target = None
        idx_a_target = None

        if class_sim_l.size(1) >= 2:
            top2 = torch.topk(class_sim_l, k=2, dim=1).values
            gap = (top2[:, 0] - top2[:, 1]).clamp(min=0)
        else:
            gap = class_sim_l.max(dim=1).values
        conf = torch.sigmoid(gap / self.tau)

        cls_t = class_sim_l.argmax(dim=1)
        cls_a = class_sim_a.argmax(dim=1)
        cls_v = class_sim_v.argmax(dim=1)

        majority_cls = cls_t.clone()
        mask_av_major = (cls_a == cls_v) & (cls_a != cls_t)
        majority_cls[mask_av_major] = cls_a[mask_av_major]

        th = self.conf_thresh
        mask_v = cls_v.ne(majority_cls) & (conf > th)
        mask_a = cls_a.ne(majority_cls) & (conf > th)

        base = majority_cls * self.M
        all_idx = [(base + m).unsqueeze(1) for m in range(self.M)]
        target_idx_stack = torch.cat(all_idx, dim=1)

        sim_v_targets = sim_v.gather(1, target_idx_stack)
        best_m_v = sim_v_targets.argmax(dim=1)
        idx_v_target = base + best_m_v

        sim_a_targets = sim_a.gather(1, target_idx_stack)
        best_m_a = sim_a_targets.argmax(dim=1)
        idx_a_target = base + best_m_a

        proto_v_target = memory_bank_v.index_select(0, idx_v_target)
        proto_a_target = memory_bank_a.index_select(0, idx_a_target)

        lam = self.lam_min + (self.lam_max - self.lam_min) * conf
        lam = lam.clamp(self.lam_min, self.lam_max)
        lam_col = lam.unsqueeze(1)

        mixed_v2 = torch.where(
            mask_v.unsqueeze(1),
            lam_col * proto_v_target.detach() + (1 - lam_col) * x_v_flat,
            mixed_v,
        )
        mixed_a2 = torch.where(
            mask_a.unsqueeze(1),
            lam_col * proto_a_target.detach() + (1 - lam_col) * x_a_flat,
            mixed_a,
        )

        return mixed_a2, mixed_v2, {
            "phase2": True,
            "mask_v": mask_v,
            "mask_a": mask_a,
            "conf": conf,
            "idx_v_target": idx_v_target,
            "idx_a_target": idx_a_target,
        }
