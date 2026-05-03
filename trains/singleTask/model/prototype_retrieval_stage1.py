import torch
import torch.nn as nn
import torch.nn.functional as F


class PrototypeRetrievalStage1(nn.Module):
    def __init__(self, bank_classes, protos_per_class, sim_bank_mix_scale=1.0):
        super().__init__()
        self.bank_classes = int(bank_classes)
        self.protos_per_class = int(protos_per_class)
        self.sim_bank_mix_scale = float(sim_bank_mix_scale)

    @staticmethod
    def _class_max(sim_mat, C, M):
        B = sim_mat.size(0)
        return sim_mat.view(B, C, M).max(dim=2).values

    @staticmethod
    def _class_of_idx(idx, M):
        return idx // M

    @staticmethod
    def _flatten(z):
        return z.flatten(1)

    def forward(
        self,
        role,
        keep_modes,
        memory_bank_l,
        memory_bank_a,
        memory_bank_v,
        h_l,
        h_a,
        h_v,
        sim_l_final,
        sim_a_final,
        sim_v_final,
    ):
        role = (role or "complete").lower()
        keep = (keep_modes or "TAV").upper()
        has_T = "T" in keep
        has_A = "A" in keep
        has_V = "V" in keep

        if role == "complete":
            bank_l_in, bank_a_in, bank_v_in = h_l, h_a, h_v
        else:
            bank_l_in = h_l if has_T else (sim_l_final if sim_l_final is not None else torch.zeros_like(h_l))
            bank_a_in = h_a if has_A else (sim_a_final if sim_a_final is not None else torch.zeros_like(h_a))
            bank_v_in = h_v if has_V else (sim_v_final if sim_v_final is not None else torch.zeros_like(h_v))

        x_l_flat = self._flatten(bank_l_in)
        x_a_flat = self._flatten(bank_a_in)
        x_v_flat = self._flatten(bank_v_in)

        sim_l = F.cosine_similarity(x_l_flat.unsqueeze(1), memory_bank_l.unsqueeze(0), dim=2)
        sim_a = F.cosine_similarity(x_a_flat.unsqueeze(1), memory_bank_a.unsqueeze(0), dim=2)
        sim_v = F.cosine_similarity(x_v_flat.unsqueeze(1), memory_bank_v.unsqueeze(0), dim=2)

        w_l, idx_l = sim_l.max(dim=1)
        w_a, idx_a = sim_a.max(dim=1)
        w_v, idx_v = sim_v.max(dim=1)

        memory_selected_l = memory_bank_l.index_select(0, idx_l)
        memory_selected_a = memory_bank_a.index_select(0, idx_a)
        memory_selected_v = memory_bank_v.index_select(0, idx_v)

        is_missing = (role == "missing")
        is_sim_l = is_missing and (not has_T)
        is_sim_a = is_missing and (not has_A)
        is_sim_v = is_missing and (not has_V)

        def _mix(x_flat, mem_sel, w, is_sim):
            if is_sim:
                return x_flat
            scale = self.sim_bank_mix_scale
            return w.unsqueeze(1) * x_flat + scale * (1 - w.unsqueeze(1)) * mem_sel

        mixed_l = _mix(x_l_flat, memory_selected_l, w_l, is_sim_l)
        mixed_a = _mix(x_a_flat, memory_selected_a, w_a, is_sim_a)
        mixed_v = _mix(x_v_flat, memory_selected_v, w_v, is_sim_v)

        class_sim_l = self._class_max(sim_l, self.bank_classes, self.protos_per_class)
        class_sim_a = self._class_max(sim_a, self.bank_classes, self.protos_per_class)
        class_sim_v = self._class_max(sim_v, self.bank_classes, self.protos_per_class)
        cls_l = self._class_of_idx(idx_l, self.protos_per_class)

        return {
            "z_l": bank_l_in,
            "z_a": bank_a_in,
            "z_v": bank_v_in,

            "x_l_flat": x_l_flat,
            "x_a_flat": x_a_flat,
            "x_v_flat": x_v_flat,

            "mixed_l": mixed_l,
            "mixed_a": mixed_a,
            "mixed_v": mixed_v,

            "sim_l": sim_l,
            "sim_a": sim_a,
            "sim_v": sim_v,

            "class_sim_l": class_sim_l,
            "class_sim_a": class_sim_a,
            "class_sim_v": class_sim_v,

            "idx_l": idx_l,
            "idx_a": idx_a,
            "idx_v": idx_v,

            "w_l": w_l,
            "w_a": w_a,
            "w_v": w_v,

            "cls_l": cls_l,

            "has_T": has_T,
            "has_A": has_A,
            "has_V": has_V,

            "is_sim_l": is_sim_l,
            "is_sim_a": is_sim_a,
            "is_sim_v": is_sim_v,
        }
