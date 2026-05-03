import torch
import torch.nn as nn
import torch.nn.functional as F


class TLRALoss(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.regression = nn.L1Loss()

        cfg = self._mapping(getattr(args, "loss", {}))
        self.phase1_weights = self._weights(
            cfg.get("phase1_weights"),
            {"reg": 0.25, "hetero": 0.20, "multicls": 0.15, "alignKL": 0.80, "margin": 0.70},
        )
        self.phase2_weights = self._weights(
            cfg.get("phase2_weights"),
            {"reg": 1.0, "hetero": 0.02, "multicls": 0.20, "alignKL": 0.40, "margin": 1.20},
        )
        self.aux_weights = self._weights(
            cfg.get("aux_weights"),
            {"missing_task": 0.35, "t_sim": 1.0, "ts_sim": 1.0, "ts_aux": 0.5, "tpl_reg": 0.01},
        )

        self.tau_align = float(cfg.get("tau_align", getattr(args, "tau_align", 0.5)))
        self.phase2_margin = float(cfg.get("phase2_margin", getattr(args, "phase2_margin", 0.35)))

    @staticmethod
    def _mapping(value):
        if value is None:
            return {}
        if isinstance(value, dict):
            return value
        return vars(value)

    @classmethod
    def _weights(cls, value, defaults):
        data = defaults.copy()
        data.update(cls._mapping(value))
        return {key: float(val) for key, val in data.items()}

    @staticmethod
    def keep_to_targets(keep):
        missing = sorted(set("TAV") - set((keep or "TAV").upper()))
        return [{"T": "L", "A": "A", "V": "V"}[modality] for modality in missing]

    @staticmethod
    def apply_keep_mask(text, audio, vision, keep="TAV"):
        keep = (keep or "TAV").upper()
        return (
            text if "T" in keep else torch.zeros_like(text),
            audio if "A" in keep else torch.zeros_like(audio),
            vision if "V" in keep else torch.zeros_like(vision),
        )

    def forward(self, out_complete, out_missing, labels, keep, phase2=False):
        losses = self._components(out_complete, out_missing, labels, keep, phase2=phase2)
        weights = self.phase2_weights if phase2 else self.phase1_weights
        aux = self.aux_weights

        total = (
            weights["reg"] * losses["reg"]
            + aux["missing_task"] * losses["reg_m"]
            + weights["hetero"] * losses["hetero"]
            + weights["multicls"] * losses["multi"]
            + weights["alignKL"] * losses["alignKL"]
            + weights["margin"] * losses["margin"]
            + aux["t_sim"] * losses["t_sim"]
            + aux["ts_sim"] * losses["ts_sim"]
            + aux["ts_aux"] * losses["ts_aux"]
            + aux["tpl_reg"] * losses["tpl"]
        )
        losses["loss"] = total
        return losses

    def _components(self, out_complete, out_missing, labels, keep, phase2=False):
        zero = labels.new_tensor(0.0)
        losses = {
            "reg": self.regression(out_complete["output_logit"], labels),
            "reg_m": self.regression(out_missing["output_logit"], labels),
            "hetero": self._heterogeneous_regression(out_complete, labels, zero),
            "multi": self._multi_class_loss(out_complete, labels, zero),
            "alignKL": self._class_kl(out_complete, self.tau_align),
            "margin": self._class_margin(out_complete, self.phase2_margin, use_conf=phase2),
        }

        losses["t_sim"], losses["ts_sim"], losses["ts_aux"] = self._simulation_losses(
            out_complete,
            out_missing,
            self.keep_to_targets(keep),
        )
        losses["tpl"] = 0.5 * (
            self._template_regularization(out_complete) + self._template_regularization(out_missing)
        )
        return losses

    def _heterogeneous_regression(self, out, labels, zero):
        keys = ("logits_l_hetero", "logits_v_hetero", "logits_a_hetero")
        if not all(key in out for key in keys):
            return zero
        return sum(self.regression(out[key], labels) for key in keys) / len(keys)

    def _multi_class_loss(self, out, labels, zero):
        keys = ("logits_2", "logits_5", "logits_7")
        if not all(key in out for key in keys) or out.get("loss_logvars", None) is None:
            return zero

        y_cont = labels.view(-1)
        y_2 = (y_cont > 0).long()
        y_5 = (torch.clamp(y_cont.round(), -2, 2) + 2).long()
        y_7 = (torch.clamp(y_cont.round(), -3, 3) + 3).long()

        ce2 = F.cross_entropy(out["logits_2"], y_2)
        ce5 = F.cross_entropy(out["logits_5"], y_5)
        ce7 = F.cross_entropy(out["logits_7"], y_7)

        s2, s5, s7 = out["loss_logvars"]
        return torch.exp(-s2) * ce2 + s2 + torch.exp(-s5) * ce5 + s5 + torch.exp(-s7) * ce7 + s7

    @staticmethod
    def _simulation_losses(out_complete, out_missing, targets):
        mse = F.mse_loss
        hidden = {"L": out_complete["h_l"], "A": out_complete["h_a"], "V": out_complete["h_v"]}
        sim_complete = TLRALoss._sim_map(out_complete)
        sim_missing = TLRALoss._sim_map(out_missing)

        device = hidden["L"].device
        t_sim = torch.tensor(0.0, device=device)
        ts_sim = torch.tensor(0.0, device=device)
        ts_aux = torch.tensor(0.0, device=device)
        count_t = count_ts = count_aux = 0

        for target in targets:
            complete_final = sim_complete.get(target)
            missing_final = sim_missing.get(target)
            if complete_final is not None:
                t_sim = t_sim + mse(complete_final, hidden[target])
                count_t += 1
            if missing_final is not None:
                ts_sim = ts_sim + mse(missing_final, hidden[target])
                count_ts += 1
            if complete_final is not None and missing_final is not None:
                ts_aux = ts_aux + mse(missing_final, complete_final)
                count_aux += 1

        if count_t:
            t_sim = t_sim / count_t
        if count_ts:
            ts_sim = ts_sim / count_ts
        if count_aux:
            ts_aux = ts_aux / count_aux
        return t_sim, ts_sim, ts_aux

    @staticmethod
    def _sim_map(out):
        return {
            "L": out.get("sim_l_final", None),
            "A": out.get("sim_a_final", None),
            "V": out.get("sim_v_final", None),
        }

    @staticmethod
    def _template_regularization(out):
        keys = ("tpl_w_l", "tpl_w_a", "tpl_w_v", "template_weights_l", "template_weights_a", "template_weights_v")
        base_device = out["output_logit"].device
        total = torch.tensor(0.0, device=base_device)
        count = 0

        for key in keys:
            weights = out.get(key)
            if weights is None:
                continue
            if weights.dim() == 1:
                weights = weights.unsqueeze(0)
            probs = F.softmax(weights, dim=1)
            uniform = torch.full_like(probs, 1.0 / probs.size(1))
            total = total + F.kl_div(probs.log(), uniform, reduction="batchmean")
            count += 1

        return total / count if count else total

    @staticmethod
    def _class_kl(out, tau):
        p_l = F.softmax(out["class_sim_l"] / tau, dim=1).detach()
        log_v = F.log_softmax(out["class_sim_v"] / tau, dim=1)
        log_a = F.log_softmax(out["class_sim_a"] / tau, dim=1)
        return (
            F.kl_div(log_v, p_l, reduction="batchmean")
            + F.kl_div(log_a, p_l, reduction="batchmean")
        ) * (tau ** 2)

    @staticmethod
    def _class_margin(out, margin, use_conf=True):
        class_sim_v = out["class_sim_v"]
        class_sim_a = out["class_sim_a"]
        y = out["cls_l"]
        class_count = class_sim_v.size(1)
        one_hot = F.one_hot(y, num_classes=class_count).bool()

        pos_v = class_sim_v.gather(1, y.view(-1, 1)).squeeze(1)
        neg_v = class_sim_v.masked_fill(one_hot, float("-inf")).amax(dim=1)
        loss_v = F.relu(margin - (pos_v - neg_v))

        pos_a = class_sim_a.gather(1, y.view(-1, 1)).squeeze(1)
        neg_a = class_sim_a.masked_fill(one_hot, float("-inf")).amax(dim=1)
        loss_a = F.relu(margin - (pos_a - neg_a))

        loss = (loss_v + loss_a) / 2.0
        if use_conf and "conf" in out:
            loss = out["conf"].detach() * loss
        return loss.mean()
