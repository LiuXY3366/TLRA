import copy
import logging
from pathlib import Path
import torch
import torch.nn as nn
from torch import optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm
from ..utils import MetricsTop, dict_to_str
from .loss import TLRALoss

logger = logging.getLogger("MMSA")


class TLRATrainer:
    def __init__(self, args):
        self.args = args
        self.loss_fn = TLRALoss(args)
        self.metrics = MetricsTop(args.train_mode).getMetics(args.dataset_name)

        loss_cfg = getattr(args, "loss", {}) or {}
        if not isinstance(loss_cfg, dict):
            loss_cfg = vars(loss_cfg)

        self.phase2_lr_ratio = float(loss_cfg.get("phase2_lr_ratio", getattr(args, "phase2_lr_ratio", 0.7)))

        self.missing_keep = getattr(args, "missing_keep_mode", "TAV").upper()
        self.model_save_path = Path(getattr(args, "model_save_path", "./pt/best/best.pth"))
        self.model_save_path.parent.mkdir(parents=True, exist_ok=True)

        self.p1_best_score = -1.0
        self.p1_best_state = None
        self.seed_best_score = -1.0

    def _safe_forward(self, model, t, a, v, path=None, missing_keep=None, freeze_bank=False):
        try:
            return model(t, a, v, role=path, keep_modes=missing_keep, freeze_bank=freeze_bank)
        except TypeError:
            try:
                return model(t, a, v, role=path, keep_modes=missing_keep)
            except TypeError:
                try:
                    legacy_role = "full" if (path == "complete") else "missing"
                    return model(t, a, v, role=legacy_role, keep_modes=missing_keep)
                except TypeError:
                    return model(t, a, v)

    @torch.no_grad()
    def _eval_missing(self, model, dataloader, mode="VAL", keep="TAV"):
        model.eval()
        y_pred, y_true = [], []
        eval_loss = 0.0

        with tqdm(dataloader) as td:
            for batch_data in td:
                vision = batch_data["vision"].to(self.args.device)
                audio = batch_data["audio"].to(self.args.device)
                text = batch_data["text"].to(self.args.device)
                labels = batch_data["labels"]["M"].to(self.args.device).view(-1, 1)

                tM, aM, vM = self.loss_fn.apply_keep_mask(text, audio, vision, keep=keep)
                outM = self._safe_forward(model, tM, aM, vM, path="missing", missing_keep=keep, freeze_bank=True)

                loss = self.loss_fn.regression(outM["output_logit"], labels)
                eval_loss += loss.item()
                y_pred.append(outM["output_logit"].cpu())
                y_true.append(labels.cpu())

        eval_loss = eval_loss / max(1, len(dataloader))
        if len(y_pred) > 0 and len(y_true) > 0:
            pred, true = torch.cat(y_pred), torch.cat(y_true)
            if pred.shape != true.shape and pred.size(0) != true.size(0):
                min_len = min(pred.size(0), true.size(0))
                pred, true = pred[:min_len], true[:min_len]
            eval_results = self.metrics(pred, true)
        else:
            eval_results = {"Loss": 0, "MAE": 0, "Corr": 0}

        eval_results["Loss"] = round(eval_loss, 4)
        tag = f"{mode}-MISSING-KEEP_{keep}-({self.args.model_name.upper()})"
        logger.info(f"{tag} >>  {dict_to_str(eval_results)}")
        return eval_results

    def do_train(self, model, dataloader, return_epoch_results=False):
        base_params = list(model[0].parameters())
        optimizer = optim.Adam(base_params, lr=self.args.learning_rate)
        scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=self.args.patience)

        epochs, best_epoch = 0, 0
        if return_epoch_results:
            epoch_results = {"train": [], "valid": [], "test": []}

        min_or_max = "min" if self.args.KeyEval in ["Loss", "MAE"] else "max"
        best_valid = 1e8 if min_or_max == "min" else 0

        model = [model[0]]
        left_epochs = self.args.update_epochs
        last_mb_update = None

        keep = self.missing_keep

        while True:
            epochs += 1
            y_pred, y_true = [], []
            for m in model:
                m.train()

            step_count = 0
            sum_all = dict(
                loss=0.0, reg=0.0, hetero=0.0, multi=0.0, alignKL=0.0, margin=0.0,
                t_sim=0.0, ts_sim=0.0, ts_aux=0.0, tpl=0.0, reg_m=0.0
            )

            with tqdm(dataloader["train"]) as td:
                for batch_data in td:
                    if left_epochs == self.args.update_epochs:
                        optimizer.zero_grad()
                    left_epochs -= 1

                    vision = batch_data["vision"].to(self.args.device)
                    audio = batch_data["audio"].to(self.args.device)
                    text = batch_data["text"].to(self.args.device)
                    labels = batch_data["labels"]["M"].to(self.args.device).view(-1, 1)

                    outC = self._safe_forward(model[0], text, audio, vision, path="complete", missing_keep="TAV", freeze_bank=False)
                    last_mb_update = outC.get("mb_update", None)

                    tM, aM, vM = self.loss_fn.apply_keep_mask(text, audio, vision, keep=keep)
                    outM = self._safe_forward(model[0], tM, aM, vM, path="missing", missing_keep=keep, freeze_bank=True)

                    loss_values = self.loss_fn(
                        outC,
                        outM,
                        labels,
                        keep,
                        phase2=getattr(model[0], "phase2", False),
                    )
                    loss = loss_values["loss"]

                    loss.backward()

                    if self.args.grad_clip != -1.0:
                        nn.utils.clip_grad_value_(list(model[0].parameters()), self.args.grad_clip)

                    step_count += 1
                    for key in sum_all:
                        sum_all[key] += float(loss_values[key].item())

                    y_pred.append(outC["output_logit"].cpu())
                    y_true.append(labels.cpu())

                    if not left_epochs:
                        optimizer.step()
                        if last_mb_update is not None and hasattr(model[0], "update_memory"):
                            model[0].update_memory(last_mb_update)
                        left_epochs = self.args.update_epochs

                if not left_epochs:
                    optimizer.step()
                    if last_mb_update is not None and hasattr(model[0], "update_memory"):
                        model[0].update_memory(last_mb_update)
                    left_epochs = self.args.update_epochs

            if len(y_pred) > 0 and len(y_true) > 0:
                pred, true = torch.cat(y_pred), torch.cat(y_true)
                if pred.shape != true.shape and pred.size(0) != true.size(0):
                    min_len = min(pred.size(0), true.size(0))
                    pred, true = pred[:min_len], true[:min_len]
                train_results = self.metrics(pred, true)
            else:
                train_results = {"Loss": 0, "MAE": 0, "Corr": 0}

            avg = {k: (v / max(1, step_count)) for k, v in sum_all.items()}
            logger.info(
                f">> Epoch: {epochs} TRAIN -({self.args.model_name.upper()}) "
                f"[{epochs - best_epoch}/{epochs}/{self.args.cur_seed}] >> "
                f"avg_loss: {avg['loss']:.4f} (reg:{avg['reg']:.3f} regM:{avg['reg_m']:.3f} "
                f"hetero:{avg['hetero']:.3f} multi:{avg['multi']:.3f} "
                f"alignKL:{avg['alignKL']:.3f} margin:{avg['margin']:.3f} "
                f"T-sim:{avg['t_sim']:.3f} TS-sim:{avg['ts_sim']:.3f} TS-aux:{avg['ts_aux']:.3f} tpl:{avg['tpl']:.3f}) "
                f"{dict_to_str(train_results)}"
            )

            val_results = self._eval_missing(model[0], dataloader["test"], mode="VAL", keep=keep)

            if not getattr(model[0], "phase2", False):
                cur_score = float(val_results.get(self.args.KeyEval, -1.0))
                if cur_score > self.p1_best_score + 1e-12:
                    self.p1_best_score = cur_score
                    self.p1_best_state = copy.deepcopy(model[0].state_dict())

            if return_epoch_results:
                epoch_results["train"].append(train_results)
                epoch_results["valid"].append(val_results)
                epoch_results["test"].append(val_results)

            cur_valid = val_results[self.args.KeyEval]
            scheduler.step(val_results["Loss"])

            isBetter = cur_valid <= (best_valid - 1e-6) if min_or_max == "min" else cur_valid >= (best_valid + 1e-6)
            if isBetter:
                best_valid, best_epoch = cur_valid, epochs
                torch.save(model[0].state_dict(), self.model_save_path)
                self.seed_best_score = float(cur_valid)
                logger.info(f">> Best epoch: saved weights to {self.model_save_path}")

            no_improve_epochs = epochs - best_epoch
            if no_improve_epochs >= self.args.early_stop:
                if not getattr(model[0], "phase2", False):
                    if self.p1_best_state is not None:
                        model[0].load_state_dict(self.p1_best_state, strict=False)
                        logger.info(">>> P2 init: loaded best phase state")
                    else:
                        logger.info(">>> P2 init skipped")

                    logger.info(f">>> Enter P2: lr *= {self.phase2_lr_ratio}")
                    model[0].phase2 = True
                    best_epoch = epochs
                    best_valid = 1e8 if min_or_max == "min" else 0
                    for g in optimizer.param_groups:
                        g["lr"] *= self.phase2_lr_ratio
                    if hasattr(model[0], "text_model"):
                        for p in model[0].text_model.parameters():
                            p.requires_grad = False
                    continue
                else:
                    logger.info(f">>> Early stop in P2: {no_improve_epochs} epochs.")
                    return epoch_results if return_epoch_results else None

    @torch.no_grad()
    def do_test(self, model, dataloader, mode="TEST"):
        return self._eval_missing(model, dataloader, mode=mode, keep=self.missing_keep)
