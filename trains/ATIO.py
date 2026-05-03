from types import SimpleNamespace

from .singleTask.TLRA import TLRATrainer

__all__ = ["ATIO"]


class ATIO:
    def __init__(self):
        self.TRAIN_MAP = {
            "tlra": TLRATrainer,
        }

    def getTrain(self, args):
        if isinstance(args, dict):
            args.setdefault("train_mode", "regression")
            args.setdefault("dataset_name", "mosi")
            args = SimpleNamespace(**args)

        name = getattr(args, "model_name", "")
        if not name:
            raise ValueError("args.model_name cannot be empty")

        trainer_cls = self.TRAIN_MAP.get(str(name).lower())
        if trainer_cls is None:
            raise RuntimeError(f"[ATIO] Unknown trainer for model_name={name}")
        return trainer_cls(args)
