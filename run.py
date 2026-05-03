import gc
import logging
import os
import time
from pathlib import Path
import torch
from config import get_config_regression
from data_loader import MMDataLoader
from trains import ATIO
from trains.utils import assign_gpu, setup_seed
import sys

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:2"
logger = logging.getLogger("MMSA")


def _set_logger(log_dir, model_name, dataset_name, verbose_level):
    log_file_path = Path(log_dir) / f"{model_name}-{dataset_name}.log"
    lg = logging.getLogger("MMSA")
    lg.setLevel(logging.DEBUG)

    if lg.handlers:
        for h in list(lg.handlers):
            lg.removeHandler(h)
            try:
                h.close()
            except Exception:
                pass
    lg.propagate = False

    fh = logging.FileHandler(log_file_path)
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter("%(asctime)s - %(name)s [%(levelname)s] - %(message)s"))
    lg.addHandler(fh)

    stream_level = {0: logging.ERROR, 1: logging.INFO, 2: logging.DEBUG}
    ch = logging.StreamHandler()
    ch.setLevel(stream_level.get(verbose_level, logging.INFO))
    ch.setFormatter(logging.Formatter("%(name)s - %(message)s"))
    lg.addHandler(ch)

    return lg


def TLRA_run(
    model_name,
    dataset_name,
    config=None,
    config_file="",
    seeds=None,
    feature_T="",
    feature_A="",
    feature_V="",
    model_save_dir="",
    log_dir="",
    gpu_ids=None,
    num_workers=1,
    verbose_level=1,
    mode="",
    is_training=False,
    missing_keep_mode=None,
    model_save_path=None,
):
    model_name = model_name.upper()
    dataset_name = dataset_name.lower()

    config_file = Path(config_file) if config_file else (Path(__file__).parent / "config" / "config.json")
    if not config_file.is_file():
        raise ValueError(f"Config file {str(config_file)} not found.")

    model_save_dir = Path(model_save_dir) if model_save_dir else (Path.home() / "MMSA" / "saved_models")
    model_save_dir.mkdir(parents=True, exist_ok=True)

    log_dir = Path(log_dir) if log_dir else (Path.home() / "MMSA" / "logs")
    log_dir.mkdir(parents=True, exist_ok=True)

    if seeds is None or seeds == []:
        seeds = [1111, 1112, 1113, 1114, 1115]
    if gpu_ids is None:
        gpu_ids = [0]

    lg = _set_logger(log_dir, model_name, dataset_name, verbose_level)

    args = get_config_regression(model_name, dataset_name, config_file)
    args.is_training = is_training
    args.mode = mode
    args["model_save_path"] = model_save_dir / "best.pth"
    args["device"] = assign_gpu(gpu_ids)
    args["train_mode"] = "regression"
    args["feature_T"] = feature_T
    args["feature_A"] = feature_A
    args["feature_V"] = feature_V

    if config:
        args.update(config)

    if model_save_path is not None:
        args["model_save_path"] = Path(model_save_path)

    if missing_keep_mode is not None:
        args["missing_keep_mode"] = missing_keep_mode
    args["missing_keep_mode"] = args.get("missing_keep_mode", "TAV")
    args["missing_missing_mode"] = args["missing_keep_mode"]

    try:
        lg.info(f"Using learning_rate={args['learning_rate']}")
    except Exception:
        pass

    all_detailed_results = []

    for i, seed in enumerate(seeds):
        setup_seed(seed)
        args["cur_seed"] = i + 1
        args["seed_raw"] = seed

        result = _run(args, num_workers)
        all_detailed_results.append(result)

    return all_detailed_results


def _run(args, num_workers=4):
    dataloader = MMDataLoader(args, num_workers)

    from trains.singleTask.model import TLRA as TLRAModel

    model_tlra = getattr(TLRAModel, "TLRA")(args).to(args["device"])
    model = [model_tlra]

    trainer = ATIO().getTrain(args)

    if args.mode == "test":
        weights_path = Path(args["model_save_path"])
        if not weights_path.is_file():
            raise FileNotFoundError(f"Model weights not found: {weights_path}")
        state = torch.load(weights_path, map_location=args["device"])
        if isinstance(state, dict):
            state = state.get("state_dict", state.get("model_state_dict", state))
        model[0].load_state_dict(state, strict=False)
        logger.info(f"Loaded model weights from {weights_path}")
        results = trainer.do_test(model[0], dataloader["test"], mode="TEST")
        sys.stdout.flush()
    else:
        _ = trainer.do_train(model, dataloader, return_epoch_results=False)
        model[0].load_state_dict(torch.load(args["model_save_path"], map_location=args["device"]), strict=False)
        results = trainer.do_test(model[0], dataloader["test"], mode="TEST")

        del model
        torch.cuda.empty_cache()
        gc.collect()
        time.sleep(1)

    return results
