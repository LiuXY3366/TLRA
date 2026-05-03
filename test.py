"""
Testing script for TLRA
"""
from pathlib import Path
import multiprocessing

from run import TLRA_run


if __name__ == '__main__':
    multiprocessing.freeze_support()

    weights_dir = Path("./pt/best")
    weights_path = weights_dir / "best.pth"

    TLRA_run(
        model_name='TLRA',
        dataset_name='mosi',
        seeds=[42],
        model_save_dir=weights_dir,
        model_save_path=weights_path,
        log_dir="./log",
        mode='test',
        is_training=False,
        num_workers=0,
    )
