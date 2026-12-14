"""Train a neural Lenia model with learned spatial filters."""

from pathlib import Path

import hydra
from omegaconf import DictConfig

from leniax.neural import train

CONFIG_PATH = str(Path(__file__).resolve().parents[1] / "experiments" / "019_neural_lenia")


@hydra.main(version_base="1.1", config_path=CONFIG_PATH, config_name="nlenia")
def run(cfg: DictConfig) -> None:
    train(cfg, CONFIG_PATH, learn_kernels=True)


if __name__ == "__main__":
    run()
