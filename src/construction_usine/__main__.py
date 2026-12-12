import argparse
import logging

from construction_usine.config import ROOT, ConfigController
from construction_usine.data_loader.data_controller import data_processing_pipeline

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(levelname)s | %(filename)s | %(message)s",
                        datefmt="%H:%M:%S")

    config = ConfigController.get_config(ROOT / args.config)
    data_processing_pipeline()
