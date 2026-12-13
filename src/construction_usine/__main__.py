import argparse
import logging

from construction_usine.tools.config import ROOT, ConfigController
from construction_usine.data_loader.data_controller import load_neu_dataset, data_processing_pipeline, load_skab_dataset

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(levelname)s | %(filename)s | %(message)s",
                        datefmt="%H:%M:%S")

    config = ConfigController.get_config(ROOT / args.config)
    load_skab_dataset()