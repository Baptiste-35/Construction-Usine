from construction_usine.config import *
from pathlib import Path
import argparse
from construction_usine.data_loader.data_controller import *
import logging

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(levelname)s | %(message)s")
    
    config = ConfigController.get_config(ROOT / args.config)
    data_processing_pipeline()
