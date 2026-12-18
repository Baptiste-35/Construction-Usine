import argparse
import logging

from construction_usine.data_loader.data_controller import (
    load_skab_dataset,
)
from construction_usine.detection.yolo_sam_pipeline import executer_pipeline_detection
from construction_usine.tools.config import ROOT, ConfigController

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(filename)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    config = ConfigController.get_config(ROOT / args.config)
    load_skab_dataset()

    executer_pipeline_detection(epochs=40, imgsz=320, modele_base="yolov8n.pt", nom_run="neu_yolov8n")
