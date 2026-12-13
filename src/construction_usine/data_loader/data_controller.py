import json
import logging

from torch.utils.data import DataLoader

import construction_usine.data_loader.analysis as analysis
from construction_usine.tools.config import ROOT, ConfigController
from construction_usine.data_loader.download import download
from construction_usine.data_loader.neu_dataloader import NEUDETController

# Init logger
LOGGER = logging.getLogger(__name__)

def load_neu_dataset() -> tuple[dict[str, DataLoader], list[str]]:
    """Charge et retourne les dataloaders pour le jeu de données NEU.

    Returns:
         Un dictionnaire contenant les dataloaders pour les différents ensembles de données (train, val, test).
    """
    cfg = ConfigController.get_config().cfg

    kaggle_handles = cfg["kaggle_handles"]

    raw_path_neu = (
        ROOT
        / cfg["local_paths"]["raw_dir"]
        / kaggle_handles["neu_det_dataset"].split("/")[1]
    )

    download(
        kaggle_handles["neu_det_dataset"],
        raw_path_neu,
        cfg["App"]["datasets"]["force_redownload"],
    )

    neudet_controller = NEUDETController()
    loaders = neudet_controller.load_neu_dataloader()
    classes = neudet_controller.get_classes()

    return loaders, classes

def data_processing_pipeline():
    """Applique la pipeline complète de chargement, traitement et séparation des données."""
    cfg = ConfigController.get_config().cfg

    kaggle_handles = cfg["kaggle_handles"]

    raw_path_neu = (
        ROOT
        / cfg["local_paths"]["raw_dir"]
        / kaggle_handles["neu_det_dataset"].split("/")[1]
    )

    raw_path_skab = (
        ROOT
        / cfg["local_paths"]["raw_dir"]
        / kaggle_handles["skab_dataset"].split("/")[1]
    )

    download(
        kaggle_handles["neu_det_dataset"],
        raw_path_neu,
        cfg["App"]["datasets"]["force_redownload"],
    )
    download(
        kaggle_handles["skab_dataset"],
        raw_path_skab,
        cfg["App"]["datasets"]["force_redownload"],
    )

    neudet_controller = NEUDETController()
    loaders = neudet_controller.load_neu_dataloader()

    LOGGER.info("Extraire les enregistrements")
    splits = analysis.splits_from_loaders(loaders)
    LOGGER.info(f"Splits: {splits.keys()}")

    LOGGER.info("*" * 50)
    LOGGER.info("Extraire le nombre d'éléments par classe")

    counted_classes = analysis.count_classes(splits)
    LOGGER.info(f"Classes: {counted_classes['train']}")

    classes = []
    with open(
        ROOT / cfg["local_paths"]["processed_dir"] / "NEU-DET" / "classes.json"
    ) as f:
        classes = json.load(f)

    LOGGER.info(f"Déséquilibre des classes: {classes}")

    des = analysis.report_class_balance(counted_classes, classes)

    LOGGER.info(f"Déséquilibre des classes: {des}")
