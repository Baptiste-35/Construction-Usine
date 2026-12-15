import json
import logging

from torch.utils.data import DataLoader

import construction_usine.data_loader.analysis as analysis
from construction_usine.data_loader.download import download
from construction_usine.data_loader.neu_dataloader import NEUDETController
from construction_usine.data_loader.skab_dataloader import SKABController
from construction_usine.tools.config import ROOT, ConfigController

# Init logger
LOGGER = logging.getLogger(__name__)

def load_skab_dataset():
    """Charge le dataset SKAB sans anomalie sous format Pandas dataframe.

    Returns:
        Le dataframe contenant l'entrainement pour SKAB, la liste des colonnes en list[str]
    """
    cfg = ConfigController.get_config().cfg

    kaggle_handles = cfg["kaggle_handles"]

    full_csv_path = (ROOT / cfg["local_paths"]["raw_dir"] / "SKAB" / "anomaly-free"
                     / "anomaly-free.csv")
    download(
        kaggle_handles["skab_dataset"],
        ROOT / cfg["local_paths"]["raw_dir"],
        cfg["App"]["datasets"]["force_redownload"],
    )

    skab_controller = SKABController()
    train_skab_df = SKABController.load_skab_data(full_csv_path)

    return train_skab_df, train_skab_df.columns.tolist()

def load_neu_dataset() -> tuple[dict[str, DataLoader], list[str]]:
    r"""Charge et retourne-les dataloaders pour le jeu de données NEU.

    Returns:
         Un dictionnaire contenant les dataloaders pour les
        \ différents ensembles de données (train, val, test).
    """
    cfg = ConfigController.get_config().cfg

    kaggle_handles = cfg["kaggle_handles"]

    download(
        kaggle_handles["neu_det_dataset"],
        ROOT / cfg["local_paths"]["raw_dir"],
        cfg["App"]["datasets"]["force_redownload"],
    )

    neudet_controller = NEUDETController()
    loaders = neudet_controller.get_neu_dataloader()

    classes = neudet_controller.get_classes()

    return loaders, classes

def data_processing_pipeline():
    """Applique la pipeline complète de chargement, traitement et séparation des données."""
    cfg = ConfigController.get_config().cfg

    kaggle_handles = cfg["kaggle_handles"]

    raw_path = ROOT / cfg["local_paths"]["raw_dir"]

    download(
        kaggle_handles["neu_det_dataset"],
        raw_path,
        cfg["App"]["datasets"]["force_redownload"],
    )
    download(
        kaggle_handles["skab_dataset"],
        raw_path,
        cfg["App"]["datasets"]["force_redownload"],
    )

    neudet_controller = NEUDETController()
    loaders = neudet_controller.get_neu_dataloader()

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
