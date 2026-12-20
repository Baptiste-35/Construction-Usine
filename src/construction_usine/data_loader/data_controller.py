import json
import logging

from torch.utils.data import DataLoader

import construction_usine.data_loader.analysis as analysis
from construction_usine.data_loader.download import download
from construction_usine.data_loader.neu_dataloader import NEUDETController
from construction_usine.data_loader.objects.DataSampler import Sampler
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

    full_csv_path = ROOT / cfg["local_paths"]["raw_dir"] / "SKAB" / "anomaly-free" / "anomaly-free.csv"
    download(
        kaggle_handles["skab_dataset"],
        ROOT / cfg["local_paths"]["raw_dir"],
        cfg["App"]["datasets"]["force_redownload"],
    )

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
    loaders = neudet_controller.get_neu_dataloaders()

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
    with open(ROOT / cfg["local_paths"]["processed_dir"] / "NEU-DET" / "classes.json") as f:
        classes = json.load(f)

    LOGGER.info(f"Déséquilibre des classes: {classes}")

    des = analysis.report_class_balance(counted_classes, classes)

    LOGGER.info(f"Déséquilibre des classes: {des}")


def load_imbalanced_neu(
        sampler: Sampler,
        *,
        batch_size: int = 16,
        num_workers: int = 2,
        to_rgb: bool = True,
):
    """Charge le dataset selon le sampler donné en argument.

    Cette methode renvoie un dataset volontairement déséquilibré selon différentes méthodes.
    Exemples:

        Déséquilibre exponentiel
        >>> loaders, classes = load_imbalanced_neu(
        ... sampler=DataSampler.by_factor(20, min_per_class=15))

        Déséquilibre exact par classe
        >>> loaders, classes = load_imbalanced_neu(
        ... sampler=DataSampler.by_counts({"crazing": 15, "pitted_surface": 25}))

        Déséquilibre par fraction
        >>> loaders, classes = load_imbalanced_neu(
        ... sampler=DataSampler.by_fractions({"crazing": 0.1}, min_per_class=5))

    Args:
        sampler (Sampler): Fonctions de sampling de DataSampler
        batch_size (int) : taille des batches en nombre d'images. Defaults to 16.
        num_workers (int) : nombre de processus. Defau lts to 2.
        to_rgb (bool) : Conversion en RGB. Defaults to ``True``.

    Returns:
        Les 3 splits avec "Train" déséquilibré, les classes valides.
    """
    controller = NEUDETController()

    print(sampler)
    loaders, classes = controller.get_imbalanced_dataloaders(
        sampler=sampler,
        batch_size=batch_size,
        num_workers=num_workers,
        to_rgb=to_rgb,
    )
    analysis.report_class_balance(
        analysis.count_classes(analysis.splits_from_loaders(loaders)),
        classes,
        level="images",
    )
    return loaders, classes
