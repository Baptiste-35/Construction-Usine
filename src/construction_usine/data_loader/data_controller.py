import logging              # Logger, print
from construction_usine.config import *

from construction_usine.data_loader.download import *
from construction_usine.data_loader.neu_dataloader import make_pytorch_dataloader

# Init logger
LOGGER = logging.getLogger(__name__)


def data_processing_pipeline():
    """
    Applique la pipeline complète de chargement, traitement et séparation des données.
    """

    cfg = ConfigController.get_config().cfg

    kaggle_handles = cfg["kaggle_handles"]

    raw_path_neu = ROOT / cfg["local_paths"]["raw_dir"] / \
        kaggle_handles["neu_det_dataset"].split("/")[1]

    raw_path_skab = ROOT / cfg["local_paths"]["raw_dir"] / \
        kaggle_handles["skab_dataset"].split("/")[1]

    download(kaggle_handles["neu_det_dataset"], raw_path_neu,
             cfg["App"]["datasets"]["force_redownload"])
    download(kaggle_handles["skab_dataset"], raw_path_skab,
             cfg["App"]["datasets"]["force_redownload"])

    make_pytorch_dataloader()
