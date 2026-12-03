"""Téléchargement idempotent des datasets depuis Kaggle."""
import logging              # Logger, print
import shutil               # Copie de dossiers entiers
# Manipule les chemins comme des objets, indépendament du système
from pathlib import Path

import kagglehub            # La BDD
from construction_usine.config import ROOT

# Init logger
LOGGER = logging.getLogger(__name__)

# Fichier marqueur
MARKER = ".download_complete"


def download_dataset(handle: str, raw_dir: Path, force: bool = False) -> Path:
    """Télécharge le dataset dans raw_dir et renvoie ce chemin.
    Ne fait rien si le téléchargement a déjà été complété (sauf force=True).

    :param handle Identifiant Kaggle du dataset
    :param raw_dir dossier de destination
    :param force si True, on re-télécharge
    :return: Chemin ou se trouve les données téléchargées
    """
    raw_dir = Path(raw_dir)
    marker = ROOT / raw_dir / MARKER

    # le fichier .download_complete permet de vérifié si le dataset à déjà été télécharger
    if marker.exists() and not force:
        LOGGER.info(
            f"Dataset {handle} déjà présent dans {raw_dir}, rien à faire.")
        return raw_dir

    LOGGER.info("Téléchargement de %s ...", handle)
    cache_path = Path(kagglehub.dataset_download(handle, force_download=force))

    raw_dir.mkdir(parents=True, exist_ok=True)
    shutil.copytree(cache_path, raw_dir, dirs_exist_ok=True)
    # écrit en dernier : prouve que la copie est complète
    marker.write_text(handle)

    LOGGER.info("Dataset prêt dans %s", raw_dir)
    return raw_dir


def download(handle: str, raw_dir: Path, force: bool = False) -> Path:
    """_summary_

    Args:
        handle (str): _description_
        raw_dir (str): _description_
        force (bool, optional): _description_. Defaults to False.
    """
    assert handle != "", "Aucun lien kaggle donnée"
    assert raw_dir, "Aucun dossier de destination donnée"

    result_path = download_dataset(handle, raw_dir, force)
    return result_path
