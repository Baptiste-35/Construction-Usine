"""Téléchargement idempotent des datasets depuis Kaggle."""

import logging  # Logger, print
import shutil  # Copie de dossiers entiers

# Manipule les chemins comme des objets, indépendamment du système
from pathlib import Path

import kagglehub  # La BDD

from construction_usine.tools.config import ROOT

# Init logger
LOGGER = logging.getLogger()

# Fichier marqueur
MARKER = ".download_complete"


def download_dataset(handle: str, raw_dir: Path, force: bool = False) -> Path:
    """Télécharge le dataset dans raw_dir et renvoie ce chemin.

    Ne fait rien si le téléchargement a déjà été complété (sauf force=True).

    Args:
        handle (str): lien vers le dataset Kaggle (forme <user>/<dataset>)
        raw_dir (Path): dossier de destination (data/raw)
        force (bool, optional): force le téléchargement. Defaults to False.

    Returns:
         Chemin ou se trouve les données téléchargées

    """
    raw_dir = Path(raw_dir)
    personalized_marker = MARKER + "_" + handle.split("/")[1]
    marker = ROOT / raw_dir / personalized_marker

    # le fichier .download_complete permet de vérifier si le dataset a déjà été téléchargé
    if marker.exists() and not force:
        LOGGER.info(f"Dataset {handle} déjà présent dans {raw_dir}, rien à faire.")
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
    """Télécharge un dataset Kaggle.

    Ne fait rien si le téléchargement a déjà été complété (sauf force=True).

    Args:
        handle (str): lien vers le dataset Kaggle (forme <user>/<dataset>)
        raw_dir (Path): dossier de destination (data/raw)
        force (bool, optional): force le téléchargement. Defaults to False.

    """
    assert handle != "", "Aucun lien kaggle donné"
    assert raw_dir, "Aucun dossier de destination donné"

    result_path = download_dataset(handle, raw_dir, force)
    return result_path
