"""Chargement et fusion des fichiers de configuration YAML."""

import logging
from copy import deepcopy  # permet de fusionné des yaml
from pathlib import Path
# mot-clé Any : peut prendre n'importe quel type (python)
from typing import Any

import yaml

# Va afficher le nom du fichier comme logger
LOGGER = logging.getLogger("Configuration")
ROOT = Path(__file__).resolve().parents[3]  # Racine du projet

# Toujours None, mais quand la classe est initialisé, on ne peut plus le changer
CONFIGURATION = None

Config = dict[str, Any]  # Typage simple du fichier yaml

class ConfigController:
    """Classe Config Controller.

    Elle gère le chargement des fichiers .yaml et sert de point d'entrée
    de références pour tous les paramètres de l'application.

    Raises:
            ValueError: La fonction attend au moins un fichier valide
            FileNotFoundError: Le / les fichiers donnés en
                               entrées n'ont pas été trouvés (depuis la racine du projet)
            ValueError: Le / un des fichiers fournis n'est pas un YAML

    """

    def __init__(self, *paths_to_config: str | Path):
        r"""Chargement de la configuration YAML.

        Args:
            *path_to_config (str | Path, optional): Lien vers le / les fichiers (sous forme de liste) de configuration. Defaults to "config/default.yaml".

        """
        LOGGER.info(msg="Chargement de la configuration")
        self.paths_to_config = paths_to_config

        self.cfg = None

        config = self.load_config(*self.paths_to_config)
        self.cfg = config

    def load_config(self, *paths: str | Path) -> Config:
        """Charge un ou plusieurs YAML. Les suivants surchargent les précédents.

        Args:
            paths (str | Path, optional): Lien vers le / les fichiers
            (sous forme de liste) de configuration. Defaults to "config/default.yaml".

        Raises:
            ValueError: La fonction attend au moins un fichier valide
            FileNotFoundError: Le / les fichiers donnés en
                               entrées n'ont pas été trouvés (depuis la racine du projet)
            ValueError: Le / un des fichiers fournis n'est pas un YAML

        Returns:
            Config: dictionnaire de configuration
        """
        if self.cfg is not None:
            return self.cfg

        if not paths:
            raise ValueError("load_config() attend au moins un chemin de fichier.")

        cfg: Config = {}
        for path in paths:
            path = Path(path)
            if not path.is_file():
                raise FileNotFoundError(f"Fichier de config introuvable : {path}")
            with path.open(encoding="utf-8") as f:
                content = yaml.safe_load(f) or {}
            if not isinstance(content, dict):
                raise ValueError(
                    f"{path} doit contenir un mapping YAML au premier niveau."
                )
            cfg = self._deep_merge(cfg, content)

        return cfg

    def _deep_merge(self, base: Config, override: Config) -> Config:
        """Fusionne `override` dans une copie de `base`, récursivement."""
        merged = deepcopy(base)
        for key, value in override.items():
            if isinstance(value, dict) and isinstance(merged.get(key), dict):
                merged[key] = self._deep_merge(merged[key], value)
            else:
                merged[key] = deepcopy(value)
        return merged

    @staticmethod
    def get_config(*path_to_config: str | Path):
        """Design pattern Singleton.

        Args:
            path_to_config (str | Path, optional): Lien vers le / les fichiers
            (sous forme de liste) de configuration. Defaults to "config/default.yaml".

        Returns:
            dict: configuration YAML complète
        """
        global CONFIGURATION
        if CONFIGURATION is None:
            if not path_to_config:
                raise ValueError("Aucun fichier de configuration donnée")
            CONFIGURATION = ConfigController(*path_to_config)
        return CONFIGURATION
