"""Préparation du dataset SKAB en format numpy, pas pytorch."""

from pathlib import Path

import numpy as np
import pandas as pd

from construction_usine.tools.config import ROOT, ConfigController


class SKABController:
    """Fournit les fonctions nécéssaire au chargement de plusieurs fichiers CSV,
    leurs fusions et conversions en tableau numpy.
    """

    def __init__(self, config : ConfigController | None = None):
        r"""Initialise le contrôleur SKAB.

        Args:
             config: L'objet ConfigController contenant la configuration.
                     \ En général utilisé pour les tests.
        """
        if config is not None:
            cfg = config
        else:
            cfg = ConfigController.get_config().cfg

        self.config_handler = {
            "dataset_dir": ROOT
                           / cfg["local_paths"]["raw_dir"]
                           / "SKAB",
            "interim_dir": ROOT / cfg["local_paths"]["interim_dir"] / "SKAB",
            "processed_dir": ROOT / cfg["local_paths"]["processed_dir"] / "SKAB",
            "ratios": cfg["App"]["datasets"]["neu_ratios"]}

    def list_all_entries(self, folder_to_check: Path | None = None) -> dict[str, list[Path]]:
        r"""Liste toutes les feuilles d'une arborescence de dossiers.

        Renvoie sous forme de dictionnaire dict[str, list[Path]],
        \ les chemins vers les fichers CSV spécifiques.
        Exemple:
        Soit l'arborescence suivante
        `text
        SKAB
        └── test1
            └── test1.csv
        └── test2
            └── test2.csv
        `
        en utilisant la fonction :
        `python
        x = list_all_entries("data/raw/SKAB")
        print(x)
        # Renvoi :
        #{"test1": Path("./data/raw/SKAB/test1/test1.csv"),
        # "test2": Path("./data/raw/SKAB/test2/test2.csv")}
        `

        Args:
            folder_to_check (Path | None) : Si renseigné,la fonction va chercher dans ce dossier
            \ et répertorié toutes ses feuilles

        """
        all_entries = []
        folder_to_check = self.config_handler["dataset_dir"] \
            if folder_to_check is not None else folder_to_check

        for entry in Path(folder_to_check).iterdir():
            all_entries.append(entry)

        all_csv_paths = {}

        for entry in all_entries:
            temp_paths = []
            for sub_entry in entry.iterdir():
                temp_paths.append(sub_entry)

            all_csv_paths[entry.name] = temp_paths
        return all_csv_paths

    @staticmethod
    def load_csv_combination(csv_paths: list[Path]):
        """Charge et combine les CSV données en entrée.

        Attention: la fonction ne vérifie pas la cohérence des données.
        Le plus recommandé avec SKAB est de combiner
        seulement les CSV qui sont dans le même dossier.

        Args:
            csv_paths: list[Path] – Liste des chemins vers les fichiers CSV à combiner.

        Returns:
            pd.DataFrame: Un DataFrame pandas contenant les données combinées.
        """
        for path in csv_paths:
            assert path.is_file(), f"Le chemin {path} n'est pas un fichier."
            assert path.suffix == ".csv", f"Le chemin {path} n'est pas un fichier CSV."
            assert path.exists(), f"Le chemin {path} n'existe pas."

        return pd.concat(
            [pd.read_csv(path, sep=";",
                         parse_dates=["datetime"]) for path in csv_paths])

    @staticmethod
    def load_skab_data(csv_path: Path) -> pd.DataFrame:
        """Charge les données CSV de SKAB.

        Returns:
             pd.Dataframe : A pandas DataFrame containing the SKAB data.
        """
        return pd.read_csv(csv_path, sep=";", parse_dates=["datetime"])

    @staticmethod
    def make_splits(valeurs, n_train, n_val, n_test):
        """Découpage chronologique puis normalisation avec les statistiques de l'entraînement."""
        train = valeurs[:n_train][:]
        val = valeurs[n_train:n_train+n_val][:]
        test = valeurs[n_train+n_val:n_train+n_val+n_test][:]

        moyenne = np.mean(train, keepdims=True, axis=0)
        ecart_type = np.std(train, keepdims=True, axis=0)

        def normalize(x):
            return (x - moyenne) / ecart_type

        train = normalize(train)
        val = normalize(val)
        test = normalize(test)

        return train, val, test, moyenne, ecart_type
