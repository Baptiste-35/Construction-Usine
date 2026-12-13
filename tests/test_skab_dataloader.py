import pytest
import pandas as pd
import numpy as np

from construction_usine.data_loader.skab_dataloader import SKABController
import construction_usine.data_loader.skab_dataloader as skab_module
import construction_usine.tools.config as config
from pathlib import Path

@pytest.fixture
def mock_config():
    """Simule le dictionnaire de configuration passé à SKABController."""
    cfg = config.ConfigController.get_config(config.ROOT / "configs" / "test_config.yaml").cfg
    return cfg


@pytest.fixture
def setup_skab_env(tmp_path, monkeypatch, mock_config):
    """
    Crée une fausse arborescence SKAB dans un répertoire temporaire
    et remplace la constante ROOT du module par tmp_path.
    """
    # Redirige ROOT vers le dossier temporaire de pytest
    monkeypatch.setattr(skab_module, "ROOT", tmp_path)

    # Création des dossiers de test : data/raw/SKAB/valve1 et valve2
    skab_dir = tmp_path / "data" / "raw" / "SKAB"
    valve1_dir = skab_dir / "valve1"
    valve2_dir = skab_dir / "valve2"
    valve1_dir.mkdir(parents=True)
    valve2_dir.mkdir(parents=True)

    # Création de faux fichiers CSV au format SKAB (séparateur ';')
    csv1 = valve1_dir / "0.csv"
    csv2 = valve1_dir / "1.csv"
    csv3 = valve2_dir / "0.csv"

    csv1.write_text("datetime;valeur1;valeur2\n2026-01-01 00:00:00;10.0;100.0\n2026-01-01 00:00:01;20.0;200.0\n")
    csv2.write_text("datetime;valeur1;valeur2\n2026-01-01 00:00:02;30.0;300.0\n")
    csv3.write_text("datetime;valeur1;valeur2\n2026-01-01 00:00:00;5.0;50.0\n")

    controller = SKABController(config=mock_config)

    return {
        "controller": controller,
        "tmp_path": tmp_path,
        "csv1": csv1,
        "csv2": csv2,
        "csv3": csv3,
        "valve1_dir": valve1_dir,
    }


# =====================================================================
# TESTS UNITAIRES
# =====================================================================

class TestSKABController:

    def test_init_avec_config(self, setup_skab_env):
        """Vérifie que les chemins et ratios sont correctement initialisés."""
        controller = setup_skab_env["controller"]
        tmp_path = setup_skab_env["tmp_path"]

        assert controller.config_handler["dataset_dir"] == tmp_path / "data/raw/SKAB"
        assert controller.config_handler["interim_dir"] == tmp_path / "data/interim/SKAB"
        assert controller.config_handler["processed_dir"] == tmp_path / "data/processed/SKAB"
        assert list(controller.config_handler["ratios"].values()) == [0.7, 0.2, 0.1]

    def test_init_sans_config(self, monkeypatch, mock_config, tmp_path):
        """Vérifie le repli sur ConfigController.get_config() quand config=None."""
        class FakeConfigInstance:
            cfg = mock_config

        monkeypatch.setattr(skab_module, "ROOT", tmp_path)
        monkeypatch.setattr(skab_module.ConfigController, "get_config", lambda: FakeConfigInstance())

        controller = SKABController(config=None)
        assert (controller.config_handler["ratios"]) == [0.7, 0.2, 0.1]

    def test_list_all_entries(self, setup_skab_env):
        """Vérifie le listage des sous-dossiers et de leurs fichiers CSV."""
        controller = setup_skab_env["controller"]
        entries = controller.list_all_entries()

        assert set(entries.keys()) == {"valve1", "valve2"}
        assert len(entries["valve1"]) == 2
        assert len(entries["valve2"]) == 1
        assert setup_skab_env["csv1"] in entries["valve1"]
        assert setup_skab_env["csv2"] in entries["valve1"]

    def test_load_skab_data(self, setup_skab_env):
        """Vérifie le chargement d'un CSV unique et le parsing de la colonne datetime."""
        csv1 = setup_skab_env["csv1"]
        df = SKABController.load_skab_data(csv1)

        assert isinstance(df, pd.DataFrame)
        assert len(df) == 2
        assert list(df.columns) == ["datetime", "valeur1", "valeur2"]
        assert pd.api.types.is_datetime64_any_dtype(df["datetime"])

    def test_load_csv_combination_valide(self, setup_skab_env):
        """Vérifie la concaténation de plusieurs fichiers CSV."""
        csv1 = setup_skab_env["csv1"]
        csv2 = setup_skab_env["csv2"]

        df_combined = SKABController.load_csv_combination([csv1, csv2])

        assert len(df_combined) == 3
        assert df_combined["valeur1"].tolist() == [10.0, 20.0, 30.0]

    def test_load_csv_combination_erreurs(self, setup_skab_env, tmp_path):
        """Vérifie que les assertions bloquent les fichiers inexistants, dossiers ou mauvais formats."""
        # 1. Fichier inexistant
        fichier_inexistant = tmp_path / "inconnu.csv"
        with pytest.raises(AssertionError, match="n'est pas un fichier"):
            SKABController.load_csv_combination([fichier_inexistant])

        # 2. Dossier passé à la place d'un fichier
        dossier = setup_skab_env["valve1_dir"]
        with pytest.raises(AssertionError, match="n'est pas un fichier"):
            SKABController.load_csv_combination([dossier])

        # 3. Mauvaise extension (.txt au lieu de .csv)
        fichier_txt = tmp_path / "donnees.txt"
        fichier_txt.write_text("contenu")
        with pytest.raises(AssertionError, match="n'est pas un fichier CSV"):
            SKABController.load_csv_combination([fichier_txt])

    def test_make_splits(self):
        """Vérifie le découpage chronologique et la normalisation basée uniquement sur le train."""
        # Création d'un jeu de données de 6 lignes et 2 colonnes
        # Train (4 lignes) : moyenne = [2.5, 25.0], std = [1.11803399, 11.18033989]
        valeurs = np.array(
            [
                [1.0, 10.0],
                [2.0, 20.0],
                [3.0, 30.0],
                [4.0, 40.0],
                [5.0, 50.0],  # Val
                [6.0, 60.0],  # Test
            ]
        )

        train, val, test, moyenne, ecart_type = SKABController.make_splits(
            valeurs, n_train=4, n_val=1, n_test=1
        )
        assert train.shape == (4, 2)
        assert val.shape == (1, 2)
        assert test.shape == (1, 2)

        # Vérification des statistiques calculées sur le train uniquement
        np.testing.assert_allclose(moyenne, [[2.5, 25.0]])
        np.testing.assert_allclose(ecart_type, np.std(valeurs[:4], axis=0, keepdims=True))

        # Un jeu d'entraînement normalisé a toujours une moyenne de 0 et un écart-type de 1
        np.testing.assert_allclose(np.mean(train, axis=0), [0.0, 0.0], atol=1e-7)
        np.testing.assert_allclose(np.std(train, axis=0), [1.0, 1.0], atol=1e-7)

        # Vérification que val et test sont bien normalisés avec les stats du train
        attendu_val = (np.array([[5.0, 50.0]]) - moyenne) / ecart_type
        attendu_test = (np.array([[6.0, 60.0]]) - moyenne) / ecart_type
        np.testing.assert_allclose(val, attendu_val)
        np.testing.assert_allclose(test, attendu_test)