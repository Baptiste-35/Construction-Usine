from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
import yaml
from PIL import Image
from torch.utils.data import Dataset

import construction_usine.detection.data_augmentation as mod


# ---------------------------------------------------------------------------
# Utilitaires factices pour éviter de charger de vraies données
# ---------------------------------------------------------------------------

class FakeDataset(Dataset):
    """Dataset minimal contenant quelques images et boîtes factices."""

    def __init__(self, items, idx_to_class=None):
        self.items = items
        if idx_to_class is not None:
            self.idx_to_class = idx_to_class

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        img, target = self.items[idx]
        # Copie pour éviter les mutations entre appels
        return img.clone(), {k: v.clone() for k, v in target.items()}


def _make_sample(label_ids, h=100, w=200):
    img = torch.rand(3, h, w)
    boxes = torch.tensor([[20.0, 10.0, 60.0, 50.0]] * len(label_ids), dtype=torch.float32)
    labels = torch.tensor(label_ids, dtype=torch.int64)
    return img, {"boxes": boxes, "labels": labels}


# ---------------------------------------------------------------------------
# 1. Configuration et chemins
# ---------------------------------------------------------------------------

def test_dossier_run(tmp_path, monkeypatch):
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    monkeypatch.setattr(mod, "_get_cfg", lambda: {"local_paths": {"processed_dir": "processed"}})

    chemin = mod.dossier_run("mon_test")
    assert chemin == tmp_path / "processed" / "yolo_runs" / "mon_test"


# ---------------------------------------------------------------------------
# 2. Utilitaires d'images et de classes
# ---------------------------------------------------------------------------

def test_tensor_vers_pil():
    # Tenseur RGB float [0, 1]
    img_rgb = mod._tensor_vers_pil(torch.ones(3, 16, 24))
    assert isinstance(img_rgb, Image.Image)
    assert img_rgb.size == (24, 16)
    assert img_rgb.mode == "RGB"

    # Tenseur niveaux de gris (1, H, W)
    img_gray = mod._tensor_vers_pil(torch.zeros(1, 10, 12, dtype=torch.uint8))
    assert img_gray.size == (12, 10)
    assert img_gray.mode == "L"


def test_extraire_noms_classes():
    ds_vide = FakeDataset([])

    # Depuis un dict {id: nom} dans le loader
    assert mod._extraire_noms_classes((None, {2: "b", 0: "a"}), ds_vide) == {0: "a", 2: "b"}

    # Depuis un dict inversé {nom: id}
    assert mod._extraire_noms_classes((None, {"b": 1, "a": 0}), ds_vide) == {0: "a", 1: "b"}

    # Depuis une liste de noms
    assert mod._extraire_noms_classes((None, ["crazing", "pitted"]), ds_vide) == {
        0: "crazing",
        1: "pitted",
    }

    # Depuis un attribut du dataset
    ds_avec_attr = FakeDataset([], idx_to_class={1: "scratches"})
    assert mod._extraire_noms_classes((None,), ds_avec_attr) == {1: "scratches"}


# ---------------------------------------------------------------------------
# 3. Oversampling et Data Augmentation
# ---------------------------------------------------------------------------

def test_oversampled_class_aug():
    base_ds = FakeDataset([
        _make_sample([0]),  # classe non cible -> 1 occurrence
        _make_sample([1]),  # classe cible -> 3 occurrences (1 original + 2 copies)
    ])

    appels_aug = {"count": 0}

    def fake_aug(img, target):
        appels_aug["count"] += 1
        return img, target

    ds_aug = mod.OversampledClassAug(base_ds, aug=fake_aug, target_class=1, factor=3)

    # Vérifie le nombre total d'éléments : 1 + 3 = 4
    assert len(ds_aug) == 4

    # L'original n'appelle pas l'augmentation
    _, _ = ds_aug[0]
    _, _ = ds_aug[1]
    assert appels_aug["count"] == 0

    # Les copies appellent l'augmentation et recalculent l'aire
    _, target_aug = ds_aug[2]
    assert appels_aug["count"] == 1
    assert "area" in target_aug
    # Boîte [20, 10, 60, 50] => largeur=40, hauteur=40, aire attendue = 1600
    assert torch.allclose(target_aug["area"], torch.tensor([1600.0]))


def test_data_augmentation():
    base_ds = FakeDataset([_make_sample([0]), _make_sample([2])])
    fake_loaders = {"train": base_ds}

    with patch.object(mod, "NEUDETController") as mock_ctrl:
        mock_ctrl.return_value.get_mapping.return_value = {"crazing": 0, "pitted_surface": 2}
        train_ds = mod.data_augmentation(fake_loaders, target_class="pitted_surface", factor=4)

    # 1 image non cible + 4 exemplaires de l'image cible = 5
    assert isinstance(train_ds, mod.OversampledClassAug)
    assert len(train_ds) == 5


# ---------------------------------------------------------------------------
# 4. Export YOLO
# ---------------------------------------------------------------------------

def test_exporter_dataset_yolo(tmp_path):
    ds = FakeDataset([_make_sample([2], h=100, w=200)])
    splits = {
        "train": SimpleNamespace(dataset=ds),
        "val": SimpleNamespace(dataset=ds),
        "test": SimpleNamespace(dataset=ds),
    }
    # Indexation commençant à 1 pour vérifier le remapping vers 0..N-1
    loader = (splits, {1: "crazing", 2: "pitted_surface"})

    dossier_sortie = tmp_path / "yolo_export"
    data_yaml = mod.exporter_dataset_yolo(loader, dossier_sortie)

    assert data_yaml.exists()

    # Vérification du YAML généré
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    assert cfg["names"] == {0: "crazing", 1: "pitted_surface"}
    assert cfg["train"] == "images/train"

    # Vérification des fichiers image et label (boîte [20, 10, 60, 50] sur 200x100)
    img_path = dossier_sortie / "images" / "train" / "train_00000.png"
    lbl_path = dossier_sortie / "labels" / "train" / "train_00000.txt"
    assert img_path.exists()
    assert lbl_path.exists()
    # Classe remappée: 2 -> 1 | xc=0.2, yc=0.3, bw=0.2, bh=0.4
    assert lbl_path.read_text(encoding="utf-8").strip() == "1 0.200000 0.300000 0.200000 0.400000"


# ---------------------------------------------------------------------------
# 5. Pipelines complets (mockés)
# ---------------------------------------------------------------------------

def test_executer_pipeline_reduced(tmp_path, monkeypatch):
    monkeypatch.setattr(mod, "ROOT", tmp_path)

    fake_loader = ({"test": [1, 2, 3, 4]},)
    fake_yaml = tmp_path / "data.yaml"
    fake_model = MagicMock()

    with (
        patch.object(mod, "load_imbalanced_neu", return_value=fake_loader),
        patch.object(mod.DataSampler, "by_counts", return_value=MagicMock()),
        patch.object(mod, "exporter_dataset_yolo", return_value=fake_yaml),
        patch.object(mod, "dossier_run", return_value=tmp_path / "run_reduced"),
        patch.object(mod, "YOLO", return_value=fake_model),
        patch.object(mod, "evaluer_ap_par_classe", return_value={"pitted_surface": 0.85}),
    ):
        scores, duree_moy = mod.executer_pipeline_reduced(epochs=1, imgsz=64)

    assert scores == {"pitted_surface": 0.85}
    assert duree_moy >= 0.0
    fake_model.train.assert_called_once()
    fake_model.val.assert_called_once()


def test_executer_pipeline_augmented(tmp_path, monkeypatch):
    monkeypatch.setattr(mod, "ROOT", tmp_path)

    fake_loader = ({"test": [1, 2]},)
    fake_yaml = tmp_path / "data.yaml"
    fake_model = MagicMock()

    with (
        patch.object(mod, "load_imbalanced_neu", return_value=fake_loader),
        patch.object(mod.DataSampler, "by_counts", return_value=MagicMock()),
        patch.object(mod, "data_augmentation", return_value=fake_loader) as mock_aug,
        patch.object(mod, "exporter_dataset_yolo", return_value=fake_yaml),
        patch.object(mod, "dossier_run", return_value=tmp_path / "run_aug"),
        patch.object(mod, "YOLO", return_value=fake_model),
        patch.object(mod, "evaluer_ap_par_classe", return_value={"pitted_surface": 0.90}),
    ):
        scores, duree_moy = mod.executer_pipeline_augmented(
            classe_a_augmenter="pitted_surface", nb_copies=3, epochs=1, imgsz=64
        )

    assert scores == {"pitted_surface": 0.90}
    assert duree_moy >= 0.0
    mock_aug.assert_called_once()
    fake_model.train.assert_called_once()
    fake_model.val.assert_called_once()