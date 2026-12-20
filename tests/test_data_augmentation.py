from unittest.mock import MagicMock

import pytest
import torch
import yaml
from torchvision import tv_tensors

import construction_usine.detection.data_augmentation as mod

class _FakeDataset(torch.utils.data.Dataset):
    def __init__(self, items, class_to_idx=None):
        self.items = items
        self.class_to_idx = class_to_idx or {"pitted_surface": 1, "scratches": 2}

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]

def _creer_echantillon(label_id: int):
    img = tv_tensors.Image(torch.full((3, 10, 20), 0.5, dtype=torch.float32))
    boxes = tv_tensors.BoundingBoxes(
        [[2.0, 1.0, 6.0, 5.0]],
        format=tv_tensors.BoundingBoxFormat.XYXY,
        canvas_size=(10, 20),
    )
    return img, {"boxes": boxes, "labels": torch.tensor([label_id])}

def _creer_faux_loader():
    train_ds = _FakeDataset([_creer_echantillon(1), _creer_echantillon(2)])
    val_ds = _FakeDataset([_creer_echantillon(1)])
    test_ds = _FakeDataset([_creer_echantillon(2)])

    def make_dl(ds):
        return mod.DataLoader(ds, batch_size=1, collate_fn=lambda b: b)

    splits = {"train": make_dl(train_ds), "val": make_dl(val_ds), "test": make_dl(test_ds)}
    return (splits, {1: "pitted_surface", 2: "scratches"})

def test_dossier_run(monkeypatch, tmp_path):
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    monkeypatch.setattr(mod, "_get_cfg", lambda: {"local_paths": {"processed_dir": "processed"}})

    assert mod.dossier_run("mon_run") == tmp_path / "processed" / "yolo_runs" / "mon_run"

def test_appliquer_geom():
    img, target = _creer_echantillon(1)
    boxes = target["boxes"]  # [2, 1, 6, 5] sur (h=10, w=20)

    img_h, boxes_h = mod._appliquer_geom(img, boxes, "flip_h")
    assert img_h.shape == (3, 10, 20)
    assert torch.allclose(boxes_h.float(), torch.tensor([[14.0, 1.0, 18.0, 5.0]]))

    img_90, boxes_90 = mod._appliquer_geom(img, boxes, "rot_90")
    assert img_90.shape == (3, 20, 10)
    assert boxes_90.canvas_size == (20, 10)
    assert torch.allclose(boxes_90.float(), torch.tensor([[1.0, 14.0, 5.0, 18.0]]))

def test_resoudre_et_contient_classe():
    loader = _creer_faux_loader()
    ds = loader[0]["train"].dataset

    assert mod._resoudre_classe_id(loader, ds, "pitted_surface") == 1
    assert mod._resoudre_classe_id(loader, ds, "inconnue") is None

    _, target = ds[0]
    assert mod._contient_classe(target, "pitted_surface", 1) is True
    assert mod._contient_classe(target, "scratches", 2) is False

def test_augmenter_dataset():
    loader = _creer_faux_loader()
    taille_initiale = len(loader[0]["train"].dataset)  # 2 images (dont 1 pitted_surface)

    loader_aug = mod.augmenter_dataset(loader, "pitted_surface", nb_copies=3)

    # 2 images d'origine + 3 copies de la seule image "pitted_surface" = 5
    assert len(loader_aug[0]["train"].dataset) == 5
    # Le loader d'origine ne doit pas avoir été modifié
    assert len(loader[0]["train"].dataset) == taille_initiale
    # Les autres splits restent inchangés
    assert len(loader_aug[0]["val"].dataset) == len(loader[0]["val"].dataset)

def test_tensor_vers_pil():
    pil_rgb = mod._tensor_vers_pil(torch.rand(3, 8, 12))
    assert pil_rgb.size == (12, 8)  # PIL utilise (width, height)
    assert pil_rgb.mode == "RGB"

    pil_gray = mod._tensor_vers_pil(torch.zeros((1, 8, 12), dtype=torch.uint8))
    assert pil_gray.size == (12, 8)
    assert pil_gray.mode == "L"

def test_extraire_noms_classes():
    loader = _creer_faux_loader()
    noms = mod._extraire_noms_classes(loader, loader[0]["train"].dataset)
    assert noms == {1: "pitted_surface", 2: "scratches"}

def test_exporter_dataset_yolo(tmp_path):
    loader = _creer_faux_loader()
    sortie = tmp_path / "yolo_export"

    data_yaml = mod.exporter_dataset_yolo(loader, sortie)

    assert data_yaml.exists()
    assert (sortie / "images" / "train" / "train_00000.png").exists()

    # Vérifie le remapping 0..N-1 dans data.yaml
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    assert cfg["names"] == {0: "pitted_surface", 1: "scratches"}

    # Vérifie les coordonnées normalisées [2, 1, 6, 5] sur (h=10, w=20)
    lbl = (sortie / "labels" / "train" / "train_00000.txt").read_text(encoding="utf-8").strip()
    assert lbl == "0 0.200000 0.300000 0.200000 0.400000"

def test_executer_pipeline_reducted_smoke(monkeypatch, tmp_path):
    """Vérifie l'enchaînement complet du pipeline sans entraîner un vrai modèle YOLO."""
    fake_yolo_instance = MagicMock()
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    monkeypatch.setattr(mod, "_get_cfg", lambda: {"local_paths": {"processed_dir": "processed"}})
    monkeypatch.setattr(mod, "DataSampler", MagicMock())
    monkeypatch.setattr(mod, "load_imbalanced_neu", lambda sampler: _creer_faux_loader())
    monkeypatch.setattr(mod, "YOLO", lambda weights: fake_yolo_instance)

    mod.executer_pipeline_reducted("pitted_surface", nb_copies=2, epochs=1, nom_run="test_run")

    fake_yolo_instance.train.assert_called_once()
    fake_yolo_instance.val.assert_called_once()