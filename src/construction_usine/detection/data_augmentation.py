import torch
import logging
import shutil
import time
import yaml
import numpy as np
from torch.utils.data import Dataset
from ultralytics import YOLO
from torchvision.transforms import v2 as T
from construction_usine.data_loader.data_controller import DataLoader, load_imbalanced_neu
from construction_usine.data_loader.neu_dataloader import NEUDETController
from construction_usine.data_loader.objects.DataSampler import DataSampler
from construction_usine.tools.config import ROOT, ConfigController
from construction_usine.detection.yolo_sam_pipeline import evaluer_ap_par_classe
from PIL import Image
import gc
from pathlib import Path

LOGGER = logging.getLogger(__name__)

def _get_cfg() -> dict:
    """Retourne le dictionnaire de configuration déjà initialisé."""
    return ConfigController.get_config().cfg

def dossier_run(nom_run: str = "neu_yolov8n") -> Path:
    """Retourne le dossier de sauvegarde d'un entraînement YOLO."""
    cfg = _get_cfg()
    return ROOT / cfg["local_paths"]["processed_dir"] / "yolo_runs" / nom_run

class OversampledClassAug(Dataset):
    def __init__(self, base_ds, aug, target_class, factor=3, labels_per_image=None):
        """
        factor : multiplicateur du nombre d'images contenant la classe cible
                 (factor=3 -> chaque image apparait 3 fois par epoque)
        labels_per_image : liste de tenseurs de labels (évite de charger les images)
        """
        self.base_ds = base_ds
        self.aug = aug
        self.target_class = target_class

        if labels_per_image is None:
            labels_per_image = [base_ds[i][1]["labels"] for i in range(len(base_ds))]

        # (indice_image, est_une_copie_augmentee)
        self.index_map = []
        for i, labels in enumerate(labels_per_image):
            self.index_map.append((i, False))                 # l'original
            if (labels == target_class).any():
                self.index_map.extend([(i, True)] * (factor - 1))  # les copies

    def __len__(self):
        return len(self.index_map)

    def __getitem__(self, idx):
        real_idx, augment = self.index_map[idx]
        img, target = self.base_ds[real_idx]
        if augment:
            img, target = self.aug(img, target)
            target["area"] = (
                (target["boxes"][:, 2] - target["boxes"][:, 0])
                * (target["boxes"][:, 3] - target["boxes"][:, 1])
            )
        return img, target

def data_augmentation(loaders : DataLoader, target_class : str, factor : int = 3):
    neudet_controller = NEUDETController()
    mapping = neudet_controller.get_mapping()

    target_class_id = mapping[target_class]
    
    aug = T.Compose([
        T.RandomHorizontalFlip(0.5),
        T.RandomVerticalFlip(0.5),
        T.ColorJitter(brightness=0.2, contrast=0.2),
        T.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.9, 1.1)),
        T.SanitizeBoundingBoxes(),   # retire les boxes dégénérées (et leurs labels)
    ])
    base_train_ds = loaders["train"]
    train_ds = OversampledClassAug(base_train_ds, aug, target_class = target_class_id, factor = factor)
    print(len(base_train_ds), "->", len(train_ds))
    return train_ds

def executer_pipeline_reduced(
    epochs: int = 40,
    imgsz: int = 320,
    modele_base: str = "yolov8n.pt",
    nom_run: str = "neu_yolov8n_reducted",
) -> None:
    """Exécute le pipeline complet de détection d'objets avec YOLOv8 sur un dataset réduit."""
    loader_base = load_imbalanced_neu(sampler=DataSampler.by_counts({"pitted_surface": 15}))
    if loader_base is None:
        raise RuntimeError("Impossible de charger le dataset de base.")

    n = len(loader_base[0]["test"])

    dossier_dataset_reduced = ROOT / "data" / "augmented" / "yolo_dataset_reduced"
    data_yaml = exporter_dataset_yolo(loader_base, dossier_dataset_reduced)

    # Libère la RAM avant l'entraînement YOLO
    del loader_base
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    dossier_run_path = dossier_run(nom_run)
    if dossier_run_path.exists():
        shutil.rmtree(dossier_run_path)

    model = YOLO(modele_base)
    model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        workers=0,
        project=str(dossier_run_path.parent),
        name=dossier_run_path.name,
        exist_ok=True,
    )

    t0 = time.perf_counter()
    results = model.val(
        data=str(data_yaml),
        split="test",
        imgsz=imgsz,
        workers=0,
        save_json=True,
        project=str(dossier_run_path),
        name="val_results",
        exist_ok=True,
    )
    duree = time.perf_counter() - t0
    duree_moy = duree/ n
    torch.save(model, f"{ROOT}/models/yolo_reduced.pt")

    return evaluer_ap_par_classe(model), duree_moy

def executer_pipeline_augmented(
    classe_a_augmenter: str,
    nb_copies: int = 3,
    epochs: int = 40,
    imgsz: int = 320,
    modele_base: str = "yolov8n.pt",
    nom_run: str = "neu_yolov8n",
) -> None:
    """Exécute le pipeline complet de détection d'objets avec YOLOv8 sur un dataset augmenté."""
    loader_base =load_imbalanced_neu(sampler=DataSampler.by_counts({"pitted_surface": 15}))
    if loader_base is None:
        raise RuntimeError("Impossible de charger le dataset de base.")

    loader_augmente = data_augmentation(
        loader=loader_base,
        classe_a_augmenter=classe_a_augmenter,
        nb_copies=nb_copies,
    )

    n = len(loader_base[0]["test"])

    dossier_dataset_augmente = ROOT / "data" / "augmented" / "yolo_dataset"
    data_yaml = exporter_dataset_yolo(loader_augmente, dossier_dataset_augmente)

    # Libère la RAM avant l'entraînement YOLO
    del loader_base, loader_augmente
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    dossier_run_path = dossier_run(nom_run)
    if dossier_run_path.exists():
        shutil.rmtree(dossier_run_path)

    model = YOLO(modele_base)
    model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        workers=0,
        project=str(dossier_run_path.parent),
        name=dossier_run_path.name,
        exist_ok=True,
    )

    t0 = time.perf_counter()
    resultats = model.val(
        data=str(data_yaml),
        split="test",
        imgsz=imgsz,
        workers=0,
        save_json=True,
        project=str(dossier_run_path),
        name="val_results",
        exist_ok=True,
    )
    duree = time.perf_counter() - t0
    duree_moy = duree/ n
    torch.save(model, f"{ROOT}/models/yolo_augmented.pt")

    return evaluer_ap_par_classe(model), duree_moy

def _tensor_vers_pil(img: torch.Tensor) -> Image.Image:
    """Convertit un tenseur image (C, H, W) [0, 1] ou uint8 en image PIL."""
    t = img.detach().cpu()
    if t.is_floating_point():
        t = (t.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)
    arr = t.numpy()
    if arr.ndim == 3:
        arr = arr[0] if arr.shape[0] == 1 else np.transpose(arr, (1, 2, 0))
    return Image.fromarray(arr)

def _extraire_noms_classes(loader: tuple, dataset: Dataset) -> dict[int, str]:
    """Récupère le dictionnaire {id_classe: nom_classe} depuis le loader ou le dataset."""
    sources = list(loader[1:]) if isinstance(loader, (tuple, list)) else []
    ds = dataset
    while ds is not None:
        for attr in ("idx_to_class", "class_to_idx", "classes", "label_map"):
            if hasattr(ds, attr):
                sources.append(getattr(ds, attr))
        ds = getattr(ds, "dataset", None)

    for src in sources:
        if isinstance(src, dict) and src:
            premier_k, premier_v = next(iter(src.items()))
            if isinstance(premier_k, int) and isinstance(premier_v, str):
                return dict(sorted(src.items()))
            if isinstance(premier_k, str) and isinstance(premier_v, int):
                return dict(sorted((v, k) for k, v in src.items()))
        elif isinstance(src, (list, tuple)) and src and all(isinstance(x, str) for x in src):
            return {i: nom for i, nom in enumerate(src)}
    return {}

def exporter_dataset_yolo(loader: tuple, dossier_sortie: Path) -> Path:
    """Exporte les splits (train/val/test) d'un loader PyTorch au format YOLO sur disque.

    Args:
        loader (tuple): Loader retourné par `load_neu_dataset()` ou `augmenter_dataset()`.
        dossier_sortie (Path): Dossier racine où créer `images/`, `labels/` et `data.yaml`.

    Returns:
        Path: Chemin vers le fichier `data.yaml` généré.
    """
    if dossier_sortie.exists():
        shutil.rmtree(dossier_sortie)

    splits: dict[str, DataLoader] = loader[0]
    id_vers_nom = _extraire_noms_classes(loader, splits["train"].dataset)

    # Remapping garanti 0..N-1 pour YOLO (même si le dataset d'origine est indexé à partir de 1)
    cles_triees = sorted(id_vers_nom.keys())
    raw_vers_yolo: dict[int | str, int] = {k: i for i, k in enumerate(cles_triees)}
    for k, nom in id_vers_nom.items():
        raw_vers_yolo[nom] = raw_vers_yolo[k]
    noms_yolo: dict[int, str] = {i: id_vers_nom[k] for i, k in enumerate(cles_triees)}

    for nom_split, split_loader in splits.items():
        dossier_img = dossier_sortie / "images" / nom_split
        dossier_lbl = dossier_sortie / "labels" / nom_split
        dossier_img.mkdir(parents=True, exist_ok=True)
        dossier_lbl.mkdir(parents=True, exist_ok=True)

        ds = split_loader.dataset
        for idx in range(len(ds)):
            img, target = ds[idx]
            h, w = img.shape[-2], img.shape[-1]

            _tensor_vers_pil(img).save(dossier_img / f"{nom_split}_{idx:05d}.png")

            boites = target["boxes"]
            labels = target["labels"]
            if isinstance(labels, torch.Tensor):
                labels = labels.detach().cpu().tolist()

            lignes = []
            for boite, label in zip(boites, labels):
                if label not in raw_vers_yolo:
                    nouvel_id = len(noms_yolo)
                    raw_vers_yolo[label] = nouvel_id
                    noms_yolo[nouvel_id] = str(label)
                classe_yolo = raw_vers_yolo[label]

                x1, y1, x2, y2 = (float(c) for c in boite)
                xc = float(np.clip(((x1 + x2) / 2.0) / w, 0.0, 1.0))
                yc = float(np.clip(((y1 + y2) / 2.0) / h, 0.0, 1.0))
                bw = float(np.clip((x2 - x1) / w, 0.0, 1.0))
                bh = float(np.clip((y2 - y1) / h, 0.0, 1.0))
                if bw > 0.0 and bh > 0.0:
                    lignes.append(f"{classe_yolo} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")

            (dossier_lbl / f"{nom_split}_{idx:05d}.txt").write_text(
                "\n".join(lignes) + ("\n" if lignes else ""),
                encoding="utf-8",
            )

    data_yaml = dossier_sortie / "data.yaml"
    config_yolo = {
        "path": str(dossier_sortie.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": noms_yolo,
    }
    with data_yaml.open("w", encoding="utf-8") as f:
        yaml.safe_dump(config_yolo, f, sort_keys=False, allow_unicode=True)

    LOGGER.info("Dataset YOLO exporté dans %s (%d classes).", dossier_sortie, len(noms_yolo))
    return data_yaml
