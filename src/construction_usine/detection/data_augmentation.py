import copy
import logging
import shutil
from pathlib import Path
import gc
import time
import numpy as np
import torch
import yaml
from PIL import Image
from torch.utils.data import ConcatDataset, Dataset
from torchvision import tv_tensors
from torchvision.transforms.v2 import functional as F
from ultralytics import YOLO

from construction_usine.data_loader.data_controller import DataLoader, load_imbalanced_neu
from construction_usine.data_loader.objects.DataSampler import DataSampler
from construction_usine.detection.metriques import evaluer_detections
from construction_usine.tools.config import ROOT, ConfigController
from construction_usine.detection.yolo_sam_pipeline import evaluer_ap_par_classe

LOGGER = logging.getLogger(__name__)

def _get_cfg() -> dict:
    """Retourne le dictionnaire de configuration déjà initialisé."""
    return ConfigController.get_config().cfg

def dossier_run(nom_run: str = "neu_yolov8n") -> Path:
    """Retourne le dossier de sauvegarde d'un entraînement YOLO."""
    cfg = _get_cfg()
    return ROOT / cfg["local_paths"]["processed_dir"] / "yolo_runs" / nom_run

class _DatasetMemoire(Dataset):
    """Dataset PyTorch minimal stockant les paires (image, target) augmentées."""

    def __init__(self, echantillons: list[tuple[tv_tensors.Image, dict]]) -> None:
        self._echantillons = echantillons

    def __len__(self) -> int:
        return len(self._echantillons)

    def __getitem__(self, idx: int) -> tuple[tv_tensors.Image, dict]:
        return self._echantillons[idx]

def _appliquer_geom(
    img: tv_tensors.Image,
    boites: tv_tensors.BoundingBoxes,
    op: str,
) -> tuple[tv_tensors.Image, tv_tensors.BoundingBoxes]:
    """Applique une transformation géométrique à un tv_tensors.Image et ses boîtes XYXY."""
    h, w = img.shape[-2], img.shape[-1]
    nouveau_canvas = (h, w)

    if op == "flip_h":
        img_aug = torch.flip(img, dims=[-1])
    elif op == "flip_v":
        img_aug = torch.flip(img, dims=[-2])
    elif op == "rot_90":
        img_aug = torch.rot90(img, k=1, dims=[-2, -1])
        nouveau_canvas = (w, h)
    elif op == "rot_180":
        img_aug = torch.rot90(img, k=2, dims=[-2, -1])
    elif op == "rot_270":
        img_aug = torch.rot90(img, k=3, dims=[-2, -1])
        nouveau_canvas = (w, h)
    else:
        return tv_tensors.Image(img.clone()), tv_tensors.BoundingBoxes(
            boites.clone(), format=boites.format, canvas_size=boites.canvas_size
        )

    if boites.numel() == 0:
        boites_aug = boites.clone()
    else:
        x1, y1, x2, y2 = boites.unbind(-1)
        if op == "flip_h":
            coords = (w - x2, y1, w - x1, y2)
        elif op == "flip_v":
            coords = (x1, h - y2, x2, h - y1)
        elif op == "rot_90":
            coords = (y1, w - x2, y2, w - x1)
        elif op == "rot_180":
            coords = (w - x2, h - y2, w - x1, h - y1)
        else:  # rot_270
            coords = (h - y2, x1, h - y1, x2)
        boites_aug = torch.stack(coords, dim=-1)

    return (
        tv_tensors.Image(img_aug),
        tv_tensors.BoundingBoxes(
            boites_aug,
            format=tv_tensors.BoundingBoxFormat.XYXY,
            canvas_size=nouveau_canvas,
        ),
    )

def _resoudre_classe_id(loader: tuple, dataset: Dataset, classe: str) -> int | None:
    """Résout le nom de classe vers son ID réel dans target['labels']."""
    sources = list(loader[1:]) if isinstance(loader, (tuple, list)) else []
    ds = dataset
    while ds is not None:
        for attr in ("class_to_idx", "idx_to_class", "label_map", "classes"):
            if hasattr(ds, attr):
                sources.append(getattr(ds, attr))
        ds = getattr(ds, "dataset", None)

    # 1. Priorité aux dictionnaires explicites {nom: id} ou {id: nom}
    for src in sources:
        if isinstance(src, dict):
            if classe in src and isinstance(src[classe], int):
                return src[classe]
            for k, v in src.items():
                if v == classe and isinstance(k, int):
                    return k

    # 2. Repli sur une liste/tuple de noms (en vérifiant si les labels commencent à 1)
    for src in sources:
        if isinstance(src, (list, tuple)) and classe in src:
            idx = src.index(classe)
            # Si la liste ne contient pas 'background' mais que le max des labels == len(src),
            # alors les classes sont indexées de 1 à N (0 réservé au fond).
            noms_min = [str(x).lower() for x in src]
            if "background" not in noms_min and "__background__" not in noms_min:
                label_min = min(
                    int(dataset[i][1]["labels"].min())
                    for i in range(min(50, len(dataset)))
                    if len(dataset[i][1]["labels"]) > 0
                )
                if label_min >= 1:
                    return idx + 1
            return idx

    return None

def _contient_classe(
    target: dict, classe_a_augmenter: str, classe_id: int | None
) -> bool:
    """Indique si le dictionnaire d'annotations contient la classe cible."""
    labels = target.get("labels")
    if labels is None:
        return False
    if isinstance(labels, torch.Tensor):
        if classe_id is None:
            raise ValueError(
                f"Impossible de convertir '{classe_a_augmenter}' en identifiant entier "
                f"pour comparer avec target['labels'] ({labels})."
            )
        return bool((labels == classe_id).any().item())
    return classe_a_augmenter in labels or (
        classe_id is not None and classe_id in labels
    )

# def augmenter_dataset(
#     loader: tuple,
#     classe_a_augmenter: str,
#     nb_copies: int = 3,
# ) -> tuple:
#     """Retourne un nouveau loader enrichi par augmentation sur une classe cible.

#     Le loader d'entrée n'est pas modifié.

#     Args:
#         loader (tuple): Résultat de `load_neu_dataset()` contenant le dict des splits en index 0.
#         classe_a_augmenter (str): Nom de la classe à augmenter (ex. "pitted_surface").
#         nb_copies (int, optional): Nombre de variantes générées par image cible. Defaults to 3.

#     Returns:
#         tuple: Nouveau loader dont seul le split "train" est augmenté.
#     """
#     train_loader: DataLoader = loader[0]["train"]

#     if nb_copies <= 0:
#         splits = {**loader[0]}
#         return (splits, *loader[1:]) if isinstance(loader, tuple) else [splits, *loader[1:]]

#     rng = np.random.default_rng()
#     ops_geom = ("flip_h", "flip_v", "rot_90", "rot_180", "rot_270")
#     classe_id = _resoudre_classe_id(loader, train_loader.dataset, classe_a_augmenter)

#     nouvelles_donnees: list[tuple[tv_tensors.Image, dict]] = []

#     for idx in range(len(train_loader.dataset)):
#         img_base, item = train_loader.dataset[idx]
#         if not _contient_classe(item, classe_a_augmenter, classe_id):
#             continue

#         if item == classe_a_augmenter:
#             boites = item["boxes"]
#             for _ in range(nb_copies):
#                 op = str(rng.choice(ops_geom))
#                 img_aug, boites_aug = _appliquer_geom(img_base, boites, op)
#                 img_aug = F.adjust_brightness(img_aug, float(rng.uniform(0.8, 1.2)))
#                 img_aug = F.adjust_contrast(img_aug, float(rng.uniform(0.8, 1.25)))

#                 nouvel_item = {
#                     k: v.clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v)
#                     for k, v in item.items()
#                 }
#                 nouvel_item["boxes"] = boites_aug
#                 nouvelles_donnees.append((tv_tensors.Image(img_aug), nouvel_item))

#     dataset_augmente = ConcatDataset(
#         [train_loader.dataset, _DatasetMemoire(nouvelles_donnees)]
#     )
#     nouveau_train_loader = DataLoader(
#         dataset_augmente,
#         batch_size=train_loader.batch_size,
#         shuffle=True,
#         num_workers=train_loader.num_workers,
#         collate_fn=train_loader.collate_fn,
#         pin_memory=train_loader.pin_memory,
#         drop_last=train_loader.drop_last,
#     )

#     splits_augmentes = {**loader[0], "train": nouveau_train_loader}
#     loader_augmente = (
#         (splits_augmentes, *loader[1:])
#         if isinstance(loader, tuple)
#         else [splits_augmentes, *loader[1:]]
#     )

#     LOGGER.info(
#         "Classe '%s' augmentée : +%d images ajoutées (train total : %d).",
#         classe_a_augmenter,
#         len(nouvelles_donnees),
#         len(dataset_augmente),
#     )
#     return loader_augmente

def augmenter_dataset(
    loader: tuple,
    classe_a_augmenter: str,
    nb_copies: int = 3,
) -> tuple:
    """Retourne un nouveau loader enrichi par augmentation sur une classe cible.

    Le loader d'entrée n'est pas modifié.

    Args:
        loader (tuple): Résultat de `load_neu_dataset()` (`(splits_dict, ...)`).
        classe_a_augmenter (str): Nom de la classe à augmenter (ex. "pitted_surface").
        nb_copies (int, optional): Nombre de variantes générées par image cible. Defaults to 3.

    Returns:
        tuple: Nouveau loader dont seul le split "train" est augmenté.
    """
    splits, *reste = loader
    train_loader: DataLoader = splits["train"]

    if nb_copies <= 0:
        return ({**splits}, *reste)

    dataset_train = train_loader.dataset
    classe_id = _resoudre_classe_id(loader, dataset_train, classe_a_augmenter)
    rng = np.random.default_rng()
    ops_geom = ("flip_h", "flip_v", "rot_90", "rot_180", "rot_270")
    nouvelles_donnees: list[tuple[tv_tensors.Image, dict]] = []
    
    for idx in range(len(dataset_train)):
        img_base, item = dataset_train[idx]
        if not _contient_classe(item, classe_a_augmenter, classe_id):
            continue

        for _ in range(nb_copies):
            op = str(rng.choice(ops_geom))
            img_aug, boites_aug = _appliquer_geom(img_base, item["boxes"], op)
            img_aug = F.adjust_brightness(img_aug, float(rng.uniform(0.8, 1.2)))
            img_aug = F.adjust_contrast(img_aug, float(rng.uniform(0.8, 1.25)))

            nouvel_item = {
                k: v.clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v)
                for k, v in item.items()
                if k != "boxes"
            }
            nouvel_item["boxes"] = boites_aug
            nouvelles_donnees.append((tv_tensors.Image(img_aug), nouvel_item))

    if not nouvelles_donnees:
        LOGGER.warning("Aucune image trouvée pour la classe '%s'.", classe_a_augmenter)
        return ({**splits}, *reste)

    dataset_augmente = ConcatDataset([dataset_train, _DatasetMemoire(nouvelles_donnees)])
    nouveau_train_loader = DataLoader(
        dataset_augmente,
        batch_size=train_loader.batch_size,
        shuffle=True,
        num_workers=train_loader.num_workers,
        collate_fn=train_loader.collate_fn,
        pin_memory=train_loader.pin_memory,
        drop_last=train_loader.drop_last,
    )

    LOGGER.info(
        "Classe '%s' (id=%s) : %d images sources -> +%d images ajoutées (train total : %d).",
        classe_a_augmenter,
        classe_id,
        len(nouvelles_donnees) // nb_copies,
        len(nouvelles_donnees),
        len(dataset_augmente),
    )
    return ({**splits, "train": nouveau_train_loader}, *reste)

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
    loader_base = augmenter_dataset(load_imbalanced_neu(sampler=DataSampler.by_counts({"pitted_surface": 15})), classe_a_augmenter)
    if loader_base is None:
        raise RuntimeError("Impossible de charger le dataset de base.")

    loader_augmente = augmenter_dataset(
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

def afficher_metriques(res: dict, duree_moy : int) -> None:

    print(f"mAP@50    : {res['map50']:.4f}")
    print(f"mAP@50-95 : {res['map50_95']:.4f}\n")
    print(f"temps d'inférence : {duree_moy:2e}\n")

    lignes = sorted(res.get("par_classe", []), key=lambda x: x["ap50"], reverse=True)
    if not lignes:
        return

    largeur = max(len("Classe"), *(len(c["classe"]) for c in lignes))
    entete = f"{'Classe':<{largeur}} | {'mAP@50':>10} | {'mAP@50-95':>10} | {'Écart loc.':>10}"

    print(entete)
    print("-" * len(entete))
    for c in lignes:
        print(
            f"{c['classe']:<{largeur}} | "
            f"{c['ap50']:>10.4f} | "
            f"{c['ap50_95']:>10.4f} | "
            f"{c['ecart_localisation']:>10.4f}"
        )