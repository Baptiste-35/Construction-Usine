import json
import logging
import shutil
import time
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw
from ultralytics import SAM, YOLO

from construction_usine.data_loader.data_controller import load_neu_dataset
from construction_usine.detection.metriques import evaluer_detections
from construction_usine.tools.config import ROOT, ConfigController

LOGGER = logging.getLogger(__name__)


def _get_cfg() -> dict:
    """Retourne le dictionnaire de configuration déjà initialisé.

    Returns:
        dict: Configuration globale issue de ConfigController.
    """
    return ConfigController.get_config().cfg


def dossier_modeles() -> Path:
    """Retourne (et crée si besoin) le dossier de stockage des modèles.

    Returns:
        Path: Chemin vers le dossier models à la racine du projet.
    """
    cfg = _get_cfg()
    chemin = ROOT / cfg["local_paths"].get("models_dir", "models")
    chemin.mkdir(parents=True, exist_ok=True)
    return chemin


def _chemin_modele_base(nom_ou_chemin: str) -> Path:
    """Résout un nom de poids pré-entraîné vers le dossier models/.

    Args:
        nom_ou_chemin (str): Nom de fichier (ex. yolov8n.pt) ou chemin explicite.

    Returns:
        Path: Chemin cible sous models/ si seul le nom est fourni, sinon le chemin tel quel.
    """
    p = Path(nom_ou_chemin)
    if not p.is_absolute() and len(p.parts) == 1:
        return dossier_modeles() / p.name
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def dossier_run(nom_run: str = "neu_yolov8n") -> Path:
    """Retourne le dossier de sauvegarde d'un entraînement YOLO sous models/.

    Args:
        nom_run (str, optional): Nom du dossier d'entraînement.

    Returns:
        Path: Chemin vers le dossier du run.
    """
    return dossier_modeles() / "yolo_runs" / nom_run


def boite_xyxy_vers_yolo(
    boite: list[float] | np.ndarray, largeur: float, hauteur: float
) -> tuple[float, float, float, float]:
    """Convertit une boîte [x1, y1, x2, y2] en coordonnées YOLO normalisées.

    Args:
        boite (list[float] | np.ndarray): Coordonnées pixels [x1, y1, x2, y2].
        largeur (float): Largeur de l'image en pixels.
        hauteur (float): Hauteur de l'image en pixels.

    Returns:
        tuple[float, float, float, float]: Quadruplet (cx, cy, bw, bh) dans [0, 1].

    Raises:
        ValueError: Si les dimensions sont nulles/négatives ou la boîte invalide.
    """
    if largeur <= 0 or hauteur <= 0:
        raise ValueError("La largeur et la hauteur de l'image doivent être strictement positives.")
    x1 = max(0.0, float(boite[0]))
    y1 = max(0.0, float(boite[1]))
    x2 = min(float(largeur), float(boite[2]))
    y2 = min(float(hauteur), float(boite[3]))
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"Boîte invalide après recadrage : {boite}.")
    return ((x1 + x2) / 2.0) / largeur, ((y1 + y2) / 2.0) / hauteur, (x2 - x1) / largeur, (y2 - y1) / hauteur


def ligne_yolo_vers_xyxy(ligne: str, largeur: float, hauteur: float) -> tuple[int, list[float]]:
    """Parse une ligne d'annotation YOLO en (classe_id, [x1, y1, x2, y2]).

    Args:
        ligne (str): Ligne au format 'cls_id cx cy bw bh'.
        largeur (float): Largeur de l'image en pixels.
        hauteur (float): Hauteur de l'image en pixels.

    Returns:
        tuple[int, list[float]]: Identifiant de classe et coordonnées pixels.

    Raises:
        ValueError: Si la ligne ne contient pas exactement 5 champs.
    """
    parts = ligne.strip().split()
    if len(parts) != 5:
        raise ValueError(f"Format YOLO invalide (5 champs attendus) : {ligne!r}")
    cls_id = int(parts[0])
    cx, cy, bw, bh = map(float, parts[1:])
    return cls_id, [
        (cx - bw / 2.0) * largeur,
        (cy - bh / 2.0) * hauteur,
        (cx + bw / 2.0) * largeur,
        (cy + bh / 2.0) * hauteur,
    ]


def _resoudre_chemin_image(record: dict, dataset_dir: Path) -> Path:
    """Résout le chemin source d'une image depuis un enregistrement NEU-DET.

    Args:
        record (dict): Enregistrement issu de NEUDETDataset.records.
        dataset_dir (Path): Racine locale du dataset NEU-DET.

    Returns:
        Path: Chemin existant vers l'image brute.
    """
    chemin = dataset_dir / record["image_path"]
    if chemin.exists():
        return chemin
    return dataset_dir / "IMAGES" / f"{record['image_id']}.jpg"


def _ecrire_enregistrement_yolo(
    record: dict,
    classes: list[str],
    dataset_dir: Path,
    dir_img: Path,
    dir_lbl: Path,
) -> None:
    """Copie une image brute et écrit son fichier label YOLO (indices 0..N-1).

    Args:
        record (dict): Enregistrement contenant image_id, width, height, boxes et labels.
        classes (list[str]): Liste ordonnée des classes (0-indexée).
        dataset_dir (Path): Racine locale du dataset NEU-DET.
        dir_img (Path): Dossier cible des images du split.
        dir_lbl (Path): Dossier cible des labels du split.
    """
    src_img = _resoudre_chemin_image(record, dataset_dir)
    largeur, hauteur = float(record["width"]), float(record["height"])
    lignes = []
    for boite, nom_classe in zip(record["boxes"], record["labels"], strict=True):
        try:
            cx, cy, bw, bh = boite_xyxy_vers_yolo(boite, largeur, hauteur)
        except ValueError:
            continue
        cls_id = classes.index(nom_classe)
        lignes.append(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    shutil.copy2(src_img, dir_img / f"{record['image_id']}{src_img.suffix}")
    (dir_lbl / f"{record['image_id']}.txt").write_text("\n".join(lignes) + ("\n" if lignes else ""), encoding="utf-8")


def _convertir_split_yolo(loader, classes: list[str], yolo_dir: Path, split: str) -> None:
    """Exporte un split au format YOLO depuis dataset.records (sans transformations aléatoires).

    Args:
        loader: DataLoader contenant un NEUDETDataset.
        classes (list[str]): Liste ordonnée des classes (0-indexée).
        yolo_dir (Path): Dossier racine du dataset YOLO.
        split (str): Nom du split ('train', 'val' ou 'test').
    """
    dir_img = yolo_dir / "images" / split
    dir_lbl = yolo_dir / "labels" / split
    dir_img.mkdir(parents=True, exist_ok=True)
    dir_lbl.mkdir(parents=True, exist_ok=True)
    dataset = loader.dataset
    for record in dataset.records:
        _ecrire_enregistrement_yolo(record, classes, Path(dataset.dataset_dir), dir_img, dir_lbl)


def _ecrire_config_yaml(yolo_dir: Path, classes: list[str]) -> Path:
    """Écrit le fichier config.yaml attendu par Ultralytics.

    Args:
        yolo_dir (Path): Dossier racine du dataset YOLO.
        classes (list[str]): Liste ordonnée des classes.

    Returns:
        Path: Chemin vers le fichier config.yaml créé.
    """
    contenu = {
        "path": str(yolo_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": dict(enumerate(classes)),
    }
    config_yaml = yolo_dir / "config.yaml"
    config_yaml.write_text(yaml.safe_dump(contenu, sort_keys=False), encoding="utf-8")
    return config_yaml


def _lire_infos_yolo(yolo_dir: Path, config_yaml: Path) -> tuple[dict[str, list[Path]], list[str]]:
    """Lit les chemins d'images par split et les classes depuis config.yaml.

    Args:
        yolo_dir (Path): Dossier racine du dataset YOLO.
        config_yaml (Path): Chemin vers config.yaml.

    Returns:
        tuple[dict[str, list[Path]], list[str]]: Images par split et liste des classes.
    """
    data = yaml.safe_load(config_yaml.read_text(encoding="utf-8"))
    names = data["names"]
    classes = [names[i] for i in sorted(names)] if isinstance(names, dict) else list(names)
    splits = {s: sorted((yolo_dir / "images" / s).glob("*")) for s in ("train", "val", "test")}
    return splits, classes


def preparer_dataset_yolo(forcer: bool = False) -> tuple[Path, dict[str, list[Path]], list[str]]:
    """Exporte NEU-DET au format YOLO à partir de load_neu_dataset().

    Args:
        forcer (bool, optional): Regénère l'export même si config.yaml existe.

    Returns:
        tuple[Path, dict[str, list[Path]], list[str]]: Chemin YAML, images par split et classes.
    """
    cfg = _get_cfg()
    yolo_dir = ROOT / cfg["local_paths"]["processed_dir"] / "neu_yolo"
    config_yaml = yolo_dir / "config.yaml"
    if forcer or not config_yaml.exists():
        LOGGER.info("Export depuis load_neu_dataset() vers le format YOLO dans %s", yolo_dir)
        loaders, classes = load_neu_dataset()
        for split in ("train", "val", "test"):
            _convertir_split_yolo(loaders[split], classes, yolo_dir, split)
        _ecrire_config_yaml(yolo_dir, classes)
    splits, classes = _lire_infos_yolo(yolo_dir, config_yaml)
    return config_yaml, splits, classes


def lire_annotations_yolo(image_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Lit le .txt YOLO associé à une image et renvoie les boîtes en pixels.

    Args:
        image_path (Path): Chemin vers l'image d'un split YOLO.

    Returns:
        tuple[np.ndarray, np.ndarray]: Tableau (N, 4) xyxy et tableau (N,) d'indices de classes.
    """
    lbl_path = image_path.parent.parent.parent / "labels" / image_path.parent.name / f"{image_path.stem}.txt"
    with Image.open(image_path) as im:
        largeur, hauteur = im.size
    boites, classes = [], []
    if lbl_path.exists():
        for line in lbl_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            cls_id, coords = ligne_yolo_vers_xyxy(line, largeur, hauteur)
            boites.append(coords)
            classes.append(cls_id)
    if not boites:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=int)
    return np.array(boites, dtype=np.float32), np.array(classes, dtype=int)


def _params_entrainement(config_yaml: Path, run_dir: Path, epochs: int, imgsz: int, nom_run: str, seed: int) -> dict:
    """Construit le dictionnaire d'hyperparamètres Ultralytics pour NEU-DET.

    Args:
        config_yaml (Path): Fichier YAML du dataset YOLO.
        run_dir (Path): Dossier du run d'entraînement.
        epochs (int): Nombre d'époques.
        imgsz (int): Taille d'image d'entrée.
        nom_run (str): Nom du run.
        seed (int): Graine aléatoire.

    Returns:
        dict: Paramètres transmis à YOLO.train().
    """
    return {
        "data": str(config_yaml),
        "epochs": epochs,
        "patience": 12,
        "imgsz": imgsz,
        "batch": 16,
        "workers": 0,
        "plots": True,
        "amp": False,
        "seed": seed,
        "hsv_h": 0.0,
        "hsv_s": 0.0,
        "hsv_v": 0.25,
        "flipud": 0.5,
        "fliplr": 0.5,
        "degrees": 10.0,
        "mosaic": 0.5,
        "project": str(run_dir.parent),
        "name": nom_run,
        "exist_ok": True,
        "verbose": True,
    }


def entrainer_yolo_neu(
    epochs: int = 40, imgsz: int = 320, modele_base: str = "yolov8n.pt", nom_run: str = "neu_yolov8n"
) -> Path:
    """Entraîne YOLOv8 sur NEU-DET et sauvegarde best.pt.

    Args:
        epochs (int, optional): Nombre d'époques maximal.
        imgsz (int, optional): Résolution d'entraînement.
        modele_base (str, optional): Poids pré-entraînés de départ.
        nom_run (str, optional): Nom du dossier de sortie.

    Returns:
        Path: Chemin vers le fichier best.pt généré.
    """
    cfg = _get_cfg()
    config_yaml, _, _ = preparer_dataset_yolo()
    run_dir = dossier_run(nom_run)
    params = _params_entrainement(config_yaml, run_dir, epochs, imgsz, nom_run, cfg["App"]["datasets"]["seed"])
    modele = YOLO(str(_chemin_modele_base(modele_base)))
    t0 = time.perf_counter()
    modele.train(**params)
    duree = time.perf_counter() - t0
    (run_dir / "duree.txt").write_text(f"{duree:.1f}", encoding="utf-8")
    return run_dir / "weights" / "best.pt"


def charger_modele_neu(nom_run: str = "neu_yolov8n") -> YOLO:
    """Charge les poids entraînés best.pt d'un run YOLO.

    Args:
        nom_run (str, optional): Nom du dossier du run.

    Returns:
        YOLO: Modèle Ultralytics chargé.

    Raises:
        FileNotFoundError: Si le fichier best.pt n'existe pas.
    """
    poids = dossier_run(nom_run) / "weights" / "best.pt"
    if not poids.exists():
        raise FileNotFoundError(f"Poids introuvables : {poids}. Lancez entrainer_yolo_neu() d'abord.")
    return YOLO(str(poids))


def predictions_yolo(
    modele: YOLO, images: list[Path], conf: float = 0.01, imgsz: int = 320
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Exécute la prédiction YOLO sur une liste d'images.

    Args:
        modele (YOLO): Modèle YOLO chargé.
        images (list[Path]): Chemins des images à évaluer.
        conf (float, optional): Seuil de confiance minimal.
        imgsz (int, optional): Taille d'inférence.

    Returns:
        list[tuple[np.ndarray, np.ndarray, np.ndarray]]: Liste de (boites_xyxy, scores, classes).
    """
    sorties = []
    for p in images:
        res = modele.predict(str(p), conf=conf, imgsz=imgsz, verbose=False)[0]
        sorties.append(
            (res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy(), res.boxes.cls.cpu().numpy().astype(int))
        )
    return sorties


def evaluer_ap_par_classe(modele: YOLO, split: str = "test", imgsz: int = 320) -> dict:
    """Calcule mAP@0.5, mAP@0.5:0.95 et le détail par classe.

    Args:
        modele (YOLO): Modèle YOLO chargé.
        split (str, optional): Split évalué ('val' ou 'test').
        imgsz (int, optional): Résolution d'évaluation.

    Returns:
        dict: Dictionnaire contenant map50, map50_95 et par_classe.
    """
    config_yaml, _, classes = preparer_dataset_yolo()
    res = modele.val(data=str(config_yaml), split=split, imgsz=imgsz, workers=0, plots=False, verbose=False)
    par_classe = [
        {
            "classe": classes[int(c)],
            "ap50": float(res.box.ap50[k]),
            "ap50_95": float(res.box.ap[k]),
            "ecart_localisation": float(res.box.ap50[k] - res.box.ap[k]),
        }
        for k, c in enumerate(res.box.ap_class_index)
    ]
    return {"map50": float(res.box.map50), "map50_95": float(res.box.map), "par_classe": par_classe}


def _evaluer_classe_au_seuil(preds_brutes, verites, c_idx: int, seuil: float, seuil_iou: float) -> tuple[int, int, int]:
    """Cumule (tp, fp, fn) d'une classe sur toutes les images à un seuil donné.

    Args:
        preds_brutes (list): Sorties de predictions_yolo().
        verites (list): Sorties de lire_annotations_yolo().
        c_idx (int): Indice de la classe.
        seuil (float): Seuil de confiance appliqué.
        seuil_iou (float): Seuil d'IoU pour valider un vrai positif.

    Returns:
        tuple[int, int, int]: Triplet (tp, fp, fn).
    """
    tp, fp, fn = 0, 0, 0
    for (b_p, s_p, k_p), (vb, vc) in zip(preds_brutes, verites, strict=True):
        preds_img = [(b, s) for b, s, k in zip(b_p, s_p, k_p, strict=True) if k == c_idx and s >= seuil]
        res = evaluer_detections(preds_img, list(vb[vc == c_idx]), seuil_iou=seuil_iou)
        tp += int(res["tp"])
        fp += int(res["fp"])
        fn += int(res["fn"])
    return tp, fp, fn


def _calculer_courbe_val(
    preds_val, verites_val, nb_classes: int, seuil_iou: float, cout_fn: float, cout_fp: float
) -> dict:
    """Calcule précision, rappel, F1 et coût sur la validation selon le seuil.

    Args:
        preds_val (list): Prédictions brutes sur la validation.
        verites_val (list): Vérités terrain sur la validation.
        nb_classes (int): Nombre de classes du dataset.
        seuil_iou (float): Seuil d'IoU.
        cout_fn (float): Poids d'un faux négatif.
        cout_fp (float): Poids d'un faux positif.

    Returns:
        dict: Courbes indexées par seuil, precision, rappel, f1 et cout.
    """
    seuils = list(np.round(np.arange(0.05, 0.96, 0.05), 2))
    precisions, rappels, f1s, couts = [], [], [], []
    for s_conf in seuils:
        totaux = [_evaluer_classe_au_seuil(preds_val, verites_val, c, s_conf, seuil_iou) for c in range(nb_classes)]
        tp, fp, fn = (sum(col) for col in zip(*totaux, strict=True))
        p = tp / max(1, tp + fp)
        r = tp / max(1, tp + fn)
        f1s.append(2 * p * r / (p + r) if (p + r) > 0 else 0.0)
        precisions.append(p)
        rappels.append(r)
        couts.append(cout_fn * fn + cout_fp * fp)
    return {"seuil": seuils, "precision": precisions, "rappel": rappels, "f1": f1s, "cout": couts}


def _mesurer_split_au_seuil(
    preds_brutes, verites, classes: list[str], seuil: float, seuil_iou: float, cout_fn: float, cout_fp: float
) -> dict:
    """Mesure les métriques globales et par classe pour un seuil fixé.

    Args:
        preds_brutes (list): Prédictions brutes du split.
        verites (list): Vérités terrain du split.
        classes (list[str]): Liste ordonnée des classes.
        seuil (float): Seuil de confiance retenu.
        seuil_iou (float): Seuil d'IoU.
        cout_fn (float): Poids d'un faux négatif.
        cout_fp (float): Poids d'un faux positif.

    Returns:
        dict: Résumé global et détail par classe.
    """
    tp_t, fp_t, fn_t = 0, 0, 0
    par_classe = {}
    for c_idx, nom_c in enumerate(classes):
        tp_c, fp_c, fn_c = _evaluer_classe_au_seuil(preds_brutes, verites, c_idx, seuil, seuil_iou)
        tp_t, fp_t, fn_t = tp_t + tp_c, fp_t + fp_c, fn_t + fn_c
        p_c, r_c = tp_c / max(1, tp_c + fp_c), tp_c / max(1, tp_c + fn_c)
        f1_c = 2 * p_c * r_c / (p_c + r_c) if (p_c + r_c) > 0 else 0.0
        par_classe[nom_c] = {"precision": p_c, "rappel": r_c, "f1": f1_c, "tp": tp_c, "fp": fp_c, "fn": fn_c}
    p_g, r_g = tp_t / max(1, tp_t + fp_t), tp_t / max(1, tp_t + fn_t)
    f1_g = 2 * p_g * r_g / (p_g + r_g) if (p_g + r_g) > 0 else 0.0
    return {
        "seuil": seuil,
        "precision": p_g,
        "rappel": r_g,
        "f1": f1_g,
        "tp": tp_t,
        "fp": fp_t,
        "fn": fn_t,
        "cout_total": cout_fn * fn_t + cout_fp * fp_t,
        "par_classe": par_classe,
    }


def analyser_seuils_et_tester(
    modele: YOLO, imgsz: int = 320, seuil_iou: float = 0.5, cout_fn: float = 5.0, cout_fp: float = 1.0
) -> dict:
    """Choisit les seuils optimaux sur la validation puis les mesure sur le test.

    Args:
        modele (YOLO): Modèle YOLO chargé.
        imgsz (int, optional): Taille d'inférence.
        seuil_iou (float, optional): Seuil d'IoU minimal.
        cout_fn (float, optional): Poids d'un faux négatif.
        cout_fp (float, optional): Poids d'un faux positif.

    Returns:
        dict: Courbes de validation, seuils choisis, scores test et latence moyenne.
    """
    _, splits, classes = preparer_dataset_yolo()
    preds_val = predictions_yolo(modele, splits["val"], conf=0.01, imgsz=imgsz)
    verites_val = [lire_annotations_yolo(p) for p in splits["val"]]
    courbe_val = _calculer_courbe_val(preds_val, verites_val, len(classes), seuil_iou, cout_fn, cout_fp)
    seuil_f1_max = float(courbe_val["seuil"][int(np.argmax(courbe_val["f1"]))])
    seuil_cout_min = float(courbe_val["seuil"][int(np.argmin(courbe_val["cout"]))])
    t0 = time.perf_counter()
    preds_test = predictions_yolo(modele, splits["test"], conf=0.01, imgsz=imgsz)
    latence_ms = (time.perf_counter() - t0) * 1000 / max(1, len(splits["test"]))
    verites_test = [lire_annotations_yolo(p) for p in splits["test"]]
    return {
        "courbe_val": courbe_val,
        "cout_fn": cout_fn,
        "cout_fp": cout_fp,
        "seuil_f1_max": seuil_f1_max,
        "seuil_cout_min": seuil_cout_min,
        "test_seuil_f1_max": _mesurer_split_au_seuil(
            preds_test, verites_test, classes, seuil_f1_max, seuil_iou, cout_fn, cout_fp
        ),
        "test_seuil_cout_min": _mesurer_split_au_seuil(
            preds_test, verites_test, classes, seuil_cout_min, seuil_iou, cout_fn, cout_fp
        ),
        "latence_yolo_ms": latence_ms,
    }


def dessiner_boites_pil(
    img_pil: Image.Image,
    boites: np.ndarray,
    cls_ids: np.ndarray,
    scores: np.ndarray,
    classes: list[str] | dict[int, str],
) -> Image.Image:
    """Dessine les boîtes et scores YOLO sur une copie de l'image PIL.

    Args:
        img_pil (Image.Image): Image source.
        boites (np.ndarray): Coordonnées xyxy (N, 4).
        cls_ids (np.ndarray): Indices de classes (N,).
        scores (np.ndarray): Scores de confiance (N,).
        classes (list[str] | dict[int, str]): Correspondance indice vers nom de classe.

    Returns:
        Image.Image: Nouvelle image annotée.
    """
    out = img_pil.copy()
    draw = ImageDraw.Draw(out)
    for b, c, s in zip(boites, cls_ids, scores, strict=True):
        x1, y1, x2, y2 = map(float, b)
        draw.rectangle([x1, y1, x2, y2], outline=(255, 50, 50), width=2)
        draw.text((x1 + 2, max(0.0, y1 - 12)), f"{classes[int(c)]} {s:.2f}", fill=(255, 50, 50))
    return out


def visualiser_predictions_image(
    chemin_image: str | Path,
    modele_yolo: YOLO | None = None,
    conf: float = 0.30,
    imgsz: int = 320,
    nom_run: str = "neu_yolov8n",
) -> Image.Image:
    """Prédit les défauts d'une image et renvoie l'image annotée de ses boîtes YOLO.

    Args:
        chemin_image (str | Path): Chemin vers l'image à analyser.
        modele_yolo (YOLO | None, optional): Modèle chargé (sinon charge `nom_run`).
        conf (float, optional): Seuil de confiance minimal.
        imgsz (int, optional): Taille d'inférence YOLO.
        nom_run (str, optional): Nom du run utilisé si `modele_yolo` vaut None.

    Returns:
        Image.Image: Image RGB avec les boîtes YOLO dessinées.

    Raises:
        FileNotFoundError: Si l'image ou les poids du modèle sont introuvables.
    """
    chemin = Path(chemin_image)
    if not chemin.exists():
        raise FileNotFoundError(f"Image introuvable : {chemin}")
    modele = modele_yolo if modele_yolo is not None else charger_modele_neu(nom_run)
    pil_img = Image.open(chemin).convert("RGB")
    pred = modele.predict(pil_img, conf=conf, imgsz=imgsz, verbose=False)[0]
    boites, cls_ids, scores = (
        pred.boxes.xyxy.cpu().numpy(),
        pred.boxes.cls.cpu().numpy().astype(int),
        pred.boxes.conf.cpu().numpy(),
    )
    return dessiner_boites_pil(pil_img, boites, cls_ids, scores, pred.names)


def _selectionner_echantillons_par_classe(images_test: list[Path], classes: list[str]) -> dict[str, Path]:
    """Sélectionne une image de test contenant chaque classe de défaut.

    Args:
        images_test (list[Path]): Images du split test.
        classes (list[str]): Liste ordonnée des classes.

    Returns:
        dict[str, Path]: Association nom de classe vers chemin d'image.
    """
    echantillons: dict[str, Path] = {}
    for p in images_test:
        _, cls_ids = lire_annotations_yolo(p)
        for c in {int(x) for x in cls_ids}:
            nom = classes[c]
            echantillons.setdefault(nom, p)
        if len(echantillons) == len(classes):
            break
    return echantillons


def _superposer_masques(rgb: np.ndarray, masques: np.ndarray) -> Image.Image:
    """Superpose les masques de segmentation colorés sur une image RGB.

    Args:
        rgb (np.ndarray): Image RGB (H, W, 3).
        masques (np.ndarray): Masques binaires (N, H, W).

    Returns:
        Image.Image: Image PIL avec masques semi-transparents.
    """
    overlay = rgb.copy()
    couleurs = [(255, 60, 60), (60, 220, 60), (60, 140, 255), (255, 200, 40)]
    for k, m in enumerate(masques):
        coul = np.array(couleurs[k % len(couleurs)])
        mask_bool = m > 0
        overlay[mask_bool] = (0.55 * overlay[mask_bool] + 0.45 * coul).astype(np.uint8)
    return Image.fromarray(overlay)


def _executer_sam_sur_image(
    modele_yolo: YOLO, sam: SAM, chemin: Path, nom_classe: str, classes: list[str], conf: float, imgsz: int
) -> dict:
    """Exécute YOLO puis MobileSAM sur une seule image et mesure les latences.

    Args:
        modele_yolo (YOLO): Modèle YOLO chargé.
        sam (SAM): Modèle MobileSAM chargé.
        chemin (Path): Chemin de l'image test.
        nom_classe (str): Nom de la classe illustrée.
        classes (list[str]): Liste ordonnée des classes.
        conf (float): Seuil de confiance YOLO.
        imgsz (int): Taille d'inférence YOLO.

    Returns:
        dict: Visuels annotés, nombre de boîtes et temps YOLO/SAM en ms.
    """
    pil_img = Image.open(chemin).convert("RGB")
    rgb = np.array(pil_img)
    t0 = time.perf_counter()
    pred = modele_yolo.predict(pil_img, conf=conf, imgsz=imgsz, verbose=False)[0]
    dt_yolo = (time.perf_counter() - t0) * 1000
    boites, cls_ids, scores = (
        pred.boxes.xyxy.cpu().numpy(),
        pred.boxes.cls.cpu().numpy().astype(int),
        pred.boxes.conf.cpu().numpy(),
    )
    t1 = time.perf_counter()
    res_sam = sam(pil_img, bboxes=boites.tolist(), verbose=False)[0] if len(boites) > 0 else None
    masques = (
        res_sam.masks.data.cpu().numpy() if (res_sam and res_sam.masks is not None) else np.zeros((0, *rgb.shape[:2]))
    )
    dt_sam = (time.perf_counter() - t1) * 1000
    return {
        "classe": nom_classe,
        "img_yolo": dessiner_boites_pil(pil_img, boites, cls_ids, scores, classes),
        "img_sam": _superposer_masques(rgb, masques),
        "nb_boites": len(boites),
        "dt_yolo_ms": dt_yolo,
        "dt_sam_ms": dt_sam,
    }


def evaluer_yolo_plus_sam(
    modele_yolo: YOLO, conf: float = 0.30, imgsz: int = 320, modele_sam: str = "mobile_sam.pt"
) -> dict:
    """Évalue YOLO + MobileSAM sur une image de test par classe de défaut.

    Args:
        modele_yolo (YOLO): Modèle YOLO chargé.
        conf (float, optional): Seuil de confiance YOLO.
        imgsz (int, optional): Taille d'inférence YOLO.
        modele_sam (str, optional): Nom ou chemin des poids MobileSAM.

    Returns:
        dict: Liste des visuels et latences moyennes YOLO/SAM en ms.
    """
    _, splits, classes = preparer_dataset_yolo()
    echantillons = _selectionner_echantillons_par_classe(splits["test"], classes)
    sam = SAM(str(_chemin_modele_base(modele_sam)))
    visuels, temps_yolo, temps_sam = [], [], []
    for nom_classe in classes:
        if nom_classe not in echantillons:
            continue
        item = _executer_sam_sur_image(modele_yolo, sam, echantillons[nom_classe], nom_classe, classes, conf, imgsz)
        if visuels:
            temps_yolo.append(item["dt_yolo_ms"])
            temps_sam.append(item["dt_sam_ms"])
        visuels.append(item)
    return {
        "visuels": visuels,
        "latence_moy_yolo_ms": float(np.mean(temps_yolo)) if temps_yolo else 0.0,
        "latence_moy_sam_ms": float(np.mean(temps_sam)) if temps_sam else 0.0,
    }


def executer_pipeline_detection(
    epochs: int = 40,
    imgsz: int = 320,
    modele_base: str = "yolov8n.pt",
    nom_run: str = "neu_yolov8n",
    forcer_entrainement: bool = False,
) -> Path:
    """Exécute la pipeline YOLO + MobileSAM et sauvegarde bilan_yolo_sam.json.

    Réutilise `weights/best.pt` s'il existe déjà sous `models/`, sauf si
    `forcer_entrainement` vaut True.

    Args:
        epochs (int, optional): Nombre d'époques d'entraînement.
        imgsz (int, optional): Résolution des images.
        modele_base (str, optional): Poids pré-entraînés de départ.
        nom_run (str, optional): Nom du dossier de sauvegarde.
        forcer_entrainement (bool, optional): Force le réentraînement même si `best.pt` existe.

    Returns:
        Path: Chemin vers le fichier bilan_yolo_sam.json généré.
    """
    poids_best = dossier_run(nom_run) / "weights" / "best.pt"
    if forcer_entrainement or not poids_best.exists():
        entrainer_yolo_neu(epochs=epochs, imgsz=imgsz, modele_base=modele_base, nom_run=nom_run)
    else:
        LOGGER.info("Poids existants détectés (%s) : entraînement ignoré.", poids_best)
    modele = charger_modele_neu(nom_run)
    bilan_seuils = analyser_seuils_et_tester(modele, imgsz=imgsz, seuil_iou=0.5, cout_fn=5.0, cout_fp=1.0)
    bilan_sam = evaluer_yolo_plus_sam(modele, conf=bilan_seuils["seuil_cout_min"], imgsz=imgsz)
    resume = {
        "ap_val": evaluer_ap_par_classe(modele, split="val", imgsz=imgsz),
        "ap_test": evaluer_ap_par_classe(modele, split="test", imgsz=imgsz),
        "seuils": bilan_seuils,
        "sam_latence_yolo_ms": bilan_sam["latence_moy_yolo_ms"],
        "sam_latence_sam_ms": bilan_sam["latence_moy_sam_ms"],
    }
    out_json = dossier_run(nom_run) / "bilan_yolo_sam.json"
    out_json.write_text(json.dumps(resume, indent=2), encoding="utf-8")
    LOGGER.info("Bilan complet sauvegardé dans %s", out_json)
    return out_json
