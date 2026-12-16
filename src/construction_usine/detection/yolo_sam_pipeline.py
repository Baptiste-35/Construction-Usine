import json
import logging
import shutil
import time
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image, ImageDraw
from ultralytics import SAM, YOLO

from construction_usine.data_loader.download import download
from construction_usine.tools.config import ROOT, ConfigController
from construction_usine.data_loader.data_controller import data_processing_pipeline
from construction_usine.detection.metriques import courbe_seuils, evaluer_detections

LOGGER = logging.getLogger(__name__)

NEU_CLASSES = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
]

#Partie récupération et préparation des données
def _get_cfg():
    return ConfigController.get_config(ROOT / "configs/default.yaml").cfg


def _normaliser_nom_classe(nom: str) -> str:
    n = nom.strip().lower().replace(" ", "_")
    if n == "rolled_in_scale":
        return "rolled-in_scale"
    return n


def preparer_dataset_yolo() -> tuple[Path, dict[str, list[Path]]]:
    """
    Vérifie que NEU-DET est téléchargé via la pipeline du groupe, convertit les .xml
    Pascal VOC au format YOLO dans data/processed/neu_yolo selon les ratios et la seed
    de configs/default.yaml, puis renvoie (chemin_config_yaml, dict_images_par_split).
    """
    cfg = _get_cfg()
    handle_neu = cfg["kaggle_handles"]["neu_det_dataset"]
    raw_dir_neu = ROOT / cfg["local_paths"]["raw_dir"] / handle_neu.split("/")[1]

    if not (raw_dir_neu / ".download_complete").exists():
        LOGGER.info("Données brutes absentes, téléchargement de NEU-DET...")
        download(handle_neu, raw_dir_neu, cfg["App"]["datasets"]["force_redownload"])

    yolo_dir = ROOT / cfg["local_paths"]["processed_dir"] / "neu_yolo"
    config_yaml = yolo_dir / "config.yaml"

    if not config_yaml.exists():
        LOGGER.info("Conversion Pascal VOC -> YOLO dans %s ...", yolo_dir)
        exts = {".jpg", ".jpeg", ".png", ".bmp"}
        images_par_stem = {
            p.stem: p for p in raw_dir_neu.rglob("*") if p.suffix.lower() in exts
        }

        echantillons_par_classe: dict[str, list[tuple[Path, list[str]]]] = defaultdict(list)
        for xml_path in sorted(raw_dir_neu.rglob("*.xml")):
            img_path = images_par_stem.get(xml_path.stem)
            if img_path is None:
                continue

            root_xml = ET.parse(xml_path).getroot()
            size_node = root_xml.find("size")
            if size_node is not None:
                w = float(size_node.findtext("width", default="0"))
                h = float(size_node.findtext("height", default="0"))
            else:
                w, h = 0.0, 0.0
            if w <= 0 or h <= 0:
                with Image.open(img_path) as im:
                    w, h = im.size

            lignes_yolo = []
            classe_principale = None
            for obj in root_xml.findall("object"):
                nom_raw = obj.findtext("name", default="")
                nom = _normaliser_nom_classe(nom_raw)
                if nom not in NEU_CLASSES:
                    continue
                cls_id = NEU_CLASSES.index(nom)
                if classe_principale is None:
                    classe_principale = nom

                bnd = obj.find("bndbox")
                xmin = max(0.0, float(bnd.findtext("xmin")))
                ymin = max(0.0, float(bnd.findtext("ymin")))
                xmax = min(w, float(bnd.findtext("xmax")))
                ymax = min(h, float(bnd.findtext("ymax")))
                if xmax <= xmin or ymax <= ymin:
                    continue

                cx = ((xmin + xmax) / 2.0) / w
                cy = ((ymin + ymax) / 2.0) / h
                bw = (xmax - xmin) / w
                bh = (ymax - ymin) / h
                lignes_yolo.append(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

            if lignes_yolo and classe_principale is not None:
                echantillons_par_classe[classe_principale].append((img_path, lignes_yolo))

        seed = cfg["App"]["datasets"]["seed"]
        ratios = cfg["App"]["datasets"]["neu_ratios"]
        rng = np.random.default_rng(seed)

        for split in ("train", "val", "test"):
            (yolo_dir / "images" / split).mkdir(parents=True, exist_ok=True)
            (yolo_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

        for cls_name, items in sorted(echantillons_par_classe.items()):
            indices = rng.permutation(len(items))
            n_train = int(round(ratios["train"] * len(items)))
            n_val = int(round(ratios["val"] * len(items)))

            decoupage = {
                "train": indices[:n_train],
                "val": indices[n_train : n_train + n_val],
                "test": indices[n_train + n_val :],
            }
            for split, idxs in decoupage.items():
                for idx in idxs:
                    img_src, lignes = items[int(idx)]
                    dst_img = yolo_dir / "images" / split / img_src.name
                    dst_lbl = yolo_dir / "labels" / split / f"{img_src.stem}.txt"
                    shutil.copy2(img_src, dst_img)
                    dst_lbl.write_text("\n".join(lignes) + "\n", encoding="utf-8")

        contenu_yaml = {
            "path": str(yolo_dir.resolve()),
            "train": "images/train",
            "val": "images/val",
            "test": "images/test",
            "names": {i: name for i, name in enumerate(NEU_CLASSES)},
        }
        config_yaml.write_text(yaml.safe_dump(contenu_yaml, sort_keys=False), encoding="utf-8")

    splits = {
        split: sorted((yolo_dir / "images" / split).glob("*"))
        for split in ("train", "val", "test")
    }
    return config_yaml, splits


def lire_annotations_yolo(image_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Lit le .txt YOLO associé à une image et renvoie (boites_xyxy_pixels, classes_int)."""
    lbl_path = image_path.parent.parent.parent / "labels" / image_path.parent.name / f"{image_path.stem}.txt"
    with Image.open(image_path) as im:
        w, h = im.size

    boites, classes = [], []
    if lbl_path.exists():
        for line in lbl_path.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            cls_id = int(parts[0])
            cx, cy, bw, bh = map(float, parts[1:])
            x1 = (cx - bw / 2.0) * w
            y1 = (cy - bh / 2.0) * h
            x2 = (cx + bw / 2.0) * w
            y2 = (cy + bh / 2.0) * h
            boites.append([x1, y1, x2, y2])
            classes.append(cls_id)

    if not boites:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=int)
    return np.array(boites, dtype=np.float32), np.array(classes, dtype=int)

#Partie entrainement
def dossier_run(nom_run: str = "neu_yolov8n") -> Path:
    cfg = _get_cfg()
    return ROOT / cfg["local_paths"]["processed_dir"] / "yolo_runs" / nom_run


def entrainer_yolo_neu(
    epochs: int = 40,
    imgsz: int = 320,
    modele_base: str = "yolov8n.pt",
    nom_run: str = "neu_yolov8n",
) -> Path:
    """Entraîne YOLOv8 sur NEU-DET et sauvegarde best.pt dans data/processed/yolo_runs/."""
    cfg = _get_cfg()
    config_yaml, _ = preparer_dataset_yolo()
    run_dir = dossier_run(nom_run)

    modele = YOLO(modele_base)
    t0 = time.perf_counter()
    modele.train(
        data=str(config_yaml),
        epochs=epochs,
        patience=12,
        imgsz=imgsz,
        batch=16,
        workers=0,
        plots=True,
        amp=False,
        seed=cfg["App"]["datasets"]["seed"],
        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.25,
        flipud=0.5,
        fliplr=0.5,
        degrees=10.0,
        mosaic=0.5,
        project=str(run_dir.parent),
        name=nom_run,
        exist_ok=True,
        verbose=True,
    )
    duree = time.perf_counter() - t0
    (run_dir / "duree.txt").write_text(f"{duree:.1f}", encoding="utf-8")
    return run_dir / "weights" / "best.pt"


def charger_modele_neu(nom_run: str = "neu_yolov8n") -> YOLO:
    poids = dossier_run(nom_run) / "weights" / "best.pt"
    if not poids.exists():
        raise FileNotFoundError(f"Poids introuvables : {poids}. Lancez entrainer_yolo_neu() d'abord.")
    return YOLO(str(poids))


#Partie évaluation et choix du seuil métier
def predictions_yolo(modele: YOLO, images: list[Path], conf: float = 0.01, imgsz: int = 320):
    """Renvoie une liste de (boites_xyxy, scores, classes) pour chaque image."""
    sorties = []
    for p in images:
        res = modele.predict(str(p), conf=conf, imgsz=imgsz, verbose=False)[0]
        boites = res.boxes.xyxy.cpu().numpy()
        scores = res.boxes.conf.cpu().numpy()
        classes = res.boxes.cls.cpu().numpy().astype(int)
        sorties.append((boites, scores, classes))
    return sorties


def evaluer_ap_par_classe(modele: YOLO, split: str = "test", imgsz: int = 320) -> dict:
    """Calcule mAP@0.5, mAP@0.5:0.95 et le détail par classe."""
    config_yaml, _ = preparer_dataset_yolo()
    res = modele.val(data=str(config_yaml), split=split, imgsz=imgsz, workers=0, plots=False, verbose=False)

    par_classe = []
    for k, c in enumerate(res.box.ap_class_index):
        idx = int(c)
        par_classe.append({
            "classe": NEU_CLASSES[idx],
            "ap50": float(res.box.ap50[k]),
            "ap50_95": float(res.box.ap[k]),
            "ecart_localisation": float(res.box.ap50[k] - res.box.ap[k]),
        })

    return {
        "map50": float(res.box.map50),
        "map50_95": float(res.box.map),
        "par_classe": par_classe,
    }


def analyser_seuils_et_tester(
    modele: YOLO,
    imgsz: int = 320,
    seuil_iou: float = 0.5,
    #On considère qu'un faux négatif est plus grave qu'un faux positif
    cout_fn: float = 5.0,
    cout_fp: float = 1.0,
) -> dict:
    """
    1. Calcule Précision, Rappel, F1 et Coût industriel sur "val" pour chaque seuil.
    2. Détermine automatiquement sur "val" :
       - "seuil_f1_max" (meilleur compromis symétrique P/R)
       - "seuil_cout_min" (minimise cout_fn * FN + cout_fp * FP)
    3. Mesure ensuite les performances finales de ces deux seuils sur "test".
    """
    _, splits = preparer_dataset_yolo()
    images_val, images_test = splits["val"], splits["test"]

    preds_val_brutes = predictions_yolo(modele, images_val, conf=0.01, imgsz=imgsz)
    verites_val = [lire_annotations_yolo(p) for p in images_val]

    seuils = list(np.round(np.arange(0.05, 0.96, 0.05), 2))
    precisions, rappels, f1s, couts = [], [], [], []

    for s_conf in seuils:
        tp_tot, fp_tot, fn_tot = 0, 0, 0
        for c_idx in range(len(NEU_CLASSES)):
            preds_c = [[(b, s) for b, s, k in zip(*p) if k == c_idx] for p in preds_val_brutes]
            ver_c = [list(vb[vc == c_idx]) for vb, vc in verites_val]
            _ = courbe_seuils(preds_c, ver_c, [s_conf], seuil_iou=seuil_iou)
            for p_img, v_img in zip(preds_c, ver_c):
                r = evaluer_detections([(b, s) for b, s in p_img if s >= s_conf], v_img, seuil_iou=seuil_iou)
                tp_tot += r["tp"]
                fp_tot += r["fp"]
                fn_tot += r["fn"]

        p = tp_tot / max(1, tp_tot + fp_tot)
        r = tp_tot / max(1, tp_tot + fn_tot)
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        cout = cout_fn * fn_tot + cout_fp * fp_tot

        precisions.append(p)
        rappels.append(r)
        f1s.append(f1)
        couts.append(cout)

    courbe_val = {
        "seuil": seuils,
        "precision": precisions,
        "rappel": rappels,
        "f1": f1s,
        "cout": couts,
    }

    # Choix automatiques sur la validation
    seuil_f1_max = float(seuils[int(np.argmax(f1s))])
    seuil_cout_min = float(seuils[int(np.argmin(couts))])

    t0 = time.perf_counter()
    preds_test_brutes = predictions_yolo(modele, images_test, conf=0.01, imgsz=imgsz)
    latence_yolo_ms = (time.perf_counter() - t0) * 1000 / max(1, len(images_test))
    verites_test = [lire_annotations_yolo(p) for p in images_test]

    def _mesurer_test(seuil: float) -> dict:
        tp_t, fp_t, fn_t = 0, 0, 0
        par_classe = {}
        for c_idx, nom_c in enumerate(NEU_CLASSES):
            tp_c, fp_c, fn_c = 0, 0, 0
            for (b_p, s_p, k_p), (vb, vc) in zip(preds_test_brutes, verites_test):
                preds_img = [(b, s) for b, s, k in zip(b_p, s_p, k_p) if k == c_idx and s >= seuil]
                r = evaluer_detections(preds_img, list(vb[vc == c_idx]), seuil_iou=seuil_iou)
                tp_c += r["tp"]
                fp_c += r["fp"]
                fn_c += r["fn"]
            tp_t += tp_c
            fp_t += fp_c
            fn_t += fn_c
            p_c = tp_c / max(1, tp_c + fp_c)
            r_c = tp_c / max(1, tp_c + fn_c)
            par_classe[nom_c] = {
                "precision": p_c,
                "rappel": r_c,
                "f1": 2 * p_c * r_c / (p_c + r_c) if (p_c + r_c) > 0 else 0.0,
                "tp": tp_c, "fp": fp_c, "fn": fn_c,
            }
        p_g = tp_t / max(1, tp_t + fp_t)
        r_g = tp_t / max(1, tp_t + fn_t)
        return {
            "seuil": seuil,
            "precision": p_g,
            "rappel": r_g,
            "f1": 2 * p_g * r_g / (p_g + r_g) if (p_g + r_g) > 0 else 0.0,
            "tp": tp_t, "fp": fp_t, "fn": fn_t,
            "cout_total": cout_fn * fn_t + cout_fp * fp_t,
            "par_classe": par_classe,
        }

    return {
        "courbe_val": courbe_val,
        "cout_fn": cout_fn,
        "cout_fp": cout_fp,
        "seuil_f1_max": seuil_f1_max,
        "seuil_cout_min": seuil_cout_min,
        "test_seuil_f1_max": _mesurer_test(seuil_f1_max),
        "test_seuil_cout_min": _mesurer_test(seuil_cout_min),
        "latence_yolo_ms": latence_yolo_ms,
    }

#Partie segmentation YOLO + SAM
def _dessiner_boites_pil(img_pil: Image.Image, boites: np.ndarray, cls_ids: np.ndarray, scores: np.ndarray) -> Image.Image:
    out = img_pil.copy()
    draw = ImageDraw.Draw(out)
    for b, c, s in zip(boites, cls_ids, scores):
        x1, y1, x2, y2 = map(float, b)
        draw.rectangle([x1, y1, x2, y2], outline=(255, 50, 50), width=2)
        draw.text((x1 + 2, max(0.0, y1 - 12)), f"{NEU_CLASSES[int(c)]} {s:.2f}", fill=(255, 50, 50))
    return out


def tester_yolo_plus_sam(modele_yolo: YOLO, conf: float = 0.30, imgsz: int = 320) -> dict:
    """Évalue YOLO + MobileSAM sur 1 image de test par classe de défaut."""
    _, splits = preparer_dataset_yolo()
    images_test = splits["test"]
    sam = SAM("mobile_sam.pt")

    echantillons = {}
    for p in images_test:
        _, classes = lire_annotations_yolo(p)
        for c in set(int(x) for x in classes):
            nom = NEU_CLASSES[c]
            if nom not in echantillons:
                echantillons[nom] = p
        if len(echantillons) == len(NEU_CLASSES):
            break

    visuels = []
    temps_yolo, temps_sam = [], []

    for nom_classe in NEU_CLASSES:
        if nom_classe not in echantillons:
            continue
        chemin = echantillons[nom_classe]
        pil_img = Image.open(chemin).convert("RGB")
        rgb = np.array(pil_img)

        t0 = time.perf_counter()
        pred = modele_yolo.predict(pil_img, conf=conf, imgsz=imgsz, verbose=False)[0]
        dt_yolo = (time.perf_counter() - t0) * 1000
        boites = pred.boxes.xyxy.cpu().numpy()
        cls_ids = pred.boxes.cls.cpu().numpy().astype(int)
        scores = pred.boxes.conf.cpu().numpy()

        t1 = time.perf_counter()
        if len(boites) > 0:
            res_sam = sam(pil_img, bboxes=boites.tolist(), verbose=False)[0]
            masques = res_sam.masks.data.cpu().numpy() if res_sam.masks is not None else np.zeros((0, *rgb.shape[:2]))
        else:
            masques = np.zeros((0, *rgb.shape[:2]))
        dt_sam = (time.perf_counter() - t1) * 1000

        if len(visuels) > 0:
            temps_yolo.append(dt_yolo)
            temps_sam.append(dt_sam)

        overlay = rgb.copy()
        couleurs = [(255, 60, 60), (60, 220, 60), (60, 140, 255), (255, 200, 40)]
        for k, m in enumerate(masques):
            coul = couleurs[k % len(couleurs)]
            mask_bool = m > 0
            overlay[mask_bool] = (0.55 * overlay[mask_bool] + 0.45 * np.array(coul)).astype(np.uint8)

        visuels.append({
            "classe": nom_classe,
            "img_yolo": _dessiner_boites_pil(pil_img, boites, cls_ids, scores),
            "img_sam": Image.fromarray(overlay),
            "nb_boites": len(boites),
            "dt_yolo_ms": dt_yolo,
            "dt_sam_ms": dt_sam,
        })

    return {
        "visuels": visuels,
        "latence_moy_yolo_ms": float(np.mean(temps_yolo)) if temps_yolo else 0.0,
        "latence_moy_sam_ms": float(np.mean(temps_sam)) if temps_sam else 0.0,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    entrainer_yolo_neu(epochs=40, imgsz=320, modele_base="yolov8n.pt", nom_run="neu_yolov8n")
    modele = charger_modele_neu("neu_yolov8n")
    ap_val = evaluer_ap_par_classe(modele, split="val", imgsz=320)
    ap_test = evaluer_ap_par_classe(modele, split="test", imgsz=320)
    bilan_seuils = analyser_seuils_et_tester(modele, imgsz=320, seuil_iou=0.5, cout_fn=5.0, cout_fp=1.0)
    bilan_sam = tester_yolo_plus_sam(modele, conf=bilan_seuils["seuil_cout_min"], imgsz=320)

    resume = {
        "ap_val": ap_val,
        "ap_test": ap_test,
        "seuils": bilan_seuils,
        "sam_latence_yolo_ms": bilan_sam["latence_moy_yolo_ms"],
        "sam_latence_sam_ms": bilan_sam["latence_moy_sam_ms"],
    }
    out_json = dossier_run("neu_yolov8n") / "bilan_yolo_sam.json"
    out_json.write_text(json.dumps(resume, indent=2), encoding="utf-8")
    LOGGER.info("Bilan complet sauvegardé dans %s", out_json)