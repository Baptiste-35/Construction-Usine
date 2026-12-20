import logging
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.feature import local_binary_pattern
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch import save

from construction_usine.tools.config import ROOT, ConfigController

LOGGER = logging.getLogger(__name__)

C_VALUES = [0.01, 0.1, 1, 10, 100]
N_POINTS = 24
RADIUS = 3

def descripteurs_classiques(image: Image.Image, n_points: int, radius: int) -> np.ndarray:
    """Calcule l'histogramme normalisé LBP d'une image en niveaux de gris.
    
    Args:
        image (Image.Image): Image PIL.
        n_points (int): Nombre de points pour le LBP.
        radius (int): Rayon pour le LBP.

    Returns:
        np.ndarray: Histogramme normalisé LBP.
    
    Raises:
        ValueError: Si n_points ou radius sont inférieurs à 1.
    """
    if n_points < 1 or radius < 1:
        raise ValueError("n_points et radius doivent être strictement positifs.")

    img_gris = np.asarray(image.convert("L").resize((200, 200)), dtype=np.uint8)
    lbp = local_binary_pattern(img_gris, n_points, radius, method="uniform")
    hist = np.bincount(lbp.astype(np.int32).ravel(), minlength=n_points + 2).astype(np.float32)
    hist /= hist.sum()
    return hist

def resoudre_chemin_image(record: dict, dataset_dir: Path) -> Path:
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

def traitement_donnees(n_points: int, radius: int) -> tuple:
    """Charge et traite les données NEU-DET pour la baseline.
    
    Args:
        n_points (int): Nombre de points pour le LBP.
        radius (int): Rayon pour le LBP.

    Returns:
        tuple: Les données traitées (X_train, y_train, X_val, y_val, X_test, y_test).
    """
    cfg = ConfigController.get_config().cfg
    data_dir = ROOT / cfg["local_paths"]["processed_dir"] / "NEU-DET"
    train_path = data_dir / "train.json"
    val_path = data_dir / "val.json"
    test_path = data_dir / "test.json"
    classes_path = data_dir / "classes.json"

    with open(test_path, "r", encoding="utf-8") as f:
        test_data = json.load(f)
    with open(train_path, "r", encoding="utf-8") as f:
        train_data = json.load(f)
    with open(val_path, "r", encoding="utf-8") as f:
        val_data = json.load(f)
    with open(classes_path, "r", encoding="utf-8") as f:
        classes = json.load(f)

    X_train, y_train = [], []
    X_val, y_val = [], []
    X_test, y_test = [], []

    # On génère les jeux de données en extrayant les descripteurs LBP pour chaque image
    for item in train_data:
        with Image.open(resoudre_chemin_image(item, data_dir)) as image:
            X_train.append(descripteurs_classiques(image, n_points=n_points, radius=radius))
        y_train.append(item["image_class"])
    for item in val_data:
        with Image.open(resoudre_chemin_image(item, data_dir)) as image:
            X_val.append(descripteurs_classiques(image, n_points=n_points, radius=radius))
        y_val.append(item["image_class"])
    for item in test_data:
        with Image.open(resoudre_chemin_image(item, data_dir)) as image:
            X_test.append(descripteurs_classiques(image, n_points=n_points, radius=radius))
        y_test.append(item["image_class"])

    return (
        X_train,
        y_train,
        X_val,
        y_val,
        X_test,
        y_test,
        classes,
    )

def baseline_detection(C_VALUES = C_VALUES, RADIUS = RADIUS, N_POINTS = N_POINTS) -> dict:
    """Entraîne et évalue une baseline de classification globale LBP + SVM sur NEU-DET.

    Le paramètre C est sélectionné sur la validation. Le score final est calculé sur
    le test après réentraînement sur les splits train et validation.

    Returns:
        Un dictionnaire contenant le SVM entraîné, le meilleur C, les classes,
        l'accuracy de validation et de test, le rapport par classe et la matrice
        de confusion (lignes : vraies classes, colonnes : classes prédites).

    Raises:
        ValueError: Si le split train contient moins de deux classes.
    """

    X_train, y_train, X_val, y_val, X_test, y_test, classes = traitement_donnees(
        n_points=N_POINTS,
        radius=RADIUS,
    )

    if isinstance(classes, dict):
        classes = list(classes.keys())

    if len(np.unique(y_train)) < 2:
        raise ValueError("Le split train doit contenir au moins deux classes pour entraîner le SVM.")
    
    # Sélection du meilleur paramètre C sur le split d'entraînement
    meilleur_c = C_VALUES[0]
    meilleure_accuracy_val = -1.0
    for c in C_VALUES:
        modele_train = make_pipeline(StandardScaler(), SVC(C=c))
        modele_train.fit(X_train, y_train)
        accuracy_val = accuracy_score(y_val, modele_train.predict(X_val))
        if accuracy_val > meilleure_accuracy_val:
            meilleur_c = c
            meilleure_accuracy_val = accuracy_val

    # entraînement du modèle final avec le meilleur C
    modele = make_pipeline(StandardScaler(), SVC(C=meilleur_c))
    modele.fit(X_train, y_train)

    # Test sur le split test et calcul des métriques
    t0 = time.perf_counter()
    predictions_test = modele.predict(X_test)
    duree = time.perf_counter() - t0
    duree = duree / len(X_test)

    matrice = confusion_matrix(y_test, predictions_test, labels=classes)
    rapport = classification_report(
        y_test,
        predictions_test,
        labels=classes,
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )
    accuracy_test = accuracy_score(y_test, predictions_test)
    LOGGER.info(
        "Baseline LBP + SVM : C=%s, accuracy validation=%.3f, accuracy test=%.3f, temps d'inférence=%.1e s",
        meilleur_c,
        meilleure_accuracy_val,
        accuracy_test,
        duree
    )
    save(modele, ROOT / "models" / "baseline.pt")
    return {
        "model_path": ROOT / "models" / "baseline.pt",
        "best_c": meilleur_c,
        "classes": classes,
        "validation_accuracy": meilleure_accuracy_val,
        "test_accuracy": accuracy_test,
        "classification_report": rapport,
        "inference_time": duree,
        "confusion_matrix": matrice
    }