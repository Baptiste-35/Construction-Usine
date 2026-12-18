import cv2
import numpy as np


def iou(boite_a: list[float], boite_b: list[float]) -> float:
    """Calcule l'IoU entre deux boîtes [x1, y1, x2, y2].

    Args:
        boite_a (list[float]): Première boîte [x1, y1, x2, y2].
        boite_b (list[float]): Seconde boîte [x1, y1, x2, y2].

    Returns:
        float: Valeur de l'IoU comprise dans [0, 1].
    """
    x1 = max(boite_a[0], boite_b[0])
    y1 = max(boite_a[1], boite_b[1])
    x2 = min(boite_a[2], boite_b[2])
    y2 = min(boite_a[3], boite_b[3])

    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    aire_a = max(0.0, boite_a[2] - boite_a[0]) * max(0.0, boite_a[3] - boite_a[1])
    aire_b = max(0.0, boite_b[2] - boite_b[0]) * max(0.0, boite_b[3] - boite_b[1])
    union = aire_a + aire_b - inter
    return float(inter / union) if union > 0.0 else 0.0


def nms(boites: list[list[float]], scores: list[float], seuil_iou: float) -> list[int]:
    """Applique la Non-Maximum Suppression sur des boîtes détectées.

    Args:
        boites (list[list[float]]): Boîtes [x1, y1, x2, y2].
        scores (list[float]): Scores de confiance associés aux boîtes.
        seuil_iou (float): Seuil d'IoU au-delà duquel une boîte est supprimée.

    Returns:
        list[int]: Indices conservés, triés par score décroissant.
    """
    if len(scores) == 0:
        return []
    restants = list(np.argsort(-np.asarray(scores)))
    conserves = []
    while restants:
        courant = restants.pop(0)
        conserves.append(int(courant))
        restants = [i for i in restants if iou(boites[courant], boites[i]) <= seuil_iou]
    return conserves


def boites_depuis_masque(masque: np.ndarray, aire_min: int) -> list[list[int]]:
    """Extrait une boîte [x1, y1, x2, y2] par composante connexe valide.

    Args:
        masque (np.ndarray): Masque binaire 2D.
        aire_min (int): Aire minimale en pixels pour conserver une composante.

    Returns:
        list[list[int]]: Liste des boîtes [x1, y1, x2, y2].
    """
    n, _, stats, _ = cv2.connectedComponentsWithStats(masque.astype(np.uint8))
    boites = []
    for i in range(1, n):
        x, y, largeur, hauteur, aire = stats[i]
        if aire >= aire_min:
            boites.append([int(x), int(y), int(x + largeur), int(y + hauteur)])
    return boites


def _trouver_meilleure_verite(
    boite: list[float], verites: list[list[float]], associees: list[bool]
) -> tuple[int, float]:
    """Recherche l'indice de la boîte vérité terrain non associée ayant la plus grande IoU.

    Args:
        boite (list[float]): Boîte prédite [x1, y1, x2, y2].
        verites (list[list[float]]): Boîtes vérité terrain.
        associees (list[bool]): Indicateurs des vérités déjà appariées.

    Returns:
        tuple[int, float]: Couple (indice trouvé ou -1, meilleure IoU).
    """
    meilleure_iou = -1.0
    meilleur_j = -1
    for j, verite in enumerate(verites):
        if not associees[j]:
            val = iou(boite, verite)
            if val > meilleure_iou:
                meilleure_iou = val
                meilleur_j = j
    return meilleur_j, meilleure_iou


def evaluer_detections(
    predictions: list[tuple[list[float], float]],
    verites: list[list[float]],
    seuil_iou: float = 0.5,
) -> dict[str, int | float]:
    """Évalue les détections d'une image par rapport à la vérité terrain.

    Args:
        predictions (list[tuple[list[float], float]]): Couples (boite, score).
        verites (list[list[float]]): Boîtes vérité terrain [x1, y1, x2, y2].
        seuil_iou (float, optional): Seuil d'IoU minimal pour un vrai positif.

    Returns:
        dict[str, int | float]: Dictionnaire contenant tp, fp, fn, precision et rappel.
    """
    preds_triees = sorted(predictions, key=lambda x: x[1], reverse=True)
    associees = [False] * len(verites)
    tp, fp = 0, 0
    for boite, _ in preds_triees:
        meilleur_j, meilleure_iou = _trouver_meilleure_verite(boite, verites, associees)
        if meilleure_iou >= seuil_iou and meilleur_j != -1:
            tp += 1
            associees[meilleur_j] = True
        else:
            fp += 1
    fn = sum(1 for a in associees if not a)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rappel = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "rappel": rappel}


def _cumuler_au_seuil(
    predictions_par_image: list[list[tuple[list[float], float]]],
    verites_par_image: list[list[list[float]]],
    seuil: float,
    seuil_iou: float,
) -> tuple[float, float, float]:
    """Calcule précision, rappel et F1 cumulés pour un seul seuil.

    Args:
        predictions_par_image (list): Prédictions (boite, score) par image.
        verites_par_image (list): Boîtes vérité terrain par image.
        seuil (float): Seuil de confiance appliqué aux prédictions.
        seuil_iou (float): Seuil d'IoU minimal pour un vrai positif.

    Returns:
        tuple[float, float, float]: Triplet (precision, rappel, f1).

    Raises:
        ValueError: Si les listes de prédictions et de vérités n'ont pas la même taille.
    """
    tp, fp, fn = 0, 0, 0
    for preds, verites in zip(predictions_par_image, verites_par_image, strict=True):
        preds_filtrees = [(b, s) for b, s in preds if s >= seuil]
        res = evaluer_detections(preds_filtrees, verites, seuil_iou=seuil_iou)
        tp += int(res["tp"])
        fp += int(res["fp"])
        fn += int(res["fn"])
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return p, r, f1


def courbe_seuils(
    predictions_par_image: list[list[tuple[list[float], float]]],
    verites_par_image: list[list[list[float]]],
    seuils: list[float],
    seuil_iou: float = 0.5,
) -> dict[str, list[float]]:
    """Calcule précision, rappel et F1 cumulés pour plusieurs seuils de confiance.

    Args:
        predictions_par_image (list): Prédictions (boite, score) par image.
        verites_par_image (list): Boîtes vérité terrain par image.
        seuils (list[float]): Seuils de confiance à évaluer.
        seuil_iou (float, optional): Seuil d'IoU minimal pour un vrai positif.

    Returns:
        dict[str, list[float]]: Listes associées aux clés seuil, precision, rappel et f1.

    Raises:
        ValueError: Si les listes de prédictions et de vérités n'ont pas la même taille.
    """
    precisions, rappels, f1s = [], [], []
    for seuil in seuils:
        p, r, f1 = _cumuler_au_seuil(predictions_par_image, verites_par_image, seuil, seuil_iou)
        precisions.append(p)
        rappels.append(r)
        f1s.append(f1)
    return {"seuil": list(seuils), "precision": precisions, "rappel": rappels, "f1": f1s}
