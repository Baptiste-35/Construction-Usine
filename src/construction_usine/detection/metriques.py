import cv2
import numpy as np


def iou(boite_a, boite_b):
    """IoU entre deux boîtes [x1, y1, x2, y2]. Renvoie un float dans [0, 1]."""
    x1 = max(boite_a[0], boite_b[0])
    y1 = max(boite_a[1], boite_b[1])
    x2 = min(boite_a[2], boite_b[2])
    y2 = min(boite_a[3], boite_b[3])

    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    aire_a = max(0.0, boite_a[2] - boite_a[0]) * max(0.0, boite_a[3] - boite_a[1])
    aire_b = max(0.0, boite_b[2] - boite_b[0]) * max(0.0, boite_b[3] - boite_b[1])
    union = aire_a + aire_b - inter

    return float(inter / union) if union > 0.0 else 0.0


def nms(boites, scores, seuil_iou):
    """Non-Maximum Suppression. Renvoie la liste des indices conservés, par score décroissant."""
    if len(scores) == 0:
        return []
    restants = list(np.argsort(-np.asarray(scores)))
    conserves = []
    while len(restants) > 0:
        courant = restants.pop(0)
        conserves.append(int(courant))
        nouveaux_restants = []
        for i in restants:
            if iou(boites[courant], boites[i]) <= seuil_iou:
                nouveaux_restants.append(i)
        restants = nouveaux_restants
    return conserves


def boites_depuis_masque(masque, aire_min):
    """Une boîte [x1, y1, x2, y2] par composante connexe d'au moins aire_min pixels."""
    n, _, stats, _ = cv2.connectedComponentsWithStats(masque.astype(np.uint8))
    boites = []
    for i in range(1, n):
        x, y, largeur, hauteur, aire = stats[i]
        if aire >= aire_min:
            boites.append([int(x), int(y), int(x + largeur), int(y + hauteur)])
    return boites


def evaluer_detections(predictions, verites, seuil_iou=0.5):
    """predictions : liste de (boite, score) ; verites : liste de boîtes. Renvoie tp, fp, fn, precision, rappel."""
    preds_triees = sorted(predictions, key=lambda x: x[1], reverse=True)
    associees = [False] * len(verites)
    tp, fp = 0, 0

    for boite, _ in preds_triees:
        meilleure_iou = -1.0
        meilleur_j = -1
        for j, verite in enumerate(verites):
            if not associees[j]:
                val = iou(boite, verite)
                if val > meilleure_iou:
                    meilleure_iou = val
                    meilleur_j = j

        if meilleure_iou >= seuil_iou and meilleur_j != -1:
            tp += 1
            associees[meilleur_j] = True
        else:
            fp += 1

    fn = sum(1 for a in associees if not a)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rappel = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "rappel": rappel}


def courbe_seuils(predictions_par_image, verites_par_image, seuils, seuil_iou=0.5):
    """Précision, rappel et F1 cumulés sur toutes les images, pour chaque seuil de confiance."""
    precisions, rappels, f1s = [], [], []
    for seuil in seuils:
        tp, fp, fn = 0, 0, 0
        for preds, verites in zip(predictions_par_image, verites_par_image):
            preds_filtrees = [(b, s) for b, s in preds if s >= seuil]
            res = evaluer_detections(preds_filtrees, verites, seuil_iou=seuil_iou)
            tp += res["tp"]
            fp += res["fp"]
            fn += res["fn"]
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0
        precisions.append(p)
        rappels.append(r)
        f1s.append(f1)
    return {"seuil": list(seuils), "precision": precisions, "rappel": rappels, "f1": f1s}