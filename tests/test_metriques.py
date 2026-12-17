import numpy as np
import pytest

from construction_usine.detection.metriques import (
    boites_depuis_masque,
    courbe_seuils,
    evaluer_detections,
    iou,
    nms,
)


def test_iou_cas_standards() -> None:
    """Vérifie l'IoU sur des boîtes identiques, disjointes, partielles et nulles."""
    assert iou([0, 0, 10, 10], [0, 0, 10, 10]) == pytest.approx(1.0)
    assert iou([0, 0, 10, 10], [20, 20, 30, 30]) == pytest.approx(0.0)
    assert iou([0, 0, 2, 2], [1, 0, 3, 2]) == pytest.approx(2.0 / 6.0)
    assert iou([0, 0, 0, 0], [0, 0, 10, 10]) == pytest.approx(0.0)


def test_nms_suppression_et_tri() -> None:
    """Vérifie la suppression des doublons et le tri par score décroissant."""
    assert nms([], [], seuil_iou=0.5) == []
    boites = [[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]]
    scores = [0.6, 0.9, 0.8]
    assert nms(boites, scores, seuil_iou=0.5) == [1, 2]


def test_boites_depuis_masque_filtre_aire() -> None:
    """Vérifie l'extraction des composantes connexes et le filtre aire_min."""
    masque = np.zeros((50, 60), dtype=np.uint8)
    assert boites_depuis_masque(masque, aire_min=10) == []
    masque[10:20, 30:50] = 1  # aire = 200
    masque[0:2, 0:2] = 1  # aire = 4
    assert boites_depuis_masque(masque, aire_min=50) == [[30, 10, 50, 20]]


def test_evaluer_detections_cas_limites() -> None:
    """Vérifie le calcul de tp, fp, fn, precision et rappel."""
    res_parfait = evaluer_detections([([0, 0, 10, 10], 0.9)], [[0, 0, 10, 10]])
    assert res_parfait == {"tp": 1, "fp": 0, "fn": 0, "precision": 1.0, "rappel": 1.0}

    res_doublon = evaluer_detections(
        [([0, 0, 10, 10], 0.9), ([0, 0, 10, 10], 0.7)],
        [[0, 0, 10, 10]],
    )
    assert res_doublon == {"tp": 1, "fp": 1, "fn": 0, "precision": 0.5, "rappel": 1.0}

    res_rate = evaluer_detections([([50, 50, 60, 60], 0.8)], [[0, 0, 10, 10]])
    assert res_rate == {"tp": 0, "fp": 1, "fn": 1, "precision": 0.0, "rappel": 0.0}


def test_courbe_seuils_et_erreur_taille() -> None:
    """Vérifie les courbes cumulées sur plusieurs seuils et la validation des longueurs."""
    preds = [[([0, 0, 10, 10], 0.9), ([50, 50, 60, 60], 0.4)]]
    verites = [[[0, 0, 10, 10]]]
    res = courbe_seuils(preds, verites, seuils=[0.3, 0.8], seuil_iou=0.5)
    assert res["precision"] == pytest.approx([0.5, 1.0])
    assert res["rappel"] == pytest.approx([1.0, 1.0])
    assert res["f1"] == pytest.approx([2.0 / 3.0, 1.0])

    with pytest.raises(ValueError):
        courbe_seuils(preds, [], seuils=[0.5])
