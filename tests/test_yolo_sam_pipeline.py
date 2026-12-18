from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from construction_usine.detection import yolo_sam_pipeline as pipeline


def test_boite_xyxy_vers_yolo_nominale_et_recadrage() -> None:
    """Vérifie la conversion xyxy vers YOLO normalisé et le recadrage aux bords."""
    cx, cy, bw, bh = pipeline.boite_xyxy_vers_yolo([50, 20, 150, 120], 200, 200)
    assert (cx, cy, bw, bh) == pytest.approx((0.5, 0.35, 0.5, 0.5))

    cx2, cy2, bw2, bh2 = pipeline.boite_xyxy_vers_yolo([-10, 0, 250, 100], 200, 200)
    assert (cx2, cy2, bw2, bh2) == pytest.approx((0.5, 0.25, 1.0, 0.5))


def test_boite_xyxy_vers_yolo_invalides() -> None:
    """Vérifie la levée de ValueError sur dimensions ou boîtes invalides."""
    with pytest.raises(ValueError):
        pipeline.boite_xyxy_vers_yolo([0, 0, 10, 10], 0, 200)
    with pytest.raises(ValueError):
        pipeline.boite_xyxy_vers_yolo([50, 50, 40, 60], 200, 200)


def test_ligne_yolo_vers_xyxy_nominale_et_erreur() -> None:
    """Vérifie le parsing d'une ligne YOLO valide et invalide."""
    cls_id, coords = pipeline.ligne_yolo_vers_xyxy("2 0.5 0.35 0.5 0.5", 200, 200)
    assert cls_id == 2
    assert coords == pytest.approx([50.0, 20.0, 150.0, 120.0])

    with pytest.raises(ValueError):
        pipeline.ligne_yolo_vers_xyxy("2 0.5 0.3", 200, 200)


def test_lire_annotations_yolo(tmp_path: Path) -> None:
    """Vérifie la lecture des boîtes et classes depuis un couple image/label temporaire."""
    img_path = tmp_path / "images" / "test" / "echantillon.png"
    lbl_path = tmp_path / "labels" / "test" / "echantillon.txt"
    img_path.parent.mkdir(parents=True)
    lbl_path.parent.mkdir(parents=True)
    Image.new("RGB", (200, 200)).save(img_path)
    lbl_path.write_text("1 0.5 0.5 0.5 0.5\n", encoding="utf-8")

    boites, classes = pipeline.lire_annotations_yolo(img_path)
    assert classes.tolist() == [1]
    assert boites[0].tolist() == pytest.approx([50.0, 50.0, 150.0, 150.0])


def test_erreurs_fichiers_absents(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie les exceptions FileNotFoundError sur modèle et image absents."""
    monkeypatch.setattr(pipeline, "dossier_run", lambda _nom="neu_yolov8n": tmp_path / "inexistant")
    with pytest.raises(FileNotFoundError):
        pipeline.charger_modele_neu("neu_yolov8n")

    with pytest.raises(FileNotFoundError):
        pipeline.visualiser_predictions_image(tmp_path / "absente.jpg")


def test_dessiner_boites_pil() -> None:
    """Vérifie que l'image annotée conserve le type et les dimensions."""
    img = Image.new("RGB", (200, 200))
    out = pipeline.dessiner_boites_pil(
        img,
        np.array([[10.0, 10.0, 60.0, 60.0]]),
        np.array([0]),
        np.array([0.85]),
        ["crazing"],
    )
    assert isinstance(out, Image.Image)
    assert out.size == (200, 200)

def test_chemin_modele_base(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Vérifie la redirection des noms de poids vers le dossier models/."""
    monkeypatch.setattr(pipeline, "dossier_modeles", lambda: tmp_path)
    assert pipeline._chemin_modele_base("yolov8n.pt") == tmp_path / "yolov8n.pt"
    assert pipeline._chemin_modele_base("mobile_sam.pt") == tmp_path / "mobile_sam.pt"
