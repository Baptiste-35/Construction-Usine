import json

import numpy as np
import pytest
from PIL import Image

from construction_usine.detection import baseline


def test_hsitogramme_normalisé():
	image = Image.fromarray(np.arange(64, dtype=np.uint8).reshape(8, 8))

	histogram = baseline.descripteurs_classiques(image, n_points=8, radius=1)

	assert histogram.shape == (10,)
	assert histogram.dtype == np.float32
	assert histogram.sum() == pytest.approx(1.0)
	assert np.all(histogram >= 0)


@pytest.mark.parametrize("n_points, radius", [(0, 1), (1, 0), (-1, 2), (2, -1)])
def test_descripteurs_classiques_param_invalides(n_points, radius):
	with pytest.raises(ValueError, match="strictement positifs"):
		baseline.descripteurs_classiques(Image.new("L", (4, 4)), n_points, radius)


def test_resoudre_chemin_image_chemin_du_record(tmp_path):
	image = tmp_path / "images" / "piece.jpg"
	image.parent.mkdir()
	image.touch()

	assert baseline.resoudre_chemin_image(
		{"image_path": "images/piece.jpg", "image_id": "fallback"}, tmp_path
	) == image


def test_resoudre_chemin_image_chemin_de_repli(tmp_path):
	image = tmp_path / "IMAGES" / "piece.jpg"
	image.parent.mkdir()
	image.touch()

	assert baseline.resoudre_chemin_image(
		{"image_path": "missing.jpg", "image_id": "piece"}, tmp_path
	) == image


def test_traitement_donnees__splits_et_descripteurs(
	tmp_path, monkeypatch
):
	data_dir = tmp_path / "data" / "processed" / "NEU-DET"
	images_dir = data_dir / "IMAGES"
	images_dir.mkdir(parents=True)
	splits = {
		"train": [{"image_id": "train", "image_class": "a"}],
		"val": [{"image_id": "val", "image_class": "b"}],
		"test": [{"image_id": "test", "image_class": "a"}],
	}
	for split, records in splits.items():
		(data_dir / f"{split}.json").write_text(json.dumps(records), encoding="utf-8")
		Image.new("RGB", (12, 12), color=(40, 80, 120)).save(images_dir / f"{split}.jpg")
	classes = ["a", "b"]
	(data_dir / "classes.json").write_text(json.dumps(classes), encoding="utf-8")
	monkeypatch.setattr(baseline, "ROOT", tmp_path)

	X_train, y_train, X_val, y_val, X_test, y_test, loaded_classes = (
		baseline.traitement_donnees(n_points=8, radius=1)
	)

	assert [len(X_train), len(X_val), len(X_test)] == [1, 1, 1]
	assert (y_train, y_val, y_test) == (["a"], ["b"], ["a"])
	assert loaded_classes == classes
	assert X_train[0].shape == (10,)


def test_baseline_detection_evalue_et_sauvegarde_le_modele(tmp_path, monkeypatch):
	X_train = np.array([[0.0, 0.0], [0.1, 0.0], [1.0, 1.0], [0.9, 1.0]])
	y_train = np.array(["a", "a", "b", "b"])
	X_val = np.array([[0.05, 0.0], [0.95, 1.0]])
	y_val = np.array(["a", "b"])
	X_test, y_test = X_val.copy(), y_val.copy()
	monkeypatch.setattr(
		baseline,
		"traitement_donnees",
		lambda *args: (X_train, y_train, X_val, y_val, X_test, y_test, ["a", "b"]),
	)
	saved = []
	monkeypatch.setattr(baseline, "save", lambda model, path: saved.append((model, path)))
	monkeypatch.setattr(baseline, "ROOT", tmp_path)

	result = baseline.baseline_detection(C_VALUES=[0.1, 1.0], RADIUS=1, N_POINTS=8)

	assert result["best_c"] in [0.1, 1.0]
	assert result["classes"] == ["a", "b"]
	assert result["validation_accuracy"] == pytest.approx(1.0)
	assert result["test_accuracy"] == pytest.approx(1.0)
	assert result["model_path"] == tmp_path / "models" / "baseline.pt"
	assert result["classification_report"]["a"]["support"] == 1
	assert result["inference_time"] >= 0
	assert len(saved) == 1
	assert saved[0][1] == result["model_path"]


def test_baseline_detection_rejette_un_train_a_une_seule_classe(monkeypatch):
	monkeypatch.setattr(
		baseline,
		"traitement_donnees",
		lambda *args: (
			np.array([[0.0], [1.0]]),
			np.array(["a", "a"]),
			np.array([[0.0]]),
			np.array(["a"]),
			np.array([[0.0]]),
			np.array(["a"]),
			["a"],
		),
	)

	with pytest.raises(ValueError, match="au moins deux classes"):
		baseline.baseline_detection()
