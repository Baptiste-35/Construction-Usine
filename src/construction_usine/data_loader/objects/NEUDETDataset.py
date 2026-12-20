from collections.abc import Callable
from pathlib import Path

import torch
import torchvision.transforms as tv_tensors
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import v2


def get_transforms(train: bool = False) -> v2.Compose:
	"""Transformateur d'images pour data augmentation.

	Construit la chaîne de transformations pour un découpage
	plus équilibré avec de la data augmentation.

	Args:
		train: Si ``True``, ajoute des augmentations (flips horizontaux et verticaux).
			Les boîtes englobantes sont transformées en même temps que l'image.

	Returns:
		Une transformation ``torchvision.transforms.v2`` applicable à ``(image, target)``.

	"""
	steps: list[Callable] = [v2.ToImage()]
	if train:
		steps += [v2.RandomHorizontalFlip(0.5), v2.RandomVerticalFlip(0.5)]
	steps += [v2.ToDtype(torch.float32, scale=True), v2.SanitizeBoundingBoxes()]
	return v2.Compose(steps)


class NEUDETDataset(Dataset):
	"""Dataset de détection de défauts NEU-DET au format torchvision.

	Chaque élément est un tuple ``(image, target)`` où ``target`` est un dictionnaire
	contenant ``boxes`` (``BoundingBoxes`` au format XYXY), ``labels`` (indices à partir
	de 1, l'indice 0 étant réservé au fond), ``image_id``, ``area`` et ``iscrowd``.

	Attributes:
		records: Enregistrements du découpage courant.
		classes: Noms des classes (l'indice 0 de ``class_to_idx`` est le fond).
		class_to_idx: Mapping ``nom_de_classe -> indice``.
	"""

	def __init__(
			self,
			records: list[dict],
			classes: list[str],
			dataset_dir: Path,
			transforms: Callable | None = None,
			to_rgb: bool = True,
	) -> None:
		"""Initialise le dataset.

		Args:
			records: Enregistrements d'un découpage (train, val ou test).
			classes: Liste ordonnée des noms de classes.
			dataset_dir: Racine du dataset, pour résoudre les chemins d'images.
			transforms: Transformation appliquée à ``(image, target)`` (torchvision v2).
				Par défaut : conversion en tenseur float32 normalisé dans [0, 1].
			to_rgb: Si ``True``, convertit les images en niveaux de gris vers 3 canaux
				(requis par la plupart des modèles pré-entraînés).
		"""
		self.records = records
		self.classes = classes
		self.class_to_idx = {name: i + 1 for i, name in enumerate(classes)}
		self.dataset_dir = Path(dataset_dir)
		self.to_rgb = to_rgb
		self.transforms = transforms or get_transforms(train=False)

	def __len__(self) -> int:
		"""Retourne le nombre d'images du découpage."""
		return len(self.records)

	def __getitem__(self, index: int) -> tuple[torch.Tensor, dict]:
		"""Charge une image et sa cible.

		Args:
			index: Indice de l'image.

		Returns:
			Un tuple ``(image, target)``.
		"""
		record = self.records[index]

		image = Image.open(self.dataset_dir / record["image_path"])
		image = image.convert("RGB" if self.to_rgb else "L")

		boxes = torch.tensor(record["boxes"], dtype=torch.float32).reshape(-1, 4)
		labels = torch.tensor([self.class_to_idx[name] for name in record["labels"]],
		                      dtype=torch.int64)

		target = {
			"boxes": tv_tensors.BoundingBoxes(boxes, format="XYXY",
			                                  canvas_size=(record["height"], record["width"])),
			"labels": labels,
			"image_id": index,
			"area": (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]),
			"iscrowd": torch.zeros(len(labels), dtype=torch.int64),
		}

		image = tv_tensors.Image(image)
		return self.transforms(image, target)
