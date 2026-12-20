"""Classe pour déséquilibré le dataset."""

import logging
import random
from collections import defaultdict
from collections.abc import Callable
from typing import Any

Sampler = Callable[[list[dict]], list[dict]]
LOGGER = logging.getLogger(__name__)


class DataSampler:
	"""Classe utilitaire pour traiter le dataset de manière publique et plus simple.

	L'objectif est de déséquilibrer le dataset.
	"""

	# Fonctions utilitaires
	def _group_by_class(self, records: list[dict]) -> dict[str, list[dict[Any, Any]]]:
		"""Regroupe les images par classe d'images.

		Args:
			records (list[dict]) : la liste des images
		Returns:
			liste des images
		"""
		by_class: dict[str, list[dict]] = defaultdict(list)
		for r in records:
			by_class[r["image_class"]].append(r)

		return by_class

	def _validate_classes(self, given: set[str], valid: list[str]) -> None:
		"""Validation des arguments donnée en paramètres des listes.

		Args:
			given (set[str]) : les classes données
			valid (list[str]) : les classes valides

		Returns:
			None
		"""
		# Opération qui fait la différence entre la liste donnée et la valide,
		# on ne retient que les éléments qui sont dans la liste donnée par l'utilisateur
		unknown = given - set(valid)

		if unknown:
			raise ValueError(f"Classe inconnues {sorted(unknown)}")

	def _subsample(
			self,
			by_class: dict[str, list[dict]],
			*,
			class_fractions: dict[str, float] | None = None,
			class_counts: dict[str, int] | None = None,
			min_per_class: int = 1,
	) -> list[dict]:
		"""Cœur commun : sous-échantillonne et mélange de façon reproductible.

		Args:
			by_class (dict[str, list[dict]]) : regroupement des images par classe.
			class_fractions: Quantité en fraction de la présence des classes.
			class_counts (dict[str, int]) : compte des images de chaque classe
			min_per_class: Minimum d'images par classe.

		Returns:
		La liste des images avec les quantités par classe modifiée.
		"""
		classes = sorted(by_class)
		class_fractions = class_fractions or {}
		class_counts = class_counts or {}

		rng = random.Random(42)  # TODO modifié pour prendre en compte le RNG global
		out: list[dict] = []

		for c in classes:
			items = sorted(by_class[c], key=lambda r: r["image_id"])
			rng.shuffle(items)

			if c in class_counts:
				keep = min(class_counts[c], len(items))
			else:
				fraction = class_fractions.get(c, 1.0)
				keep = max(min_per_class, round(len(items) * fraction))

			out.extend(items[:keep])

		rng.shuffle(out)
		return out

	def _make_imbalanced_by_fractions(
			self,
			records: list[dict],
			class_fractions: dict[str, float],
			*,
			min_per_class: int = 1,
	) -> list[dict]:
		"""Sous-échantillonne selon une fraction par classe (ex : {'scratches' : 0.05}).

		La fonction va créer un déséquilibre selon les ratios donnés en entrée.
		Seul le split train sera affecté par le changement.

		Exemples:
			Sur une seule classe : fera en sorte que cette classe pèse 10% du total de train
			>>> class_fractions = {"crazing": 0.1}

			Sur plusieurs classes, on va appliquer les ratios.
			>>> class_fractions = {"crazing": 0.1, "pitted_surface": 0.25}

		Args:
			records (list[dict]) : liste des images
			class_fractions: Quantité en fraction de la présence des classes.
			min_per_class: Minimum d'images par classe.

		Returns:
		La liste des images avec les quantités par classe modifiée.
		"""
		by_class = self._group_by_class(records)
		self._validate_classes(set(class_fractions), sorted(by_class))
		return self._subsample(
			by_class,
			class_fractions=class_fractions,
			min_per_class=min_per_class,
		)

	def _make_imbalanced_by_counts(
			self,
			records: list[dict],
			class_counts: dict[str, int],
	) -> list[dict]:
		"""Sous-échantillonne en gardant un nombre exact d'images par classe.

		Exemples:
			Pour que "crazing" ait une quantité d'images égale a 15
			>>> class_counts = {"crazing" : 15}
			Pour plusieurs classes
			>>> class_counts = {"crazing" : 15, "pitted_surface" : 25}

		Args:
			records (list[dict]) : liste des images
			class_counts (dict[str, int]) : compte des images de chaque classe
		Returns:
			La liste des images avec les quantités par classe modifiée.
		"""
		by_class = self._group_by_class(records)
		self._validate_classes(set(class_counts), sorted(by_class))
		return self._subsample(by_class, class_counts=class_counts)

	def _make_imbalanced_by_factor(
			self,
			records: list[dict],
			imbalance_factor: float,
			*,
			min_per_class: int = 1,
	) -> list[dict]:
		"""Sous-échantillonne selon un profil long-tail exponentiel.

		Args:
			records (list[dict]) : liste des images
			imbalance_factor (float) : facteur pour la fonction exponentielle
			min_per_class (int) : Minimum d'images par classe

		Returns:
				La liste des images avec les quantités par classe modifiée.
		"""
		if imbalance_factor <= 0:
			raise ValueError("imbalance_factor doit être strictement positif.")

		by_class = self._group_by_class(records)
		classes = sorted(by_class)
		n = len(classes)

		if n <= 1:
			class_fractions = {c: 1.0 for c in classes}
		else:
			class_fractions = {c: (1 / imbalance_factor) ** (i / (n - 1)) for i, c in
			                   enumerate(classes)}

		return self._subsample(
			by_class,
			class_fractions=class_fractions,
			min_per_class=min_per_class,
		)

	# Fonctions publiques
	@staticmethod
	def by_factor(imbalance_factor: float, *, min_per_class: int = 1) -> Sampler:
		"""Créer un déséquilibre réaliste qui suit la loi exponentielle.

		Toutes les classes seront affectés pour suivre une loi exponentielle de facteur
		`imbalance_factor'.`
		Seul la quantité d'images est changé, pas la quantité d'instances.

		Args:
			imbalance_factor (float) : facteur d'ambulance
			min_per_class (int) : Minimum d'images par classe

		Returns:
		La liste des images avec les quantités par classe modifiée.
		"""

		def _apply(records: list[dict]) -> list[dict]:
			"""Applique le Sampler donnée.

			Applique le sampler à la liste d'images données en entrée.

			Args:
				records (list[dict]) : liste des images
			"""
			data_sampler = DataSampler()
			return data_sampler._make_imbalanced_by_factor(
				records=records, imbalance_factor=imbalance_factor, min_per_class=min_per_class
			)

		return _apply

	@staticmethod
	def by_counts(class_counts: dict[str, int]) -> Sampler:
		"""Créer un déséquilibre exact selon les classes donnes en paramètre et leurs quantités.

		Seulement les images données en paramètres seront affecté.
		Seul le split train sera affecté par le changement.

		Exemples:
			Pour que "crazing" ait une quantité d'images égale a 15
			>>> class_counts = {"crazing" : 15}
			Pour plusieurs classes
			>>> class_counts = {"crazing" : 15, "pitted_surface" : 25}

		Args:
			class_counts (dict[str, int]) : compte des images de chaque classe

		Returns:
		La liste des images avec les quantités par classe modifiée.
		"""
		LOGGER.info("_apply appeler")

		def _apply(records: list[dict]) -> list[dict]:
			"""Applique le Sampler donnée.

			Applique le sampler à la liste d'images données en entrée.

			Args:
				records (list[dict]) : liste des images
			"""
			data_sampler = DataSampler()
			return data_sampler._make_imbalanced_by_counts(records, class_counts=class_counts)

		return _apply

	@staticmethod
	def by_fractions(class_fractions: dict[str, float], *, min_per_class: int = 1) -> Sampler:
		"""Créer un déséquilibre suivant les divisions donnés en entrée.

		La fonction va créer un déséquilibre selon les fractions données en entrée.
		Seul le split train sera affecté par le changement.

		Exemples:
			Sur une seule classe : fera en sorte que cette classe soit égale à 10% d'elle-même.
			>>> class_fractions = {"crazing": 0.1}

			Sur plusieurs classes, on va appliquer les ratios.
			>>> class_fractions = {"crazing": 0.1, "pitted_surface": 0.25}

		Args:
			class_fractions: Quantité en fraction de la présence des classes.
			min_per_class: Minimum d'images par classe.

		Returns:
		La liste des images avec les quantités par classe modifiée.
		"""

		def _apply(records: list[dict]) -> list[dict]:
			"""Applique le Sampler donnée.

			Applique le sampler à la liste d'images données en entrée.

			Args:
				records (list[dict]) : liste des images
			"""
			data_sampler = DataSampler()
			return data_sampler._make_imbalanced_by_fractions(
				records=records,
				class_fractions=class_fractions,
				min_per_class=min_per_class,
			)

		return _apply
