"""Préparation et chargement du dataset NEU-DET pour PyTorch.

En plus de fournir des méthodes pour charger le dataset complet, la pipeline fournit aussi
des méthodes pour déséquilibrer le dataset.
Pipeline :
    1. Parsing des annotations XML (format Pascal VOC) -> ``/interim/annotations.json``
    2. Découpage stratifié train / validation / test -> ``/processed/{split}.json``
    3. ``Dataset`` PyTorch au format attendu par les modèles de détection
       de torchvision (Faster R-CNN, RetinaNet, etc.).
    4. ``DataLoader`` pour chaque découpage.

Exemple:
    >>> loaders = NEUDETController.get_dataloaders(batch_size=16)
    >>> images, targets = next(iter(loaders["train"]))
"""

from __future__ import annotations

import json
import logging
import random
import xml.etree.ElementTree as xmlET
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from construction_usine.data_loader.objects.DataSampler import Sampler
from construction_usine.data_loader.objects.NEUDETDataset import NEUDETDataset, get_transforms
from construction_usine.tools.config import ROOT, ConfigController

SPLITS = ("train", "val", "test")
HANDLER = dict[str, Any]
# Init logger
LOGGER = logging.getLogger(__name__)

class NEUDETController:
    """Classe de contrôle pour le jeu de données Neu-DET.

    Fonctions:
    - Création des dataloaders pour le jeu de données Neu-DET
    - Vérifie les données (présence des boites associés aux images, pas de XML orphelins).

    """

    def __init__(self):
        """Initialise le contrôleur pour le jeu de données Neu-DET."""
        cfg = ConfigController.get_config().cfg
        self.config_handler = {
            "dataset_dir": ROOT / cfg["local_paths"]["raw_dir"] / "NEU-DET",
            "interim_dir": ROOT / cfg["local_paths"]["interim_dir"] / "NEU-DET",
            "processed_dir": ROOT / cfg["local_paths"]["processed_dir"] / "NEU-DET",
            "test_dir": ROOT / cfg["local_paths"]["processed_dir"] / "NEU-DET-imabalanced",
            "seed": cfg["App"]["datasets"]["seed"],
            "ratios": cfg["App"]["datasets"]["neu_ratios"],
        }

    def get_classes(self) -> list[str]:
        """Retourne toutes les classes de défauts extraites du dataset.

        Returns:
            list[str]: Liste contenant les classes de défauts
        """
        classes_path = ROOT / self.config_handler["processed_dir"] / "classes.json"

        with open(classes_path) as file:
            data = json.load(file)
        return list(data)

    def get_mapping(self) -> dict[str, int]:
        """Retourne toutes les classes de défauts extraites du dataset.

           Returns:
               dict[str, int]: Liste contenant les classes de défauts
           """
        classes_path = ROOT / self.config_handler["processed_dir"] / "classes.json"

        with open(classes_path) as file:
            data = json.load(file)
        return data

    @staticmethod
    def collate_fn(batch: list[tuple]) -> tuple:
        """Assemble un lot d'éléments ayant un nombre variable de boîtes.

        Args:
            batch: Liste de tuples ``(image, target)``.

        Returns:
            Un tuple ``(images, targets)``, chacun étant un tuple de longueur ``batch_size``.
        """
        return tuple(zip(*batch, strict=False))

    # Étape 1 : parsing des annotations (-> /interim)
    def parse_annotation(self, xml_path: Path) -> dict:
        """Parse un fichier d'annotation XML au format Pascal VOC.

        Args:
            xml_path: Chemin du fichier XML à lire.

        Returns:
            Un dictionnaire avec les clés ``image_id``, ``image_path`` (relatif à la
            racine du dataset), ``width``, ``height``, ``image_class``, ``boxes``
            (liste de ``[xmin, ymin, xmax, ymax]``) et ``labels`` (liste de noms de classes).

        Raises:
            FileNotFoundError: Si l'image associée à l'annotation est introuvable.
        """
        root = xmlET.parse(xml_path).getroot()

        filename = root.findtext("filename", default=xml_path.stem)
        image_id = Path(filename).stem

        # Crée le chemin complet vers l'image (supposition que l'image existe)
        file_path = self.config_handler["dataset_dir"] / "IMAGES" / (filename.split(".")[0] + ".jpg")

        # Vérification réelle de la presence de l'image dans les dossiers
        if not file_path.exists():
            raise FileNotFoundError(f"Image introuvable pour l'annotation {xml_path.name}, chemin donnée : {image_id}")

        size = root.find("size")
        if size is None:
            raise ValueError(f"Taille introuvable pour l'annotation {xml_path.name}")

        width = int(str(size.findtext("width")))
        height = int(str(size.findtext("height")))

        # Sérialisation
        boxes, labels = [], []
        for obj in root.iter("object"):
            bndbox = obj.find("bndbox")
            if bndbox is None:
                continue
            xmin = float(str(bndbox.findtext("xmin")))
            ymin = float(str(bndbox.findtext("ymin")))
            xmax = float(str(bndbox.findtext("xmax")))
            ymax = float(str(bndbox.findtext("ymax")))
            # Les boîtes dégénérées (aire nulle) font planter les losses de détection
            if xmax <= xmin or ymax <= ymin:
                continue
            boxes.append([xmin, ymin, xmax, ymax])
            labels.append(obj.findtext("name"))

        # Dans NEU-DET, une image contient un seul type de défaut : on prend la classe majoritaire
        image_class = Counter(labels).most_common(1)[0][0] if labels else "unknown"

        return {
            "image_id": image_id,
            "image_path": str(file_path),
            "width": width,
            "height": height,
            "image_class": image_class,
            "boxes": boxes,
            "labels": labels,
        }

    def build_interim(self) -> list[dict]:
        """Parse toutes les annotations XML et sauvegarde le résultat dans ``/interim``.

        Returns:
            La liste des enregistrements (un par image).

        Raises:
            FileNotFoundError: Si le dossier d'annotations est absent ou vide.
        """
        annotations_dir = self.config_handler["dataset_dir"] / "ANNOTATIONS"

        xml_files = sorted(annotations_dir.rglob("*.xml"))
        if not xml_files:
            raise FileNotFoundError(f"Aucun fichier XML trouvé dans {annotations_dir}")

        records = [self.parse_annotation(xml) for xml in xml_files]

        self.config_handler["interim_dir"].mkdir(parents=True, exist_ok=True)
        (self.config_handler["interim_dir"] / "annotations.json").write_text(
            json.dumps(records, indent=2), encoding="utf-8"
        )
        return records

    # Étape 2 : découpage train / val / test (-> /processed)
    def split_records(
        self,
        records: list[dict],
    ) -> dict[str, list[dict]]:
        """Découpe les enregistrements en train / val / test de façon stratifiée.

        Le découpage est fait au niveau des images (jamais au niveau des objets) pour
        éviter toute fuite de données entre les ensembles, et stratifié par classe
        afin de conserver la même proportion de défauts dans chaque ensemble.

        Args:
            records: Enregistrements issus de ``build_interim``

        Returns:
            Un dictionnaire ``{"train": [...], "val": [...], "test": [...]}``.

        Raises:
            ValueError: Si la somme des proportions n'est pas égale à 1.
        """
        ratios = list(self.config_handler["ratios"].values())  # Sert de simplificateur de style de code

        total_ratios = sum(ratios)

        if abs(total_ratios - 1.0) > 1e-6:
            raise ValueError(f"La somme des ratios doit valoir 1 (reçu : {total_ratios})")

        by_class: dict[str, list[dict]] = defaultdict(list)
        for record in records:
            by_class[record["image_class"]].append(record)

        rng = random.Random(self.config_handler["seed"])
        splits: dict[str, list[dict]] = {name: [] for name in SPLITS}

        for cls in sorted(by_class):
            items = sorted(by_class[cls], key=lambda r: r["image_id"])
            rng.shuffle(items)
            n_train = round(len(items) * ratios[0])
            n_val = round(len(items) * ratios[1])
            splits["train"] += items[:n_train]
            splits["val"] += items[n_train : n_train + n_val]
            splits["test"] += items[n_train + n_val :]

        # Mélange final pour ne pas avoir les classes regroupées
        for name in SPLITS:
            rng.shuffle(splits[name])
        return splits

    def prepare_dataset(
        self,
            *,
        force: bool = False,
    ) -> tuple[dict[str, list[dict]], list[str]]:
        """Exécute (ou recharge) le prétraitement complet du dataset.

        Si les fichiers de ``/processed`` existent déjà, ils sont simplement relus,
        ce qui garantit des découpages identiques d'une exécution à l'autre.

        Args:
            force: Si ``True``, refait tout le prétraitement même si les fichiers existent.

        Returns:
            Un tuple ``(splits, classes)``.
        """
        expected = [self.config_handler["processed_dir"] / f"{name}.json" for name in SPLITS] + [
            self.config_handler["processed_dir"] / "classes.json"
        ]
        if not force and all(p.exists() for p in expected):
            return self.make_splits()

        records = self.build_interim()
        classes = list(sorted({label for r in records for label in r["labels"]}))

        splits = self.split_records(records)

        return splits, classes

    # Étape 4 : DataLoaders
    def get_dataloaders(
        self,
            *,
        batch_size: int = 16,
        num_workers: int = 2,
        to_rgb: bool = True,
        force: bool = False,
    ) -> list[dict[str, DataLoader[Any]]]:
        """Prépare le dataset et retourne un ``DataLoader`` par découpage.

        Args:
            batch_size: Taille des lots.
            num_workers: Nombre de processus de chargement.
            to_rgb: Convertit les images en 3 canaux si ``True``.
            force: Refait le prétraitement même si ``/processed`` existe déjà.

        Returns:
            Un dictionnaire ``{"train": DataLoader, "val": DataLoader, "test": DataLoader}``.
            Les noms de classes sont accessibles via ``loaders["train"].dataset.classes``.
        """
        splits, classes = self.prepare_dataset(force=force)
        self.save_processed(splits, classes, self.config_handler["processed_dir"])

        return self.to_neu_dataloader(splits, classes, to_rgb=to_rgb, batch_size=batch_size,
                                      num_workers=num_workers)

    def to_neu_dataloader(
            self,
            splits: dict[str, list[dict]],
            classes: list[str],
            *,
            batch_size: int = 16,
            num_workers: int = 2,
            to_rgb: bool = True,
    ) -> list[dict[str, DataLoader]]:
        """Dernière étape : convertis les splits JSON en datalodaer torch.

        Args:
            splits (dict[str, list[dict]]) : les splits train, test, val en format JSON
            classes (list[str]) : les classes du dataset
            batch_size (int) : taille des batches en nombre d'images. Defaults to 16.
            num_workers (int) : nombre de processus. Defaults to 2.
            to_rgb (bool) : Conversion en RGB. Defaults to ``True``.

        Returns:
            Les 3 dataloaders qui correspondent aux splits.
        """
        generator = torch.Generator().manual_seed(self.config_handler["seed"])
        loaders = {}
        for name in SPLITS:
            is_train = name == "train"
            dataset = NEUDETDataset(
                splits[name],
                classes,
                dataset_dir=self.config_handler["dataset_dir"],
                transforms=get_transforms(train=is_train),
                to_rgb=to_rgb,
            )
            loaders[name] = DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=is_train,
                num_workers=num_workers,
                collate_fn=self.collate_fn,
                generator=generator if is_train else None,
                pin_memory=torch.cuda.is_available(),
            )
        return loaders

    def make_splits(self) -> tuple[dict[str, list[dict]], list[str]]:
        """Créer les splits et les classes en suivant les ratios définis dans la configuration.

        Returns:
             Les splits et les classes.
        """
        splits = {
            n: json.loads((self.config_handler["processed_dir"] / f"{n}.json").read_text(encoding="utf-8"))
            for n in SPLITS
        }
        classes = list(json.loads(
            (self.config_handler["processed_dir"] / "classes.json").read_text(encoding="utf-8")))
        return splits, classes

    def get_neu_dataloaders(
        self, batch_size: int = 8, num_workers: int = 0, to_rgb: bool = True
    ) -> dict[str, DataLoader]:
        """Renvoie les dataloader pour NEU-DET.

        Applique la pipeline complète de configuration et création des dataloaders.
        Ceux-ci sont sauvegardés sous processed.

        Args:
           batch_size (int) : taille des batches en nombre d'images. Defaults to 16.
            num_workers (int) : nombre de processus. Defaults to 2.
            to_rgb (bool) : Conversion en RGB. Defaults to ``True``.
        Returns:
            Renvoie les loaders classiques.
        """
        loaders = self.get_dataloaders(batch_size=batch_size, num_workers=num_workers,
                                       to_rgb=to_rgb)
        LOGGER.info(
            "Démarrage à froid NEU-DET : "
            + ", ".join(f"{n_image}={len(loader.dataset)} images" for n_image, loader in loaders.items())
        )

        log_str = f"Neu-det séparation du dataset selon les ratios suivants : {self.config_handler['ratios']}"

        for split_name, loader in loaders.items():
            log_str += f"\n\t{split_name:>5} : {len(loader.dataset)} images, {len(loader)} lots"

        LOGGER.info(log_str)

        return loaders

    def get_imbalanced_dataloaders(
            self,
            *,
            sampler: Sampler | None = None,
            batch_size: int = 16,
            num_workers: int = 2,
            to_rgb: bool = True,
    ):
        """Créer un déséquilibre suivant les ratios données en entrées.

        La fonction va créer un déséquilibre selon les ratios données en entrée.
        Seul le split train sera affecté par le changement.

        Exemples:
            Sur une seule classe : fera en sorte que cette classe pèse 10% du total de train
            >>> class_fractions = {"crazing" : 0.1}

            Sur plusieurs classes, on va appliquer les ratios.
            >>> class_fractions = {"crazing" : 0.1, "pitted_surface" : 0.25}

        Args:
            sampler (Sampler | None) : le type de sampler a utilisé
            batch_size (int) : taille des batches en nombre d'images. Defaults to 16.
            num_workers (int) : nombre de processus. Defaults to 2.
            to_rgb (bool) : Conversion en RGB. Defaults to ``True``.

        Returns:
            Les 3 dataloaders qui correspondent aux splits.
        """
        splits, classes = self.make_splits()

        if sampler is not None:
            splits["train"] = sampler(splits["train"])
            self.save_processed(splits, classes, self.config_handler["test_dir"])

        loaders = self.to_neu_dataloader(
            splits,
            classes,
            to_rgb=to_rgb,
            batch_size=batch_size,
            num_workers=num_workers,
        )
        return loaders, classes

    @staticmethod
    def save_processed(splits: dict[str, list[dict]], classes: list[str], processed_dir: Path) -> None:
        """Sauvegarde les découpages et le mapping des classes dans ``/processed``.

        Args:
            splits: Dictionnaire retourné par ``split_records``.
            classes: Liste ordonnée des noms de classes.
            processed_dir: Dossier de sortie.
        """
        processed_dir.mkdir(parents=True, exist_ok=True)
        for name, records in splits.items():
            (processed_dir / f"{name}.json").write_text(json.dumps(records, indent=2), encoding="utf-8")

        class_to_idx = {name: i + 1 for i, name in enumerate(classes)}
        (processed_dir / "classes.json").write_text(json.dumps(class_to_idx, indent=2),
                                                    encoding="utf-8")
