"""Préparation et chargement du dataset NEU-DET pour PyTorch.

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
import random
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from typing import Callable, _T_co

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import tv_tensors
from torchvision.transforms import v2

from construction_usine.config import *

SPLITS = ("train", "val", "test")
HANDLER = dict[str, Any]
# Init logger
LOGGER = logging.getLogger(__name__)

def get_transforms(train: bool = False) -> v2.Compose:
    """Construit la chaîne de transformations pour un découpage plsu équilibré avec de la data augmentation
    Args:
        train: Si ``True``, ajoute des augmentations (flips horizontaux et verticaux).
            Les boîtes englobantes sont transformées en même temps que l'image.

    Returns:
        Une transformation ``torchvision.transforms.v2`` applicable à ``(image, target)``.
    """
    steps: list = [v2.ToImage()]
    if train:
        steps += [v2.RandomHorizontalFlip(0.5), v2.RandomVerticalFlip(0.5)]
    steps += [v2.ToDtype(torch.float32, scale=True),
              v2.SanitizeBoundingBoxes()]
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

        boxes = torch.tensor(
            record["boxes"], dtype=torch.float32).reshape(-1, 4)
        labels = torch.tensor(
            [self.class_to_idx[name] for name in record["labels"]], dtype=torch.int64
        )

        target = {
            "boxes": tv_tensors.BoundingBoxes(
                boxes, format="XYXY", canvas_size=(record["height"], record["width"])
            ),
            "labels": labels,
            "image_id": index,
            "area": (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]),
            "iscrowd": torch.zeros(len(labels), dtype=torch.int64),
        }

        image = tv_tensors.Image(image)
        return self.transforms(image, target)

class NEUDETController:
    def __init__(self):
        cfg = ConfigController.get_config().cfg
        self.config_handler = {
            "dataset_dir": ROOT / cfg["local_paths"]["raw_dir"]
                           / cfg["kaggle_handles"]["neu_det_dataset"].split("/")[1] / "NEU-DET",
            "interim_dir": ROOT / cfg["local_paths"]["interim_dir"] / "NEU-DET",
            "processed_dir": ROOT / cfg["local_paths"]["processed_dir"] / "NEU-DET",
            "seed": cfg["App"]["datasets"]["seed"],
            "ratios": cfg["App"]["datasets"]["neu_ratios"],
        }

    @staticmethod
    def collate_fn(batch: list[tuple]) -> tuple[_T_co]:
        """Assemble un lot d'éléments ayant un nombre variable de boîtes.

        Args:
            batch: Liste de tuples ``(image, target)``.

        Returns:
            Un tuple ``(images, targets)``, chacun étant un tuple de longueur ``batch_size``.
        """
        return tuple(zip(*batch))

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
        root = ET.parse(xml_path).getroot()

        filename = root.findtext("filename", default=xml_path.stem)
        image_id = Path(filename).stem

        # Crée le chemin complet vers l'image (supposition que l'image existe)
        file_path = self.config_handler["dataset_dir"] / "IMAGES" / filename

        # Vérification réel de la précense de l'image dans les dossiers
        if not Path(file_path).exists():
            raise FileNotFoundError(
                f"Image introuvable pour l'annotation {xml_path.name}")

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

        Args:
            dataset_dir: Racine du dataset (contient ``annotations/`` et ``Images/``).
            interim_dir: Dossier de sortie des fichiers intermédiaires.

        Returns:
            La liste des enregistrements (un par image).

        Raises:
            FileNotFoundError: Si le dossier d'annotations est absent ou vide.
        """
        annotations_dir = self.config_handler["dataset_dir"] / "ANNOTATIONS"

        xml_files = sorted(annotations_dir.rglob("*.xml"))
        if not xml_files:
            raise FileNotFoundError(
                f"Aucun fichier XML trouvé dans {annotations_dir}")

        records = [self.parse_annotation(Path(xml.__str__()))
                   for xml in xml_files]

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
            records: Enregistrements issus de ``build_interim``.
            ratios: Proportions ``(train, val, test)``, de somme égale à 1.
            seed: Graine aléatoire pour la reproductibilité.

        Returns:
            Un dictionnaire ``{"train": [...], "val": [...], "test": [...]}``.

        Raises:
            ValueError: Si la somme des proportions n'est pas égale à 1.
        """
        ratios = self.config_handler["ratios"] # Sert de simplificateur de style de code
        total_ratios = sum(ratios)

        if abs(total_ratios- 1.0) > 1e-6:
            raise ValueError(
                f"La somme des ratios doit valoir 1 (reçu : {total_ratios})")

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
            splits["val"] += items[n_train: n_train + n_val]
            splits["test"] += items[n_train + n_val:]

        # Mélange final pour ne pas avoir les classes regroupées
        for name in SPLITS:
            rng.shuffle(splits[name])
        return splits

    def save_processed(self,
            splits: dict[str, list[dict]], classes: list[str], processed_dir: Path
    ) -> None:
        """Sauvegarde les découpages et le mapping des classes dans ``/processed``.

        Args:
            splits: Dictionnaire retourné par ``split_records``.
            classes: Liste ordonnée des noms de classes.
            processed_dir: Dossier de sortie.
        """
        processed_dir.mkdir(parents=True, exist_ok=True)
        for name, records in splits.items():
            (processed_dir / f"{name}.json").write_text(
                json.dumps(records, indent=2), encoding="utf-8"
            )
        (processed_dir / "classes.json").write_text(json.dumps(classes, indent=2), encoding="utf-8")

    def prepare_dataset(
            self,
            force: bool = False,
    ) -> tuple[dict[str, list[dict]], list[str]]:
        """Exécute (ou recharge) le prétraitement complet du dataset.

        Si les fichiers de ``/processed`` existent déjà, ils sont simplement relus,
        ce qui garantit des découpages identiques d'une exécution à l'autre.

        Args:
            dataset_dir: Racine du dataset.
            interim_dir: Dossier des étapes intermédiaires.
            processed_dir: Dossier des données prétraitées finales.
            ratios: Proportions ``(train, val, test)``.
            seed: Graine aléatoire du découpage.
            force: Si ``True``, refait tout le prétraitement même si les fichiers existent.

        Returns:
            Un tuple ``(splits, classes)``.
        """
        expected = [self.config_handler["processed_dir"] /
                    f"{name}.json" for name in SPLITS] + [self.config_handler["processed_dir"] / "classes.json"]
        if not force and all(p.exists() for p in expected):
            splits = {
                name: json.loads(
                    (self.config_handler["processed_dir"] / f"{name}.json").read_text(encoding="utf-8"))
                for name in SPLITS
            }
            classes = json.loads(
                (self.config_handler["processed_dir"] / "classes.json").read_text(encoding="utf-8"))
            return splits, classes

        records = self.build_interim()
        classes = sorted({label for r in records for label in r["labels"]})
        ratios = [self.config_handler["ratios"]["train"],
                  self.config_handler["ratios"]["val"], self.config_handler["ratios"]["test"]]

        splits = self.split_records(
            records)
        self.save_processed(splits, classes, self.config_handler["processed_dir"])
        return splits, classes

    # Étape 4 : DataLoaders
    def get_dataloaders(
        self,
        batch_size: int = 16,
        num_workers: int = 2,
        to_rgb: bool = True,
        force: bool = False,
    ) -> dict[str, DataLoader]:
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

        splits, classes = self.prepare_dataset(force)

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


    def make_pytorch_dataloader(self) -> dict[str, DataLoader]:
        """
        applique la pipeline complète de configuration et création des dataloaders.
        Ceux-ci sont sauvegardés sous processed

        Returns:
            dict[str, Dataloader]: le dictionnaire des 3 dataloaders créer sur Neu-DET (train, val, test)
        """

        loaders = self.get_dataloaders(batch_size=8, num_workers=0)

        log_str = f"Neu-det séparation du dataset selon les ratios suivants : {self.config_handler['ratios']}"
        for split_name, loader in loaders.items():
            log_str += f"\n\t{split_name:>5} : {len(loader.dataset)} images, {len(loader)} lots"

        LOGGER.info(log_str)
        return loaders


    # Chargement à froid des JSON
    def load_splits_from_json(self) -> tuple[dict[str, list[dict]], list[str]]:
        """Relit uniquement les JSON de ``/processed`` (aucun rebuild ou séparation).
        Attention : si on change les ratios, il faut relancer make_pytorch_dataloader() AVANT d'appeler cetet fonction.

        Raises:
            FileNotFoundError: Si un des fichiers attendus est absent.
        """
        expected = [self.config_handler["processed_dir"] / f"{n}.json" for n in SPLITS] + [self.config_handler["processed_dir"] / "classes.json"]
        missing = [p.name for p in expected if not p.exists()]
        if missing:
            raise FileNotFoundError(
                f"Fichiers manquants dans {self.config_handler['processed_dir']} : {missing}. "
                "Lance d'abord make_pytorch_dataloader()."
            )
        splits = {
            n: json.loads((self.config_handler["processed_dir"]  / f"{n}.json").read_text(encoding="utf-8"))
            for n in SPLITS
        }
        classes = json.loads((self.config_handler["processed_dir"]  / "classes.json").read_text(encoding="utf-8"))
        return splits, classes


    def load_neu_dataloader(
            self,
        batch_size: int = 8, num_workers: int = 0, to_rgb: bool = True
    ) -> dict[str, DataLoader]:
        """Démarrage à froid : recrée les DataLoaders depuis les JSON déjà générés."""
        splits, classes = self.load_splits_from_json(self.config_handler["processed_dir"])

        generator = torch.Generator().manual_seed(self.config_handler["seed"])
        loaders = {}
        for name in SPLITS:
            is_train = name == "train"
            dataset = NEUDETDataset(
                splits[name], classes,
                dataset_dir=self.config_handler["dataset_dir"],
                transforms=get_transforms(train=is_train),
                to_rgb=to_rgb,
            )
            loaders[name] = DataLoader(
                dataset, batch_size=batch_size, shuffle=is_train,
                num_workers=num_workers, collate_fn=self.collate_fn,
                generator=generator if is_train else None,
                pin_memory=torch.cuda.is_available(),
            )
        LOGGER.info("Démarrage à froid NEU-DET : " + ", ".join(
            f"{n}={len(l.dataset)} images" for n, l in loaders.items()))
        return loaders

    # Utilitaire
    def splits_from_loaders(loaders: dict[str, DataLoader]) -> dict[str, list[dict]]:
        """Extrait les enregistrements bruts des loaders déjà construits."""
        return {name: loader.dataset.records for name, loader in loaders.items()}


    def count_classes(splits: dict[str, list[dict]]) -> dict[str, dict]:
        """Compte images et instances (boîtes) par classe, pour chaque split."""
        return {
            name: {
                "images": Counter(r["image_class"] for r in records),
                "instances": Counter(lbl for r in records for lbl in r["labels"]),
            }
            for name, records in splits.items()
        }


    def report_class_balance(
            self,
        stats: dict[str, dict],
        classes: list[str],
        level: str = "instances",
        rare_factor: float = 0.5,
    ) -> dict:
        """Affiche la distribution par split et détecte les classes rares.

        Args:
            stats: Sortie de ``count_classes``.
            classes: Liste ordonnée des classes.
            level: ``"images"`` ou ``"instances"``.
            rare_factor: Une classe est dite rare si sa part globale est
                < ``rare_factor`` × part uniforme (1 / nb_classes).

        Returns:
            ``{"total": Counter, "rare": [...], "imbalance_ratio": float}``.
        """
        names = list(stats)
        total = Counter()
        for n in names:
            total.update(stats[n][level])
        grand_total = sum(total.values())
        uniform = 1 / len(classes)

        header = f"{'classe':<18}" + "".join(f"{n:>16}" for n in names) + f"{'total':>9}{'part':>8}"
        lines = [f"\n=== Distribution ({level}) ===", header, "-" * len(header)]
        for cls in classes:
            row = f"{cls:<18}"
            for n in names:
                c = stats[n][level].get(cls, 0)
                split_total = sum(stats[n][level].values()) or 1
                row += f"{c:>8} ({c / split_total:>5.1%})"
            share = total[cls] / grand_total
            flag = "  <- RARE" if share < rare_factor * uniform else ""
            lines.append(row + f"{total[cls]:>9}{share:>8.1%}{flag}")

        counts = [total[c] for c in classes]
        ratio = max(counts) / max(min(counts), 1)
        lines.append(f"\nRatio d'imbalance (max/min) : {ratio:.2f}")
        print("\n".join(lines))

        rare = [c for c in classes if total[c] / grand_total < rare_factor * uniform]
        return {"total": total, "rare": rare, "imbalance_ratio": ratio}
