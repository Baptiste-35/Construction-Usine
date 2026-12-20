import json
import logging
from collections import Counter
from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import torch
from torch.utils.data import DataLoader

# Init logger
LOGGER = logging.getLogger(__name__)


def plot_neudet_samples_with_boxes(loader: DataLoader, n: int = 8, ncols: int = 4) -> None:
    """Affiche n images du premier lot avec leurs boîtes englobantes.

    Args:
        loader (DataLoader): Le DataLoader contenant les données à afficher.
        n (int, optional): Le nombre d'exemples à afficher. Par défaut à 8.
        ncols (int, optional): Le nombre de colonnes dans la grille d'affichage. Par défaut à 4.

    Returns:
        None
    """
    sns.set_theme()

    classes = loader.dataset.classes  # Réccupère la liste des classes NEU-DET

    images, targets = next(iter(loader))  # tuples de longueur batch_size

    # Calculs pour la mise en forme du plot
    n = min(n, len(images))
    nrows = -(-n // ncols)

    cmap = plt.get_cmap("tab10")  # Couleur distincte par classe NEU-DET
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 4 * nrows))
    axes = axes.ravel()

    for ax, img, tgt in zip(axes, images[:n], targets[:n], strict=False):
        # conversion (C,H,W) tv_tensor -> (H,W,C) NumPy
        img_np = img.as_subclass(torch.Tensor).permute(1, 2, 0).numpy()
        ax.imshow(img_np.clip(0, 1))

        boxes = tgt["boxes"].as_subclass(torch.Tensor).tolist()
        labels = tgt["labels"].tolist()
        for (x1, y1, x2, y2), lbl in zip(boxes, labels, strict=True):
            color = cmap((lbl - 1) % 10)
            ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor=color, linewidth=2))
            ax.text(
                x1,
                y1 - 2,
                classes[lbl - 1],
                color="white",
                fontsize=8,
                bbox=dict(facecolor=color, pad=1, edgecolor="none"),
            )

        names = sorted({classes[label - 1] for label in labels})
        ax.set_title(f"{', '.join(names)} ({len(labels)} boîte(s))", fontsize=9)
        ax.axis("off")

    for ax in axes[n:]:  # masque les cases vides
        ax.axis("off")

    plt.title("Exemples de données NEU-DET")
    plt.tight_layout()
    plt.show()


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

    count_for_split = {}
    for n in names:
        values = list(stats[n][level].values())
        count_for_split[n] = round(max(values) / max(min(values), 1), 2)

    row = ""
    for ctn in count_for_split.values():
        row += f"{ctn:>16}"

    lines.append(f"{'Ratios':<18}" + row)

    counts = [total[c] for c in classes]
    ratio = max(counts) / max(min(counts), 1)
    lines.append(f"\nRatio d'imbalance total (max/min) : {ratio:.2f}")
    LOGGER.info("\n".join(lines))

    rare = [c for c in classes if total[c] / grand_total < rare_factor * uniform]
    return {"total": total, "rare": rare, "imbalance_ratio": ratio}


def plot_skab(skab_dataframe: pd.DataFrame, columns_to_display: list[str]):
    r"""Créer le graphique qui affiche les différentes données de SKAB (série temporelle).

    Args:
        skab_dataframe (pd.DataFrame) : le dataframe SKABa visualisé
        columns_to_display (list[str]) : la liste des colonnes à afficher. Seuls les colonnes du
                                        \ dataset sont acceptées
    """
    sns.set_theme()

    _fig, _ax = plt.subplots(1, 1, figsize=(9, 6.2))
    for col in columns_to_display:
        if col in skab_dataframe.columns:
            _ax.plot(skab_dataframe["datetime"], skab_dataframe[col], label=col)
        else:
            LOGGER.error(f"La colonne {col} n'existe pas sur le dataframe SKAB")

    title = ", ".join(columns_to_display)

    _ax.set_title("Affichage de " + title, fontsize=9)
    _ax.legend(fontsize=7)

    plt.show()


def plot_hist_classes_neu(neu_interim_json_path: str | Path) -> None:
    """Affiche l'histogramme de répartitions des classes d'images dans le dataset donnée.

    Args:
        neu_interim_json_path (str|Path) : chemin vers le fichier JSON a consulté

    Returns:
        None
    """
    if not Path(neu_interim_json_path).exists():
        raise FileNotFoundError("Le fichier spécifié est introuvable")

    with open(neu_interim_json_path) as f:
        sns.set_theme()

        neu_interim_json = json.load(f)

        types_in_images = [elt["image_class"] for elt in neu_interim_json]

        result = Counter(types_in_images)

        data = {"Classes": result.keys(), "Quantités": result.values()}
        df = pd.DataFrame(data)

        fig, ax = plt.subplots(1, 1, figsize=(9, 6))
        sns.barplot(x="Classes", y="Quantités", data=df, palette="Set2", hue="Classes",
                    legend=False)
        ax.axhline(
            y=sum(data["Quantités"]) / len(data["Quantités"]), color="red", linestyle="--",
            linewidth=2, label="Moyenne"
        )
        ax.legend()

        plt.title("Répartition des classes dans le dataset (sans splits)")
        plt.show()
