import logging
from collections import Counter

from torch.utils.data import DataLoader

# Init logger
LOGGER = logging.getLogger(__name__)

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

    counts = [total[c] for c in classes]
    ratio = max(counts) / max(min(counts), 1)
    lines.append(f"\nRatio d'imbalance (max/min) : {ratio:.2f}")
    print("\n".join(lines))

    rare = [c for c in classes if total[c] / grand_total < rare_factor * uniform]
    return {"total": total, "rare": rare, "imbalance_ratio": ratio}
