import torch


def get_device() -> torch.device:
    """Choisit automatiquement le meilleur matériel disponible et le renvoie.

    Returns:
        torch.device: Le matériel choisi.
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    return torch.device("cpu")

def get_threads() -> int:
    """Renvoie le nombre de threads disponibles.

    Returns:
        int: Le nombre de threads disponibles.
    """
    return torch.get_num_threads()

