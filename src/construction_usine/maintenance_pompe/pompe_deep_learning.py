import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from construction_usine.maintenance_pompe.AutoencodeurConv1d import AutoencodeurConv1D
from construction_usine.maintenance_pompe.pompe_utils import evaluer_scores
from construction_usine.tools.environment import get_device, set_seed

def entrainer_ae(
    X_train: np.ndarray,
    canaux: int = 8,
    epochs: int = 15,
    lr: float = 1e-3,
    batch_size: int = 64,
    seed: int = 42,
):
    """Entraîne l'autoencodeur convolutif 1D sur des fenêtres saines.

    Args:
        X_train (np.ndarray): Fenêtres d'entraînement saines de forme (B, C, T).
        canaux (int, optional): Nombre de canaux de la première couche convolutive.
            Defaults to 8.
        epochs (int, optional): Nombre d'époques d'entraînement. Defaults to 15.
        lr (float, optional): Taux d'apprentissage de l'optimiseur Adam. Defaults to 1e-3.
        batch_size (int, optional): Taille des mini-lots. Defaults to 64.
        seed (int, optional): Graine aléatoire pour la reproductibilité. Defaults to 42.

    Returns:
        tuple[torch.nn.Module, list[float], float]: Tuple contenant le modèle entraîné,
            la liste des pertes MSE moyennes par époque, et la durée d'entraînement en secondes.
    """
    set_seed(seed)

    device = get_device()
    modele = AutoencodeurConv1D(n_capteurs=X_train.shape[1], canaux=canaux).to(device)
    dataset = TensorDataset(torch.tensor(X_train, dtype=torch.float32))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    opt = torch.optim.Adam(modele.parameters(), lr=lr)
    critere = nn.MSELoss()

    pertes = []
    t0 = time.perf_counter()
    modele.train()
    for _ in range(epochs):
        somme_perte = 0.0
        n_total = 0
        for (batch_x,) in loader:
            batch_x = batch_x.to(device)
            opt.zero_grad()
            perte = critere(modele(batch_x), batch_x)
            perte.backward()
            opt.step()
            somme_perte += float(perte.item()) * len(batch_x)
            n_total += len(batch_x)
        pertes.append(somme_perte / max(n_total, 1))
    duree_s = time.perf_counter() - t0
    return modele, pertes, duree_s

def predire_erreurs_ae(
    modele, X_eval: np.ndarray, batch_size: int = 256
) -> tuple[np.ndarray, np.ndarray]:
    """Calcule les erreurs MSE de reconstruction globale et par capteur par lots.

    Args:
        modele (torch.nn.Module): Autoencodeur convolutif 1D entraîné.
        X_eval (np.ndarray): Fenêtres à évaluer de forme (B, C, T).
        batch_size (int, optional): Taille des lots d'inférence. Defaults to 256.

    Returns:
        tuple[np.ndarray, np.ndarray]: Tuple (err_globale, err_capteurs) où
            err_globale est de forme (B,) et err_capteurs de forme (B, C).
    """

    device = next(modele.parameters()).device
    modele.eval()
    errs_cap = []
    with torch.no_grad():
        for debut in tqdm(range(0, len(X_eval), batch_size)):
            batch_np = X_eval[debut : debut + batch_size]
            x_t = torch.tensor(batch_np, dtype=torch.float32, device=device)
            recon = modele(x_t)
            err_c = ((recon - x_t) ** 2).mean(dim=2).cpu().numpy()
            errs_cap.append(err_c)
    err_capteurs = np.concatenate(errs_cap, axis=0)
    err_globale = err_capteurs.mean(axis=1)
    return err_globale, err_capteurs

def rechercher_hyperparams_dl(
    X_tr: np.ndarray,
    X_ev: np.ndarray,
    y_ev: np.ndarray,
    proto_nom: str,
    canaux_liste: list[int] | None = None,
    epochs_liste: list[int] | None = None,
    lr: float = 1e-3,
    batch_size: int = 64,
    seed: int = 0,
) -> tuple[list[dict], dict]:
    """Explore la grille (canaux, epochs) de l'autoencodeur Conv1D sur un jeu donné.

    Args:
        X_tr (np.ndarray): Fenêtres d'entraînement saines de forme (B, C, T).
        X_ev (np.ndarray): Fenêtres d'évaluation de forme (B_ev, C, T).
        y_ev (np.ndarray): Étiquettes binaires d'anomalie de forme (B_ev,).
        proto_nom (str): Nom du protocole affiché dans l'historique.
        canaux_liste (list[int] | None, optional): Valeurs de canaux testées.
            Defaults to [4, 8, 16].
        epochs_liste (list[int] | None, optional): Nombres d'époques testés.
            Defaults to [15, 30].
        lr (float, optional): Taux d'apprentissage de l'optimiseur Adam. Defaults to 1e-3.
        batch_size (int, optional): Taille des mini-lots. Defaults to 64.
        seed (int, optional): Graine aléatoire pour l'entraînement. Defaults to 0.

    Returns:
        tuple[list[dict], dict]: Tuple contenant la liste des lignes d'historique et le
            dictionnaire des meilleurs paramètres (canaux, epochs, ap_val_v1).
    """
    if canaux_liste is None:
        canaux_liste = [4, 8, 16]
    if epochs_liste is None:
        epochs_liste = [15, 30]

    dim_in = X_tr.shape[1] * X_tr.shape[2]
    historique = []
    best_ap, best_cfg = -1.0, (8, 15)

    for canaux in canaux_liste:
        dim_lat = (canaux * 2) * (X_tr.shape[2] // 4)
        ratio_comp = round(dim_in / dim_lat, 1)
        for epochs in epochs_liste:
            ae, pertes, duree = entrainer_ae(
                X_tr, canaux=canaux, epochs=epochs, lr=lr, batch_size=batch_size, seed=seed
            )
            nb_params = sum(p.numel() for p in ae.parameters())
            scores_v, _ = predire_erreurs_ae(ae, X_ev)
            m = evaluer_scores(y_ev, scores_v)

            historique.append({
                "Protocole": proto_nom,
                "canaux": canaux,
                "compression": f"×{ratio_comp}",
                "params": nb_params,
                "epochs": epochs,
                "loss finale": round(pertes[-1], 4),
                "temps d'entrainement (s)": round(duree, 2),
                "AP (val)": m["AP"],
                "F1 (val)": m["meilleur_F1"],
            })
            if m["AP"] > best_ap:
                best_ap = m["AP"]
                best_cfg = (canaux, epochs)

    meilleurs = {
        "canaux": best_cfg[0],
        "epochs": best_cfg[1],
        "ap_val_v1": best_ap,
    }
    return historique, meilleurs
