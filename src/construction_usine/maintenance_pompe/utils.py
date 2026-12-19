import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score, precision_recall_curve
from construction_usine.data_loader.skab_dataloader import SKABController
from construction_usine.tools.environment import set_seed
import tqdm

def creer_fenetres(
    X: np.ndarray, y: np.ndarray | None = None, taille: int = 32, pas: int = 1
) -> tuple[np.ndarray, np.ndarray | None]:
    """Découpe une série (N, C) en fenêtres glissantes de forme (B, C, taille)."""
    fenetres = np.lib.stride_tricks.sliding_window_view(X, window_shape=taille, axis=0)[::pas].copy()
    if y is None:
        return fenetres, None
    y_fen = np.lib.stride_tricks.sliding_window_view(y, window_shape=taille, axis=0)[::pas].max(axis=-1).copy()
    return fenetres, y_fen


def preparer_protocole_a(
    df_free, dfs_eval: list, sensor_cols: list[str], n_train: int = 400, taille: int = 32, pas: int = 1
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Protocole A : entraîne et normalise sur anomaly-free, évalue sur [400:] comme B."""
    val_free = df_free[sensor_cols].to_numpy(dtype=np.float32)
    tr_norm, _, _, moyenne, ecart_type = SKABController.make_splits(
        val_free, n_train=len(val_free), n_val=0, n_test=0
    )
    ecart_type_safe = np.where(ecart_type == 0, 1.0, ecart_type)
    tr_norm = np.nan_to_num(tr_norm, nan=0.0, posinf=0.0, neginf=0.0)
    X_train, _ = creer_fenetres(tr_norm, None, taille=taille, pas=pas)

    X_eval_list, y_eval_list = [], []
    for df in dfs_eval:
        val_ev = df[sensor_cols].to_numpy(dtype=np.float32)
        anom_ev = df["anomaly"].to_numpy(dtype=np.int64)
        if len(val_ev) <= n_train + taille:
            continue
        val_ev = val_ev[n_train:]
        anom_ev = anom_ev[n_train:]
        ev_norm = (val_ev - moyenne) / ecart_type_safe
        ev_norm = np.nan_to_num(ev_norm, nan=0.0, posinf=0.0, neginf=0.0)
        w_ev, y_ev = creer_fenetres(ev_norm, anom_ev, taille=taille, pas=pas)
        X_eval_list.append(w_ev)
        y_eval_list.append(y_ev)

    return X_train, np.concatenate(X_eval_list, axis=0), np.concatenate(y_eval_list, axis=0)


def preparer_protocole_b(
    dfs: list, sensor_cols: list[str], n_train: int = 400, taille: int = 32, pas: int = 1
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Protocole B : entraîne et normalise sur les 400 premières secondes de chaque expérience."""
    X_train_list, X_eval_list, y_eval_list = [], [], []
    for df in dfs:
        valeurs = df[sensor_cols].to_numpy(dtype=np.float32)
        anomalies = df["anomaly"].to_numpy(dtype=np.int64)
        if len(valeurs) <= n_train + taille:
            continue
        n_eval = len(valeurs) - n_train
        tr, _, ev, _, _ = SKABController.make_splits(valeurs, n_train=n_train, n_val=0, n_test=n_eval)
        tr = np.nan_to_num(tr, nan=0.0, posinf=0.0, neginf=0.0)
        ev = np.nan_to_num(ev, nan=0.0, posinf=0.0, neginf=0.0)

        w_tr, _ = creer_fenetres(tr, None, taille=taille, pas=pas)
        w_ev, y_ev = creer_fenetres(ev, anomalies[n_train:], taille=taille, pas=pas)
        X_train_list.append(w_tr)
        X_eval_list.append(w_ev)
        y_eval_list.append(y_ev)

    return (
        np.concatenate(X_train_list, axis=0),
        np.concatenate(X_eval_list, axis=0),
        np.concatenate(y_eval_list, axis=0),
    )


def evaluer_scores(y_true: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    """Calcule l'Average Precision (AP) et le meilleur F1."""
    ap = float(average_precision_score(y_true, scores))
    precisions, rappels, seuils = precision_recall_curve(y_true, scores)
    f1s = 2 * precisions * rappels / np.maximum(precisions + rappels, 1e-12)
    idx = int(np.argmax(f1s))
    meilleur_seuil = float(seuils[min(idx, len(seuils) - 1)])
    return {"AP": round(ap, 3), "meilleur_F1": round(float(f1s[idx]), 3), "seuil_f1": meilleur_seuil}

def scorer_pca(X_tr: np.ndarray, X_ev: np.ndarray, n_comp: int) -> np.ndarray:
    """Calcule l'erreur quadratique moyenne de reconstruction par fenêtre via une PCA.

    Args:
        X_tr (np.ndarray): Fenêtres d'entraînement saines de forme (N_train, C, T).
        X_ev (np.ndarray): Fenêtres à évaluer de forme (N_eval, C, T).
        n_comp (int): Nombre de composantes principales conservées.

    Returns:
        np.ndarray: Vecteur 1D des erreurs MSE de reconstruction pour chaque fenêtre évaluée.
    """
    from sklearn.decomposition import PCA

    X_tr_2d = X_tr.reshape(len(X_tr), -1)
    X_ev_2d = X_ev.reshape(len(X_ev), -1)
    pca = PCA(n_components=n_comp, random_state=0)
    pca.fit(X_tr_2d)
    recon = pca.inverse_transform(pca.transform(X_ev_2d))
    return np.mean((X_ev_2d - recon) ** 2, axis=1)

def scorer_if(
    X_tr: np.ndarray, X_ev: np.ndarray, n_est: int, max_samp: int | float | str
) -> np.ndarray:
    """Calcule un score d'anomalie par fenêtre via un Isolation Forest.

    Args:
        X_tr (np.ndarray): Fenêtres d'entraînement saines de forme (N_train, C, T).
        X_ev (np.ndarray): Fenêtres à évaluer de forme (N_eval, C, T).
        n_est (int): Nombre d'arbres dans la forêt.
        max_samp (int | float | str): Taille d'échantillon utilisée pour entraîner chaque arbre.
            Si un entier dépasse le nombre de fenêtres d'entraînement, il est borné à len(X_tr).

    Returns:
        np.ndarray: Vecteur 1D des scores d'anomalie (-score_samples) ; plus le score est élevé,
            plus la fenêtre est jugée atypique.
    """
    from sklearn.ensemble import IsolationForest

    ms = min(max_samp, len(X_tr)) if isinstance(max_samp, int) else max_samp
    clf = IsolationForest(n_estimators=n_est, max_samples=ms, random_state=0, n_jobs=-1)
    clf.fit(X_tr.reshape(len(X_tr), -1))
    return -clf.score_samples(X_ev.reshape(len(X_ev), -1))

def creer_ae_conv1d(n_capteurs: int, canaux: int = 8):
    """Instancie un autoencodeur convolutif 1D : (B, C, 32) -> (B, 2*canaux, 8) -> (B, C, 32).

    Args:
        n_capteurs (int): Nombre de canaux en entrée (capteurs).
        canaux (int, optional): Nombre de canaux de la première couche convolutive.
            Defaults to 8.

    Returns:
        torch.nn.Module: Instance du modèle AutoencodeurConv1D non entraînée.
    """
    import torch.nn as nn

    class AutoencodeurConv1D(nn.Module):
        def __init__(self):
            super().__init__()
            self.encodeur = nn.Sequential(
                nn.Conv1d(n_capteurs, canaux, kernel_size=3, stride=2, padding=1),
                nn.ReLU(),
                nn.Conv1d(canaux, canaux * 2, kernel_size=3, stride=2, padding=1),
                nn.ReLU(),
            )
            self.decodeur = nn.Sequential(
                nn.ConvTranspose1d(
                    canaux * 2, canaux, kernel_size=3, stride=2, padding=1, output_padding=1
                ),
                nn.ReLU(),
                nn.ConvTranspose1d(
                    canaux, n_capteurs, kernel_size=3, stride=2, padding=1, output_padding=1
                ),
            )

        def forward(self, x):
            return self.decodeur(self.encodeur(x))

    return AutoencodeurConv1D()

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
    import time
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    from construction_usine.tools.environment import get_device

    set_seed(seed)

    device = get_device()
    modele = creer_ae_conv1d(n_capteurs=X_train.shape[1], canaux=canaux).to(device)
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
    import torch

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

def rechercher_hyperparams_baseline(
    X_tr: np.ndarray,
    X_ev: np.ndarray,
    y_ev: np.ndarray,
    proto_nom: str,
    n_components_liste: list[int] | None = None,
    n_estimators_liste: list[int] | None = None,
    max_samples_liste: list[int | float | str] | None = None,
) -> tuple[list[dict], dict]:
    """Explore les grilles d'hyperparamètres PCA et Isolation Forest sur un jeu donné.

    Args:
        X_tr (np.ndarray): Fenêtres d'entraînement saines de forme (N_train, C, T).
        X_ev (np.ndarray): Fenêtres d'évaluation de forme (N_eval, C, T).
        y_ev (np.ndarray): Étiquettes binaires d'anomalie de forme (N_eval,).
        proto_nom (str): Nom du protocole affiché dans l'historique.
        n_components_liste (list[int] | None, optional): Valeurs de n_components testées
            pour la PCA. Defaults to [2, 5, 10, 20].
        n_estimators_liste (list[int] | None, optional): Valeurs de n_estimators testées
            pour l'Isolation Forest. Defaults to [50, 100, 200].
        max_samples_liste (list[int | float | str] | None, optional): Valeurs de
            max_samples testées pour l'Isolation Forest. Defaults to [128, 256, 512].

    Returns:
        tuple[list[dict], dict]: Tuple contenant la liste des lignes d'historique et le
            dictionnaire des meilleurs paramètres et scores AP trouvés pour le protocole.
    """
    if n_components_liste is None:
        n_components_liste = [2, 5, 10, 20]
    if n_estimators_liste is None:
        n_estimators_liste = [50, 100, 200]
    if max_samples_liste is None:
        max_samples_liste = [128, 256, 512]

    historique = []

    best_pca_ap, best_n_comp = -1.0, 5
    for n_comp in n_components_liste:
        sc = scorer_pca(X_tr, X_ev, n_comp)
        m = evaluer_scores(y_ev, sc)
        historique.append({
            "Protocole": proto_nom,
            "Modèle": "PCA",
            "Paramètres": f"n_components={n_comp}",
            "AP (val)": m["AP"],
            "F1 (val)": m["meilleur_F1"],
        })
        if m["AP"] > best_pca_ap:
            best_pca_ap, best_n_comp = m["AP"], n_comp

    best_if_ap, best_if_cfg = -1.0, (100, 256)
    for n_est in n_estimators_liste:
        for max_samp in max_samples_liste:
            sc = scorer_if(X_tr, X_ev, n_est, max_samp)
            m = evaluer_scores(y_ev, sc)
            historique.append({
                "Protocole": proto_nom,
                "Modèle": "Isolation Forest",
                "Paramètres": f"n_est={n_est}, max_samples={max_samp}",
                "AP (val)": m["AP"],
                "F1 (val)": m["meilleur_F1"],
            })
            if m["AP"] > best_if_ap:
                best_if_ap, best_if_cfg = m["AP"], (n_est, max_samp)

    meilleurs = {
        "pca": best_n_comp,
        "if": best_if_cfg,
        "ap_val_pca": best_pca_ap,
        "ap_val_if": best_if_ap,
    }
    return historique, meilleurs


def tracer_comparaison_baselines_val(
    res_groupes: dict, groupes_noms: list[str] | None = None
):
    """Trace l'histogramme comparatif de l'AP sur validation pour les protocoles A et B.

    Args:
        res_groupes (dict): Résultats indexés par groupe, protocole et modèle.
        groupes_noms (list[str] | None, optional): Ordre des groupes sur l'axe des x.
            Defaults to ["valve1", "valve2", "other"].

    Returns:
        matplotlib.figure.Figure: Figure Matplotlib générée.
    """
    import matplotlib.pyplot as plt
    import numpy as np

    if groupes_noms is None:
        groupes_noms = ["valve1", "valve2", "other"]

    proto_a = "Protocole A (anomaly-free)"
    proto_b = "Protocole B (début 400s)"

    ap_a_pca = [res_groupes[g][proto_a]["PCA"]["AP"] for g in groupes_noms]
    ap_a_if = [res_groupes[g][proto_a]["IF"]["AP"] for g in groupes_noms]
    ap_b_pca = [res_groupes[g][proto_b]["PCA"]["AP"] for g in groupes_noms]
    ap_b_if = [res_groupes[g][proto_b]["IF"]["AP"] for g in groupes_noms]

    x = np.arange(len(groupes_noms))
    largeur = 0.2
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.bar(x - 1.5 * largeur, ap_a_pca, width=largeur, label="PCA - Protocole A", color="#bdc3c7")
    ax.bar(x - 0.5 * largeur, ap_a_if, width=largeur, label="Isolation Forest - Protocole A", color="#7f8c8d")
    ax.bar(x + 0.5 * largeur, ap_b_pca, width=largeur, label="PCA - Protocole B", color="#3498db")
    ax.bar(x + 1.5 * largeur, ap_b_if, width=largeur, label="Isolation Forest - Protocole B", color="#2ecc71")
    ax.set_xticks(x)
    ax.set_xticklabels(groupes_noms)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Average Precision (AP) sur la validation")
    ax.set_title("Comparaison des baselines classiques sur la validation (A vs B, PCA vs Isolation Forest)")
    ax.legend()
    fig.tight_layout()
    return fig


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


def tracer_comparaison_dl_val(
    res_baseline_groupes: dict | None,
    res_dl_groupes: dict,
    groupes_noms: list[str] | None = None,
):
    """Trace l'histogramme comparatif de l'AP de l'autoencodeur sur la validation avec ou sans les baselines

    Args:
        res_baseline_groupes (dict | None): Résultats de validation PCA et Isolation Forest
            indexés par groupe et protocole.
        res_dl_groupes (dict): Résultats de validation Conv1D indexés par groupe et
            protocole.
        groupes_noms (list[str] | None, optional): Ordre des groupes sur l'axe des x.
            Defaults to ["valve1", "valve2", "other"].

    Returns:
        matplotlib.figure.Figure: Figure Matplotlib générée.
    """
    import matplotlib.pyplot as plt
    import numpy as np

    if groupes_noms is None:
        groupes_noms = ["valve1", "valve2", "other"]

    proto_a = "Protocole A (anomaly-free)"
    proto_b = "Protocole B (début 400s)"

    fig, ax = plt.subplots(figsize=(10, 4.3))
    x = np.arange(len(groupes_noms))

    if res_baseline_groupes is None:
        w = 0.32
        series = [
            ("Conv1D - A", [res_dl_groupes[g][proto_a]["AP"] for g in groupes_noms], "#f5b041", -0.5),
            ("Conv1D - B", [res_dl_groupes[g][proto_b]["AP"] for g in groupes_noms], "#e74c3c", 0.5),
        ]
        titre = "Validation : Autoencodeur Conv1D (A et B)"
        ncol = 2
    else:
        w = 0.13
        series = [
            ("PCA - A", [res_baseline_groupes[g][proto_a]["PCA"]["AP"] for g in groupes_noms], "#cfd8dc", -2.5),
            ("IF - A", [res_baseline_groupes[g][proto_a]["IF"]["AP"] for g in groupes_noms], "#90a4ae", -1.5),
            ("Conv1D - A", [res_dl_groupes[g][proto_a]["AP"] for g in groupes_noms], "#f5b041", -0.5),
            ("PCA - B", [res_baseline_groupes[g][proto_b]["PCA"]["AP"] for g in groupes_noms], "#3498db", 0.5),
            ("IF - B", [res_baseline_groupes[g][proto_b]["IF"]["AP"] for g in groupes_noms], "#2ecc71", 1.5),
            ("Conv1D - B", [res_dl_groupes[g][proto_b]["AP"] for g in groupes_noms], "#e74c3c", 2.5),
        ]
        titre = "Validation : Baselines vs Autoencodeur Conv1D (A et B)"
        ncol = 2

    # w = 0.13
    # series = [
    #     ("PCA - A", [res_baseline_groupes[g][proto_a]["PCA"]["AP"] for g in groupes_noms], "#cfd8dc", -2.5),
    #     ("IF - A", [res_baseline_groupes[g][proto_a]["IF"]["AP"] for g in groupes_noms], "#90a4ae", -1.5),
    #     ("Conv1D - A", [res_dl_groupes[g][proto_a]["AP"] for g in groupes_noms], "#f5b041", -0.5),
    #     ("PCA - B", [res_baseline_groupes[g][proto_b]["PCA"]["AP"] for g in groupes_noms], "#3498db", 0.5),
    #     ("IF - B", [res_baseline_groupes[g][proto_b]["IF"]["AP"] for g in groupes_noms], "#2ecc71", 1.5),
    #     ("Conv1D - B", [res_dl_groupes[g][proto_b]["AP"] for g in groupes_noms], "#e74c3c", 2.5),
    # ]
    for lbl, vals, col, offset in series:
        ax.bar(x + offset * w, vals, width=w, label=lbl, color=col)

    ax.set_xticks(x)
    ax.set_xticklabels(groupes_noms)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Average Precision (AP) sur validation")
    ax.set_title(titre)
    ax.legend(ncol=ncol, fontsize=8)
    fig.tight_layout()
    return fig

def evaluer_groupe_test(
    X_tr: np.ndarray,
    X_ev: np.ndarray,
    y_ev: np.ndarray,
    k_opt: int,
    n_est_opt: int,
    ms_opt: int | float | str,
    c_opt: int,
    ep_opt: int,
) -> tuple[dict, list[dict]]:
    """Évalue PCA, Isolation Forest et Conv1D sur un groupe de test et prépare les lignes de tableau.

    Args:
        X_tr (np.ndarray): Fenêtres d'entraînement/calibrage de forme (N_train, C, T).
        X_ev (np.ndarray): Fenêtres d'évaluation de forme (N_eval, C, T).
        y_ev (np.ndarray): Étiquettes binaires d'anomalie de forme (N_eval,).
        k_opt (int): Nombre de composantes PCA retenues.
        n_est_opt (int): Nombre d'arbres Isolation Forest retenus.
        ms_opt (int | float | str): Taille d'échantillon max Isolation Forest retenue.
        c_opt (int): Nombre de canaux Conv1D retenu.
        ep_opt (int): Nombre d'époques Conv1D retenu.

    Returns:
        tuple[dict, list[dict]]: Tuple (res_groupe, lignes_tableau) contenant les modèles,
            scores et métriques du groupe ainsi que les lignes formatées pour l'affichage.
    """
    # 1. PCA
    sc_pca = scorer_pca(X_tr, X_ev, k_opt)
    m_pca = evaluer_scores(y_ev, sc_pca)

    # 2. Isolation Forest
    sc_if = scorer_if(X_tr, X_ev, n_est_opt, ms_opt)
    m_if = evaluer_scores(y_ev, sc_if)

    # 3. Autoencodeur Conv1D
    ae_t, pertes_t, duree_t = entrainer_ae(
        X_tr, canaux=c_opt, epochs=ep_opt, lr=1e-3, batch_size=64, seed=0
    )
    sc_dl, err_cap_dl = predire_erreurs_ae(ae_t, X_ev)
    m_dl = evaluer_scores(y_ev, sc_dl)

    res_groupe = {
        "y_true": y_ev,
        "PCA": {"modele": None, "scores": sc_pca, "metriques": m_pca},
        "IF": {"modele": None, "scores": sc_if, "metriques": m_if},
        "Conv1D": {
            "state_dict": {k: v.detach().cpu().clone() for k, v in ae_t.state_dict().items()},
            "params": {"canaux": c_opt, "epochs": ep_opt, "n_capteurs": X_tr.shape[1]},
            "pertes": pertes_t,
            "duree_s": duree_t,
            "scores": sc_dl,
            "err_capteurs": err_cap_dl,
            "metriques": m_dl,
        },
    }

    lignes_tableau = [
        {
            "Modèle": f"PCA (k={k_opt})",
            "AP (test)": m_pca["AP"],
            "Meilleur F1 (test)": m_pca["meilleur_F1"],
        },
        {
            "Modèle": f"Isolation Forest (n={n_est_opt}, ms={ms_opt})",
            "AP (test)": m_if["AP"],
            "Meilleur F1 (test)": m_if["meilleur_F1"],
        },
        {
            "Modèle": f"Conv1D (c={c_opt}, ep={ep_opt})",
            "AP (test)": m_dl["AP"],
            "Meilleur F1 (test)": m_dl["meilleur_F1"],
        },
    ]
    return res_groupe, lignes_tableau


def tracer_comparaison_test(
    res_test: dict,
    groupes: list[str],
    proto_retenu: str,
    k_opt: int,
    n_est_opt: int,
    ms_opt: int | float | str,
    c_opt: int,
    ep_opt: int,
):
    """Trace l'histogramme comparatif de l'AP sur le jeu de test pour les 3 modèles.

    Args:
        res_test (dict): Résultats de test indexés par groupe et modèle.
        groupes (list[str]): Liste des groupes évalués sur l'axe des x.
        proto_retenu (str): Nom du protocole retenu affiché dans le titre.
        k_opt (int): Nombre de composantes PCA retenues.
        n_est_opt (int): Nombre d'arbres Isolation Forest retenus.
        ms_opt (int | float | str): Taille d'échantillon max Isolation Forest retenue.
        c_opt (int): Nombre de canaux Conv1D retenu.
        ep_opt (int): Nombre d'époques Conv1D retenu.

    Returns:
        matplotlib.figure.Figure: Figure Matplotlib générée.
    """
    import matplotlib.pyplot as plt
    import numpy as np

    x = np.arange(len(groupes))
    w = 0.25
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(
        x - w,
        [res_test[g]["PCA"]["metriques"]["AP"] for g in groupes],
        width=w,
        label=f"PCA (k={k_opt})",
        color="#3498db",
    )
    ax.bar(
        x,
        [res_test[g]["IF"]["metriques"]["AP"] for g in groupes],
        width=w,
        label=f"IF (n={n_est_opt}, ms={ms_opt})",
        color="#2ecc71",
    )
    ax.bar(
        x + w,
        [res_test[g]["Conv1D"]["metriques"]["AP"] for g in groupes],
        width=w,
        label=f"Conv1D (c={c_opt}, ep={ep_opt})",
        color="#e74c3c",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(groupes)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Average Precision (AP) sur le test")
    ax.set_title(f"Comparaison finale sur le test - {proto_retenu}")
    ax.legend()
    fig.tight_layout()
    return fig


def construire_tableau_test_resume(
    res_test: dict,
    groupes: list[str],
    proto_retenu: str,
    k_opt: int,
    n_est_opt: int,
    ms_opt: int | float | str,
    c_opt: int,
    ep_opt: int,
) -> list[dict]:
    """Construit les lignes du tableau de test incluant la moyenne sur les groupes.

    Args:
        res_test (dict): Résultats de test indexés par groupe et modèle.
        groupes (list[str]): Liste des groupes évalués (ex. ["valve1", "valve2", "other"]).
        proto_retenu (str): Nom du protocole retenu.
        k_opt (int): Nombre de composantes PCA retenues.
        n_est_opt (int): Nombre d'arbres Isolation Forest retenus.
        ms_opt (int | float | str): Taille d'échantillon max Isolation Forest retenue.
        c_opt (int): Nombre de canaux Conv1D retenu.
        ep_opt (int): Nombre d'époques Conv1D retenu.

    Returns:
        list[dict]: Lignes détaillées par groupe suivies de la moyenne par modèle.
    """
    import numpy as np

    specs = [
        ("PCA", f"PCA (k={k_opt})"),
        ("IF", f"Isolation Forest (n={n_est_opt}, ms={ms_opt})"),
        ("Conv1D", f"Conv1D (c={c_opt}, ep={ep_opt})"),
    ]
    lignes = []

    for groupe in groupes:
        for cle_modele, nom_modele in specs:
            met = res_test[groupe][cle_modele]["metriques"]
            lignes.append({
                "Groupe (test)": groupe,
                "Protocole": proto_retenu,
                "Modèle": nom_modele,
                "AP (test)": met["AP"],
                "Meilleur F1 (test)": met["meilleur_F1"],
            })

    for cle_modele, nom_modele in specs:
        ap_moy = round(
            float(np.mean([res_test[g][cle_modele]["metriques"]["AP"] for g in groupes])),
            3,
        )
        f1_moy = round(
            float(
                np.mean([res_test[g][cle_modele]["metriques"]["meilleur_F1"] for g in groupes])
            ),
            3,
        )
        lignes.append({
            "Groupe (test)": "Moyenne (3 groupes)",
            "Protocole": proto_retenu,
            "Modèle": nom_modele,
            "AP (test)": ap_moy,
            "Meilleur F1 (test)": f1_moy,
        })

    return lignes


def construire_tableau_moyennes_test(tableau_test: list[dict]) -> list[dict]:
    """Calcule les moyennes d'AP et de meilleur F1 par modèle à partir de `tableau_test`.

    Args:
        tableau_test (list[dict]): Lignes de résultats sur le test contenant les clés
            "Modèle", "AP (test)" et "Meilleur F1 (test)".

    Returns:
        list[dict]: Lignes triées par ordre d'apparition des modèles avec leurs moyennes
            calculées sur les groupes présents dans `tableau_test`.
    """
    import numpy as np

    ordre_modeles: list[str] = []
    aps_par_modele: dict[str, list[float]] = {}
    f1s_par_modele: dict[str, list[float]] = {}

    for ligne in tableau_test:
        if ligne.get("Groupe (test)") == "Moyenne (3 groupes)":
            continue
        modele = ligne["Modèle"]
        if modele not in aps_par_modele:
            ordre_modeles.append(modele)
            aps_par_modele[modele] = []
            f1s_par_modele[modele] = []
        aps_par_modele[modele].append(float(ligne["AP (test)"]))
        f1s_par_modele[modele].append(float(ligne["Meilleur F1 (test)"]))

    return [
        {
            "Modèle": modele,
            "Nb groupes": len(aps_par_modele[modele]),
            "AP moyen (test)": round(float(np.mean(aps_par_modele[modele])), 3),
            "Meilleur F1 moyen (test)": round(float(np.mean(f1s_par_modele[modele])), 3),
        }
        for modele in ordre_modeles
    ]

def calculer_bilan_detection(
    scores: np.ndarray, y_true: np.ndarray, seuil: float
) -> dict:
    """Calcule le bilan binaire des alertes à partir d'un seuil fixé.

    Args:
        scores (np.ndarray): Scores continus d'anomalie de forme (N,).
        y_true (np.ndarray): Étiquettes binaires réelles de forme (N,).
        seuil (float): Seuil de décision appliqué aux scores.

    Returns:
        dict: Dictionnaire contenant `alertes`, `vp`, `fp`, `fn`, `vn`,
            `precision` et `rappel`.
    """
    import numpy as np

    alertes = (scores > seuil).astype(int)
    vp = int(((alertes == 1) & (y_true == 1)).sum())
    fp = int(((alertes == 1) & (y_true == 0)).sum())
    fn = int(((alertes == 0) & (y_true == 1)).sum())
    vn = int(((alertes == 0) & (y_true == 0)).sum())

    precision = vp / max(vp + fp, 1)
    rappel = vp / max(vp + fn, 1)

    return {
        "alertes": alertes,
        "vp": vp,
        "fp": fp,
        "fn": fn,
        "vn": vn,
        "precision": precision,
        "rappel": rappel,
    }

import matplotlib.pyplot as plt
import numpy as np


def tracer_diagnostic(
    scores: np.ndarray,
    y_true: np.ndarray,
    alertes: np.ndarray,
    seuil: float,
    err_cap: np.ndarray,
    sensor_cols: list[str],
    groupe: str,
    mode: str = "lineaire",
    agregation: str | None = None,
) -> plt.Figure:
    """Trace la chronologie des scores/alertes et l'erreur par capteur.

    Args:
        scores (np.ndarray): Scores continus d'anomalie de forme (N,).
        y_true (np.ndarray): Étiquettes binaires réelles de forme (N,).
        alertes (np.ndarray): Décisions binaires d'alerte de forme (N,).
        seuil (float): Seuil d'alerte affiché en pointillés.
        err_cap (np.ndarray): Erreurs de reconstruction par capteur de forme (N, C).
        sensor_cols (list[str]): Noms des capteurs.
        groupe (str): Nom du groupe évalué.
        mode (str): Échelle d'affichage ("lineaire" par défaut, ou "log").
        agregation (str | None): Agrégation par capteur ("mean" ou "median").
            Si None, vaut "mean" en mode "lineaire" et "median" en mode "log".

    Returns:
        matplotlib.figure.Figure: Figure Matplotlib à deux panneaux.
    """
    if mode not in ("lineaire", "log"):
        raise ValueError(f"mode invalide : {mode!r}. Attendu 'lineaire' ou 'log'.")

    if agregation is None:
        agregation = "mean" if mode == "lineaire" else "median"
    if agregation not in ("mean", "median"):
        raise ValueError(f"agregation invalide : {agregation!r}. Attendu 'mean' ou 'median'.")

    est_log = mode == "log"
    reducer = np.mean if agregation == "mean" else np.median
    agg_label = "moyenne" if agregation == "mean" else "médiane"

    fig, axes = plt.subplots(1, 2, figsize=(14, 4))

    # --- Panneau gauche : scores & alertes ---
    t = np.arange(len(scores))
    floor_score = 1e-4 if est_log else 0.0
    scores_plot = np.maximum(scores, floor_score) if est_log else scores

    if est_log:
        y_max = max(float(scores.max()), 1e-3) if len(scores) > 0 else 1.0
        y_alerte_top = 1e-3
    else:
        y_max = float(scores.max()) if len(scores) > 0 else 1.0
        y_alerte_top = y_max * 0.08

    axes[0].plot(
        t,
        scores_plot,
        lw=0.7 if est_log else 0.8,
        color="#2c3e50",
        label="Score Conv1D" if est_log else "Score d'anomalie (Conv1D)",
    )
    axes[0].axhline(
        seuil,
        color="#e74c3c",
        ls="--",
        lw=1.4 if est_log else 1.5,
        label=f"Seuil = {seuil:.3f}" if est_log else f"Seuil val = {seuil:.3f}",
    )
    axes[0].fill_between(
        t,
        floor_score,
        y_max,
        where=y_true == 1,
        color="#e74c3c",
        alpha=0.15 if est_log else 0.18,
        label="Anomalie réelle" if est_log else "Vraie anomalie (y=1)",
    )
    axes[0].fill_between(
        t,
        floor_score,
        y_alerte_top,
        where=alertes == 1,
        color="#f39c12",
        alpha=0.85,
        label="Alerte déclenchée",
    )
    axes[0].set_xlabel("Fenêtres concaténées")

    if est_log:
        axes[0].set_yscale("log")
        axes[0].set_title(f"Détection d'anomalies en échelle log sur {groupe} (test)")
        axes[0].set_ylabel("Erreur MSE (log)")
    else:
        axes[0].set_title(f"Détection d'anomalies sur {groupe} (test)")
        axes[0].set_ylabel("Erreur MSE")

    axes[0].legend(fontsize=8)

    # --- Panneau droit : erreur par capteur ---
    n_cap = len(sensor_cols)
    eps = 1e-6 if est_log else 0.0
    fallback = np.full(n_cap, eps) if est_log else np.zeros(n_cap)

    val_norm = reducer(err_cap[alertes == 0], axis=0) if (alertes == 0).any() else fallback
    val_al = reducer(err_cap[alertes == 1], axis=0) if (alertes == 1).any() else fallback

    if est_log:
        val_norm = np.maximum(val_norm, eps)
        val_al = np.maximum(val_al, eps)

    ordre = np.argsort(val_al - val_norm)
    yp = np.arange(n_cap)

    leg_norm = f"Hors alerte ({agg_label})" if est_log or agregation == "median" else "Hors alerte"
    leg_al = f"En alerte ({agg_label})" if est_log or agregation == "median" else "En alerte"

    axes[1].barh(yp - 0.18, val_norm[ordre], height=0.35, color="#3498db", label=leg_norm)
    axes[1].barh(yp + 0.18, val_al[ordre], height=0.35, color="#e74c3c", label=leg_al)
    axes[1].set_yticks(yp)
    axes[1].set_yticklabels([sensor_cols[i] for i in ordre])

    if est_log:
        axes[1].set_xscale("log")
        axes[1].set_xlabel(f"Erreur MSE {agg_label} (log)")
        axes[1].set_title(f"Capteurs qui déclenchent l'alerte - {groupe}")
    else:
        axes[1].set_xlabel(f"Erreur MSE {agg_label}")
        axes[1].set_title(f"Capteurs qui déclenchent l'alerte - {groupe}")

    axes[1].legend(fontsize=8)
    fig.tight_layout()

    return fig