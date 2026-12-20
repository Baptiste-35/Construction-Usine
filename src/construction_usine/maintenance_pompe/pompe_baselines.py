import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest

from construction_usine.maintenance_pompe.pompe_utils import evaluer_scores


def scorer_pca(X_tr: np.ndarray, X_ev: np.ndarray, n_comp: int) -> np.ndarray:
    """Calcule l'erreur quadratique moyenne de reconstruction par fenêtre via une PCA.

    Args:
        X_tr (np.ndarray): Fenêtres d'entraînement saines de forme (N_train, C, T).
        X_ev (np.ndarray): Fenêtres à évaluer de forme (N_eval, C, T).
        n_comp (int): Nombre de composantes principales conservées.

    Returns:
        np.ndarray: Vecteur 1D des erreurs MSE de reconstruction pour chaque fenêtre évaluée.
    """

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

    ms = min(max_samp, len(X_tr)) if isinstance(max_samp, int) else max_samp
    clf = IsolationForest(n_estimators=n_est, max_samples=ms, random_state=0, n_jobs=-1)
    clf.fit(X_tr.reshape(len(X_tr), -1))
    return -clf.score_samples(X_ev.reshape(len(X_ev), -1))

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
