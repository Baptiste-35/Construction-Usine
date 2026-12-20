import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve

from construction_usine.data_loader.skab_dataloader import SKABController


def creer_fenetres(
    X: np.ndarray, y: np.ndarray | None = None, taille: int = 32, pas: int = 1
) -> tuple[np.ndarray, np.ndarray | None]:
    """Découpe une série en fenêtres glissantes et agrège optionnellement les labels.

    Args:
        X (np.ndarray): Série temporelle d'entrée de forme (N, C).
        y (np.ndarray | None, optional): Vecteur d'étiquettes binaires de forme (N,).
            Si fourni, chaque fenêtre reçoit le maximum des étiquettes qu'elle couvre.
            Defaults to None.
        taille (int, optional): Longueur de chaque fenêtre glissante. Defaults to 32.
        pas (int, optional): Pas d'échantillonnage entre deux fenêtres consécutives.
            Defaults to 1.

    Returns:
        tuple[np.ndarray, np.ndarray | None]: Tuple (fenetres, y_fen) où `fenetres` a la
            forme (B, C, taille) et `y_fen` a la forme (B,) ou vaut None si `y` est None.
    """
    fenetres = np.lib.stride_tricks.sliding_window_view(X, window_shape=taille, axis=0)[::pas].copy()
    if y is None:
        return fenetres, None
    y_fen = np.lib.stride_tricks.sliding_window_view(y, window_shape=taille, axis=0)[::pas].max(axis=-1).copy()
    return fenetres, y_fen


def preparer_protocole_a(
    df_free: list, dfs_eval: list, sensor_cols: list[str], n_train: int = 400, taille: int = 32, pas: int = 1
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Prépare les fenêtres selon le protocole A (normalisation/entraînement sur anomaly-free).

    Args:
        df_free (list): DataFrame de référence sain (`anomaly-free`) contenant `sensor_cols`.
        dfs_eval (list): Liste de DataFrames d'évaluation contenant `sensor_cols` et
            la colonne `"anomaly"`.
        sensor_cols (list[str]): Noms des colonnes capteurs à extraire.
        n_train (int, optional): Nombre de premiers points ignorés au début de chaque
            série d'évaluation pour s'aligner sur `[n_train:]`. Defaults to 400.
        taille (int, optional): Longueur des fenêtres glissantes. Defaults to 32.
        pas (int, optional): Pas entre deux fenêtres consécutives. Defaults to 1.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]: Tuple `(X_train, X_eval, y_eval)` avec
            `X_train` de forme `(N_tr, C, taille)`, `X_eval` de forme `(N_ev, C, taille)` et
            `y_eval` de forme `(N_ev,)`.
    """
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
    """Prépare les fenêtres selon le protocole B (calibrage sur les N premiers points par série).
    
    Args:
        dfs (list): Liste de DataFrames d'expériences contenant `sensor_cols` et
            la colonne `"anomaly"`.
        sensor_cols (list[str]): Noms des colonnes capteurs à extraire.
        n_train (int, optional): Nombre de points initiaux utilisés pour la normalisation
            et l'entraînement dans chaque série. Defaults to 400.
        taille (int, optional): Longueur des fenêtres glissantes. Defaults to 32.
        pas (int, optional): Pas entre deux fenêtres consécutives. Defaults to 1.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]: Tuple `(X_train, X_eval, y_eval)`
            concaténés sur les séries valides."""
    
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
    """Calcule l'Average Precision (AP), le meilleur F1 et le seuil associé.

    Args:
        y_true (np.ndarray): Étiquettes binaires réelles de forme `(N,)`.
        scores (np.ndarray): Scores continus d'anomalie de forme `(N,)`.

    Returns:
        dict[str, float]: Dictionnaire contenant `"AP"`, `"meilleur_F1"` (arrondis à 3
            décimales) et `"seuil_f1"`.
    """
    ap = float(average_precision_score(y_true, scores))
    precisions, rappels, seuils = precision_recall_curve(y_true, scores)
    f1s = 2 * precisions * rappels / np.maximum(precisions + rappels, 1e-12)
    idx = int(np.argmax(f1s))
    meilleur_seuil = float(seuils[min(idx, len(seuils) - 1)])
    return {"AP": round(ap, 3), "meilleur_F1": round(float(f1s[idx]), 3), "seuil_f1": meilleur_seuil}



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
