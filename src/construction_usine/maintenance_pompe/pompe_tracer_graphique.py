import matplotlib.pyplot as plt
import numpy as np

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

def tracer_comparaison_dl_val(
    res_baseline_groupes: dict | None,
    res_dl_groupes: dict,
    groupes_noms: list[str] | None = None,
):
    """Trace l'histogramme comparatif de l'AP de l'autoencodeur sur la validation avec ou sans les baselines.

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