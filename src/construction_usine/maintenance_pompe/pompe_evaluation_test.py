import numpy as np

from construction_usine.maintenance_pompe.pompe_baselines import scorer_pca, scorer_if
from construction_usine.maintenance_pompe.pompe_deep_learning import entrainer_ae, predire_erreurs_ae
from construction_usine.maintenance_pompe.pompe_utils import evaluer_scores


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
