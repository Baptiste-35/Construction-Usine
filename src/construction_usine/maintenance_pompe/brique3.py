import marimo

__generated_with = "0.25.2"
app = marimo.App(
    width="medium",
    app_title="Usine 4.0 - Brique à nommer",
    auto_download=["html"],
)


@app.cell(hide_code=True)
def _():
    import sys
    from pathlib import Path
    import numpy as np
    from sklearn.decomposition import PCA
    from sklearn.ensemble import IsolationForest
    from sklearn.metrics import average_precision_score, precision_recall_curve

    import marimo as mo
    import matplotlib.pyplot as plt
    from construction_usine.tools.config import ConfigController, ROOT
    from construction_usine.tools.environment import set_seed
    from construction_usine.maintenance_pompe.utils import (
        creer_fenetres,
        preparer_protocole_a,
        preparer_protocole_b,
        evaluer_scores,
        scorer_pca,
        scorer_if,
        creer_ae_conv1d,
        entrainer_ae,
        predire_erreurs_ae,
        rechercher_hyperparams_baseline,
        tracer_comparaison_baselines_val,
        rechercher_hyperparams_dl,
        tracer_comparaison_dl_val,
        evaluer_groupe_test,
        tracer_comparaison_test,
        construire_tableau_moyennes_test,
        calculer_bilan_detection,
        tracer_diagnostic
    )

    # Le dossier outils/ est à la racine du dépôt, un niveau au-dessus de projet/.
    sys.path.insert(0, str(Path(mo.notebook_dir()).parent / "outils"))
    #import tp_utils as tp

    # Initilisation des fichiers de configuration
    ConfigController.get_config(ROOT / "configs" / "default.yaml")

    # Fixe la seed
    set_seed()

    PROTO_A = "Protocole A (anomaly-free)"
    PROTO_B = "Protocole B (début 400s)"
    GROUPE_MOYENNE = "Moyenne (3 groupes)"

    plt.rcParams["figure.dpi"] = 90
    return (
        PROTO_A,
        PROTO_B,
        calculer_bilan_detection,
        construire_tableau_moyennes_test,
        entrainer_ae,
        evaluer_groupe_test,
        evaluer_scores,
        mo,
        predire_erreurs_ae,
        preparer_protocole_a,
        preparer_protocole_b,
        rechercher_hyperparams_baseline,
        rechercher_hyperparams_dl,
        scorer_if,
        scorer_pca,
        tracer_comparaison_baselines_val,
        tracer_comparaison_dl_val,
        tracer_comparaison_test,
        tracer_diagnostic,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Projet Usine 4.0 - Brique 3 : Maintenance des pompes

    **Groupe :** A · **Membres :** Jonathan NGO, Baptiste LAMBERT, Bari-Joris BOICOS, Tom CONTI
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Objectif et présentation des données SKAB

    Quelle question métier cette brique traite-t-elle ? Quelles données, en quelle quantité, comment
    sont-elles découpées (entraînement, validation, test) ?

    L'objectif est de détecter les anomalies de fonctionnement sur une pompe industrielle à partir de ses capteurs multivariés (vibrations, courant, pression, température, tension, débit) afin d'intervenir avant la panne critique.

    **Les données (SKAB) :**
    - **Source :** Banc d'essai de pompe à eau instrumenté par 8 capteurs mesurés à 1 Hz (1 mesure/seconde), avec des anomalies réelles provoquées et étiquetées (`anomaly` $\in \{0, 1\}$, `changepoint`).
    - **Structure :** Le jeu est divisé en un enregistrement sain de référence (`anomaly-free`) et trois groupes d'expériences avec pannes : `valve1` (16 fichiers), `valve2` (4 fichiers) et `other` (14 fichiers).
    - **Découpage et normalisation :**
      - Les ensembles de validation (25 %) et de test (75 %) sont séparés **par fichiers entiers** sans mélange aléatoire (4/12 fichiers pour `valve1`, 1/3 pour `valve2`, 3/11 pour `other`), et chaque expérience est traitée séquentiellement dans le temps (calibrage sur `[:400]`, évaluation sur `[400:]` en Protocole B).
      - La normalisation (centrage-réduction) est calculée **uniquement sur les données d'entraînement/calibrage** (`SKABController.make_splits` sur `[:400]` par fichier en Protocole B, ou sur `anomaly-free` en Protocole A) puis appliquée à la suite évaluée (`[400:]`).
      - Les séries sont découpées en fenêtres glissantes de **32 secondes**.

    Nous allons regarder deux protocoles d'entrainements:
    - **Protocole A :** entraîner sur un enregistrement séparé, sans aucune anomalie (anomaly-free).
    - **Protocole B :** entraîner sur les 400 premières secondes de chaque expérience, avant que l'anomalie ne soit provoquée, et tester sur la suite.
    """)
    return


@app.cell(hide_code=True)
def _():
    from construction_usine.data_loader.data_controller import load_skab_dataset
    from construction_usine.data_loader.skab_dataloader import SKABController
    from construction_usine.data_loader.analysis import plot_skab

    # Chargement de anomaly-free (Protocole A)
    df_anomaly_free, cols = load_skab_dataset()

    # Répertorie tous les groupes d'expériences (valve1, valve2, other)
    skab_ctrl = SKABController()
    entries = skab_ctrl.list_all_entries(skab_ctrl.config_handler["dataset_dir"])

    # Chargement des fichiers de valve1, valve2, other
    df_valve1 = [SKABController.load_skab_data(p) for p in sorted(entries["valve1"])]
    df_valve2 = [SKABController.load_skab_data(p) for p in sorted(entries["valve2"])]
    df_other  = [SKABController.load_skab_data(p) for p in sorted(entries["other"])]

    # Colonnes capteurs (on retire datetime, anomaly, changepoint)
    sensor_cols = [c for c in cols if c not in ("datetime", "anomaly", "changepoint")]

    print(sensor_cols)
    return df_anomaly_free, df_other, df_valve1, df_valve2, sensor_cols


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. La baseline classique : PCA et Isolation Forest

    Une méthode sans réseau de neurones, raisonnable pour ce problème :
    laquelle, pourquoi, quel score ?

    Avant de déployer un réseau de neurones, nous construisons une référence sans deep learning capable de détecter des comportements atypiques à partir des fenêtres de 32 secondes aplaties ($32 \times 8 = 256$ variables).
    Nous allons:
    1. **Comparer deux approches classiques complémentaires :**
       - **PCA (erreur de reconstruction linéaire) :** apprend les corrélations linéaires dominantes en régime sain et mesure l'erreur quadratique de reconstruction.
        - **Isolation Forest (partitionnement non linéaire) :** isole les fenêtres atypiques par coupes aléatoires dans l'espace des capteurs.
    2. **Comparer les deux protocoles d'apprentissage (Protocole A vs Protocole B) :** nous testons si l'entraînement sur le fichier externe `anomaly-free` (Protocole A) généralise aussi bien qu'un calibrage sur les 400 premières secondes de chaque expérience (Protocole B).
    3. **Explorer les hyperparamètres sur la validation :**
       - Découpage strict par fichiers entiers : 25 % en **validation** (4 fichiers sur `valve1`, 1 sur `valve2`, 3 sur `other`) et 75 % en **test** (12 fichiers sur `valve1`, 3 sur `valve2`, 11 sur `other`).
        - Grille testée sur `valve1` (validation) : nombre de composantes `n_components` $\in \{2, 5, 10, 20\}$ pour la PCA et `(n_estimators, max_samples)` $\in \{50, 100, 200\} \times \{128, 256,512\}$ pour l'Isolation Forest.
    """)
    return


@app.cell(hide_code=True)
def _(
    PROTO_A,
    PROTO_B,
    df_anomaly_free,
    df_other,
    df_valve1,
    df_valve2,
    evaluer_scores,
    mo,
    preparer_protocole_a,
    preparer_protocole_b,
    rechercher_hyperparams_baseline,
    scorer_if,
    scorer_pca,
    sensor_cols,
    tracer_comparaison_baselines_val,
):
    import matplotlib.pyplot as _plt

    # Découpage strict validation (25%) / test (75%) - le test reste intact jusqu'à la Section 4
    splits_groupes = {
        "valve1": {"val": df_valve1[:4], "test": df_valve1[4:]},
        "valve2": {"val": df_valve2[:1], "test": df_valve2[1:]},
        "other": {"val": df_other[:3], "test": df_other[3:]},
    }

    # Définis une seule fois pour garantir exactement les mêmes clés partout
    protocoles = [
        (PROTO_A , lambda dfs: preparer_protocole_a(df_anomaly_free, dfs, sensor_cols)),
        (PROTO_B, lambda dfs: preparer_protocole_b(dfs, sensor_cols)),
    ]

    # Réglage des hyperparamètres sur la validation de valve1 
    historique_val = []
    meilleurs_params = {}

    for _proto_nom, _prep_fn in protocoles:
        _X_tr_v, _X_ev_v, _y_ev_v = _prep_fn(splits_groupes["valve1"]["val"])
        _hist_p, _meilleurs_p = rechercher_hyperparams_baseline(_X_tr_v, _X_ev_v, _y_ev_v, _proto_nom)
        historique_val.extend(_hist_p)
        meilleurs_params[_proto_nom] = _meilleurs_p

    # Comparaison A vs B et PCA vs IF sur la VALIDATION des 3 groupes
    resultats_baseline_val = []
    res_baseline_val_groupes = {}

    for _groupe, _split in splits_groupes.items():
        res_baseline_val_groupes[_groupe] = {}
        for _proto_nom, _prep_fn in protocoles:
            _X_tr_v, _X_ev_v, _y_ev_v = _prep_fn(_split["val"])
            _n_comp_opt = meilleurs_params[_proto_nom]["pca"]
            _n_est_opt, _max_samp_opt = meilleurs_params[_proto_nom]["if"]

            _m_pca = evaluer_scores(_y_ev_v, scorer_pca(_X_tr_v, _X_ev_v, _n_comp_opt))
            _m_if = evaluer_scores(_y_ev_v, scorer_if(_X_tr_v, _X_ev_v, _n_est_opt, _max_samp_opt))

            res_baseline_val_groupes[_groupe][_proto_nom] = {"PCA": _m_pca, "IF": _m_if}
            resultats_baseline_val.append({
                "Groupe (val)": _groupe,
                "Protocole": _proto_nom,
                "Modèle": f"PCA (k={_n_comp_opt})",
                "AP (val)": _m_pca["AP"],
                "Meilleur F1 (val)": _m_pca["meilleur_F1"],
            })
            resultats_baseline_val.append({
                "Groupe (val)": _groupe,
                "Protocole": _proto_nom,
                "Modèle": f"Isolation Forest (n={_n_est_opt}, ms={_max_samp_opt})",
                "AP (val)": _m_if["AP"],
                "Meilleur F1 (val)": _m_if["meilleur_F1"],
            })

    # Graphique
    _fig_base = tracer_comparaison_baselines_val(res_baseline_val_groupes)

    mo.vstack([
        mo.md("### Exploration des hyperparamètres sur `valve1` (Validation)"),
        mo.ui.table(historique_val),
        mo.md("### Comparaison des configurations retenues sur la Validation (`valve1`, `valve2`, `other`)"),
        _fig_base,
        mo.ui.table(resultats_baseline_val),
    ])
    return (
        meilleurs_params,
        protocoles,
        res_baseline_val_groupes,
        splits_groupes,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Nous pouvons observer que le protocole B surpasse le protocole A sur les trois groupes. De plus, le modèle PCA à k=10 semble mieux performer que l'Isolation Forest sauf pour le `valve2`.

    Pour le test, nous garderons le **protocole B** avec **PCA (k=10)** et **Isolation Forest (n=100, ms=256)**.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. L'approche par Deep Learning (Autoencodeur Convolutif 1D)

    Quel modèle, quelle stratégie d'adaptation,
    quels réglages essayés (comparés sur la validation) ?

    Les baselines classiques (`PCA` et `Isolation Forest`) aplatissent chaque fenêtre de 32s en un vecteur de 256 valeurs indépendantes et perdent la structure temporelle du signal. Nous testons un **Autoencodeur Convolutif 1D** entraîné uniquement sur les fenêtres saines .

    Nous allons :
    1. **Tester la taille de l'espace latent (`canaux` $\in \{4, 8, 16\}$) et le nombre d'époques (`epochs` $\in \{15, 30\}$) :**
       - Avec 8 capteurs sur 32 pas de temps (256 valeurs), deux convolutions de pas 2 réduisent la longueur temporelle à `8` et produisent 2 $\times$ canaux latents (soit 16 $\times$ canaux valeurs au goulot d'étranglement) :
         - `canaux = 4` -> `64` valeurs latentes (compression $\times$ 4) ;
         - `canaux = 8` -> `128` valeurs latentes (compression $\times$ 2) ;
         - `canaux = 16` -> `256` valeurs latentes (compression $\times$ 1) ;
       - Nous testons 15 et 30 époques (`lr = 1e-3`, `batch_size = 64`)
    2. **Comparer les Protocoles A et B** sur les 3 groupes (`valve1`, `valve2`, `other`).
    """)
    return


@app.cell(hide_code=True)
def _(
    entrainer_ae,
    evaluer_scores,
    mo,
    predire_erreurs_ae,
    protocoles,
    rechercher_hyperparams_dl,
    res_baseline_val_groupes,
    splits_groupes,
    tracer_comparaison_dl_val,
):
    # Exploration des hyperparamètres sur la validation de valve1 (Protocoles A et B)
    historique_dl_val = []
    meilleurs_params_dl = {}

    for _proto_nom, _prep_fn in protocoles:
        _X_tr_v, _X_ev_v, _y_ev_v = _prep_fn(splits_groupes["valve1"]["val"])
        _hist_dl, _meilleurs_dl = rechercher_hyperparams_dl(_X_tr_v, _X_ev_v, _y_ev_v, _proto_nom)
        historique_dl_val.extend(_hist_dl)
        meilleurs_params_dl[_proto_nom] = _meilleurs_dl

    # 2. Comparaison sur la VALIDATION des 3 groupes (le TEST reste intact)
    res_dl_val_groupes = {}
    _resultats_dl_val = []

    for _groupe in ["valve1", "valve2", "other"]:
        res_dl_val_groupes[_groupe] = {}
        for _proto_nom, _prep_fn in protocoles:
            _X_tr_v, _X_ev_v, _y_ev_v = _prep_fn(splits_groupes[_groupe]["val"])
            _c_opt = meilleurs_params_dl[_proto_nom]["canaux"]
            _ep_opt = meilleurs_params_dl[_proto_nom]["epochs"]

            _ae_g, _pertes_g, _duree_g = entrainer_ae(
                _X_tr_v, canaux=_c_opt, epochs=_ep_opt, lr=1e-3, batch_size=64, seed=0
            )
            _sc_g, _ = predire_erreurs_ae(_ae_g, _X_ev_v)
            _m_g = evaluer_scores(_y_ev_v, _sc_g)

            res_dl_val_groupes[_groupe][_proto_nom] = _m_g
            _resultats_dl_val.append({
                "Groupe (val)": _groupe,
                "Protocole": _proto_nom,
                "Config": f"Conv1D (c={_c_opt}, ep={_ep_opt})",
                "temps d'entrainement (s)": round(_duree_g, 2),
                "AP (val)": _m_g["AP"],
                "Meilleur F1 (val)": _m_g["meilleur_F1"],
            })

    # Figure : comparaison globale sur validation (PCA vs IF vs Conv1D)
    _fig_dl = tracer_comparaison_dl_val(res_baseline_val_groupes, res_dl_val_groupes)
    mo.vstack([
        mo.md("### 1. Grille d'hyperparamètres Conv1D sur `valve1` (Validation)"),
        mo.ui.table(historique_dl_val),
        mo.md("### 2. Meilleures configs Conv1D sur la Validation (`valve1`, `valve2`, `other`)"),
        _fig_dl,
        mo.ui.table(_resultats_dl_val),
    ])
    return meilleurs_params_dl, res_dl_val_groupes


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Sur la validation de `valve1`, on retient `Conv1D (c=8, ep=15)` en Protocole A (`AP = 0.813`) et `Conv1D (c=16, ep=30)` en Protocole B (`AP = 0.935`, `F1 = 0.856`).

    En Protocole B, `Conv1D (c=16, ep=30)` bat l'Isolation Forest sur `valve1` et `other`, reste très proche de la PCA (`~0.01–0.02` d'écart sur une seule graine) et passe derrière sur `valve2` (`0.700` d'AP).

    On garde donc `Conv1D (canaux=16, epochs=30, lr=1e-3, batch_size=64)` sous Protocole B pour le test (entraînement rapide, `< 1 s` par groupe), en notant la limite d'une graine unique et du mélange normalisation/entraînement entre A et B.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Résultats et analyse

    Tableau comparatif (mêmes données, même métrique pour toutes les méthodes),
    cas d'échec, seuil ou réglage
    retenu et sa justification en termes de coût métier.

    ...
    """)
    return


@app.cell(hide_code=True)
def _(
    PROTO_B,
    construire_tableau_moyennes_test,
    evaluer_groupe_test,
    meilleurs_params,
    meilleurs_params_dl,
    mo,
    protocoles,
    splits_groupes,
    tracer_comparaison_test,
):
    _proto_retenu = PROTO_B
    _prep_b = dict(protocoles)[_proto_retenu]

    _k_opt = meilleurs_params[_proto_retenu]["pca"]
    _n_est_opt, _ms_opt = meilleurs_params[_proto_retenu]["if"]
    _c_opt = meilleurs_params_dl[_proto_retenu]["canaux"]
    _ep_opt = meilleurs_params_dl[_proto_retenu]["epochs"]

    _groupes = ["valve1", "valve2", "other"]
    res_test = {}
    tableau_test = []

    for _groupe in _groupes:
        _X_tr_t, _X_ev_t, _y_ev_t = _prep_b(splits_groupes[_groupe]["test"])
        _res_g, _lignes_g = evaluer_groupe_test(
            _X_tr_t, _X_ev_t, _y_ev_t, _k_opt, _n_est_opt, _ms_opt, _c_opt, _ep_opt
        )
        res_test[_groupe] = _res_g
        for _ligne in _lignes_g:
            tableau_test.append({
                "Groupe (test)": _groupe,
                "Protocole": _proto_retenu,
                **_ligne,
            })

    _fig_test = tracer_comparaison_test(
        res_test, _groupes, _proto_retenu, _k_opt, _n_est_opt, _ms_opt, _c_opt, _ep_opt
    )

    mo.vstack([
        mo.md(f"### Résultats finaux sur le test - {_proto_retenu}"),
        _fig_test,
        mo.ui.table(tableau_test),
    ])

    tableau_moyennes_test = construire_tableau_moyennes_test(tableau_test)
    mo.vstack([
        mo.md(f"### Résultats finaux sur le test - {_proto_retenu}"),
        _fig_test,
        mo.ui.table(tableau_test),
        mo.md("### Moyennes sur les groupes (test)"),
        mo.ui.table(tableau_moyennes_test),
    ])
    return (res_test,)


@app.cell
def _(mo):
    mo.md(r"""
    On applique ici le seuil issu de la validation (`0.3029`) aux scores de test de `Conv1D` afin d'obtenir un bilan concret (alertes déclenchées, fausses alertes, anomalies manquées) et d'identifier les capteurs les plus sollicités.

    - **Échelle linéaire (1er bloc) :** met en évidence les pics d'erreur les plus forts, mais leur amplitude élevée écrase la lecture fine près du seuil et fait ressortir fortement `Current` en moyenne.
    - **Échelle logarithmique et médiane (2e bloc) :** facilite la lecture des écarts autour du seuil (`0.303`) et réduit l'influence des valeurs extrêmes pour mieux repérer les capteurs impliqués de façon plus régulière.
    """)
    return


@app.cell
def _(mo):
    selecteur_groupe = mo.ui.dropdown(
        options=["valve1", "valve2", "other"],
        value="valve1",
        label="Groupe à inspecter",
    )
    selecteur_groupe
    return (selecteur_groupe,)


@app.cell(hide_code=True)
def _(
    PROTO_B,
    calculer_bilan_detection,
    mo,
    res_dl_val_groupes,
    res_test,
    selecteur_groupe,
    sensor_cols,
    tracer_diagnostic,
):
    _groupe = selecteur_groupe.value

    _scores = res_test[_groupe]["Conv1D"]["scores"]
    _y = res_test[_groupe]["y_true"]
    _err_cap = res_test[_groupe]["Conv1D"]["err_capteurs"]
    _seuil = res_dl_val_groupes["valve1"][PROTO_B]["seuil_f1"]

    _bilan = calculer_bilan_detection(_scores, _y, _seuil)
    _fig = tracer_diagnostic(
        _scores,
        _y,
        _bilan["alertes"],
        _seuil,
        _err_cap,
        sensor_cols,
        _groupe,
        mode="lineaire",
    )

    mo.vstack([
        mo.md(
            f"**Bilan de détection sur `{_groupe}` (seuil issu de la validation = `{_seuil:.4f}`)** - "
            f"Bien détectées : `{_bilan['vp']}` · Manquées : `{_bilan['fn']}` · "
            f"Fausses alertes : `{_bilan['fp']}` · Normales OK : `{_bilan['vn']}` "
            f"(Précision = `{_bilan['precision']:.3f}`, Rappel = `{_bilan['rappel']:.3f}`)"
        ),
        _fig,
    ])
    return


@app.cell(hide_code=True)
def _(
    PROTO_B,
    res_dl_val_groupes,
    res_test,
    selecteur_groupe,
    sensor_cols,
    tracer_diagnostic,
):
    _groupe = selecteur_groupe.value

    _scores = res_test[_groupe]["Conv1D"]["scores"]
    _y = res_test[_groupe]["y_true"]
    _err_cap = res_test[_groupe]["Conv1D"]["err_capteurs"]
    _seuil = res_dl_val_groupes["valve1"][PROTO_B]["seuil_f1"]
    _alertes = (_scores > _seuil).astype(int)

    _fig_log = tracer_diagnostic(
        _scores,
        _y,
        _alertes,
        _seuil,
        _err_cap,
        sensor_cols,
        _groupe,
        mode="log",
    )
    _fig_log
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Cette vérification sur `Current` (`valve1`, 12 fichiers de test) explique les pics d'erreur très élevés du graphique linéaire :

    - **Fichier `5` :** `std_Current_400` atteint `10.22195` (contre ~`0.27` sur les autres fichiers), signe qu'une variation forte apparaît dès les 400 premières secondes utilisées pour le calibrage.
    - **Après 400 s (`max_suite`) :** les valeurs restent modérées (~`1.51–1.57`) sur les fichiers `0` à `4`, mais grimpent autour de `206–242` sur les fichiers `5` à `11`, créant des écarts importants de reconstruction sur `Current`.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 5. Fiche de décision

    | Rubrique | Votre réponse |
    |---|---|
    | Problème métier | Détection d'anomalies sur une pompe à eau industrielle |
    | Baseline classique et son score | PCA (k=10) et Isolation Forest (n=100, ms=256) |
    | Modèle retenu et pourquoi | Autoencodeur Conv1D (canaux=16, epochs=30, lr=1e-3, batch_size=64) sous Protocole B car c'est la config la plus performante en validation sur valve1 (AP = 0.935, F1 = 0.856) et le meilleur modèle en test sur valve1 (AP = 0.886, F1 = 0.841). |
    | Métrique principale et score obtenu | AP , Conv1D (c=16, ep=30) avec 0.782 d'AP moyen sur les 3 groupes. |
    | Seuil ou réglage retenu, justification métier | Hyperparamètres choisis sur la validation de valve1 (canaux=16, epochs=30, lr=1e-3, batch_size=64), et seuil d'alerte (0.3029) issu de la validation de valve1 en Protocole B |
    | Coût (annotation, entraînement, inférence, matériel) | Quelques secondes d'entrainement |
    | Principaux cas d'échec | Baisse de performance sur le groupe other en test et retrait face à Isolation Forest et PCA sur valve2 en test |
    | Le deep learning est-il justifié ici ? | Non la PCA (k=10) garde un AP moyen légèrement supérieur sur le test  |
    | Déployable en l'état ? Sinon, que manque-t-il ? | Non |
    """)
    return


if __name__ == "__main__":
    app.run()
