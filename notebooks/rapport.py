import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", auto_download=["html"])


@app.cell(hide_code=True)
def _():
    import marimo as mo
    import logging
    from construction_usine.tools.config import ConfigController, ROOT
    from construction_usine.tools.environment import set_seed
    from construction_usine.maintenance_pompe.pompe_baselines import (
        rechercher_hyperparams_baseline,
        scorer_if,
        scorer_pca,
    )
    from construction_usine.maintenance_pompe.pompe_deep_learning import (
        entrainer_ae,
        predire_erreurs_ae,
        rechercher_hyperparams_dl,
    )
    from construction_usine.maintenance_pompe.pompe_utils import (
        calculer_bilan_detection,
        preparer_protocole_a,
        preparer_protocole_b,
        evaluer_scores,
    )
    from construction_usine.maintenance_pompe.pompe_tracer_graphique import (
        tracer_comparaison_baselines_val,
        tracer_comparaison_dl_val,
        tracer_comparaison_test,
        tracer_diagnostic,
    )

    from construction_usine.maintenance_pompe.pompe_evaluation_test import (
        construire_tableau_moyennes_test,
        evaluer_groupe_test,
    )

    from construction_usine.data_loader.data_controller import load_skab_dataset
    from construction_usine.data_loader.skab_dataloader import SKABController
    from construction_usine.data_loader.analysis import plot_skab

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(levelname)s | %(filename)s | %(message)s", datefmt="%H:%M:%S"
    )

    LOGGER = logging.getLogger("Marimo")

    # Initilisation des fichiers de configuration
    config = ConfigController.get_config(ROOT / "configs" / "default.yaml").cfg

    # Fixe la seed
    set_seed()

    PROTO_A = "Protocole A (anomaly-free)"
    PROTO_B = "Protocole B (début 400s)"
    return (
        PROTO_A,
        PROTO_B,
        SKABController,
        calculer_bilan_detection,
        construire_tableau_moyennes_test,
        entrainer_ae,
        evaluer_groupe_test,
        evaluer_scores,
        load_skab_dataset,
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
    # Projet Usine 4.0

    ## Sommaire

    1. [Vérification de l'installation](#1-verification-de-linstallation)
    2. [Observation des données](#2-observation-des-donnees)
        - 2.1. [NEU-DET dataset](#21-neu-det-dataset)
        - 2.2. [SKAB dataset](#22-skab-dataset)
    3. [Reconnaître les défauts (NEU-DET)](#3-reconnaitre-les-defauts-neu-det)
       - 3.1. [Baseline](#31-baseline)
       - 3.2. [Modèle de deep learning : YOLOv8n et MobileSAM](#32-modele-de-deep-learning-yolov8n-et-mobilesam)
       - 3.3. [Comparaisons de modèles et fiche de décision](#33-comparaisons-de-modeles-et-fiche-de-decision)
    4. [Apprendre les défauts rares](#4apprendre-les-defauts-rares)
       - 4.1. [Baseline](#41-baseline)
       - 4.2. [Modèle de deep learning](#42-modele-de-deep-learning)
       - 4.3. [Comparaisons de modèles et fiche de décision](#43-comparaisons-de-modeles-et-fiche-de-decision)
    5. [Séries temporelles - Maintenance des pompes](#5-series-temporelles-maintenance-des-pompes)
       - 5.1. [Objectif et présentation des données SKAB](#51-objectif-et-presentation-des-donnees-skab)
       - 5.2. [La baseline classique : PCA et Isolation Forest](#52-la-baseline-classique-pca-et-isolation-forest)
       - 5.3. [L'approche par Deep Learning (Autoencodeur Convolutif 1D)](#53-lapproche-par-deep-learning-autoencodeur-convolutif-1d)
       - 5.4. [Résultats et analyse](#54-resultats-et-analyse)
       - 5.5. [Fiche de décision](#55-fiche-de-decision)
    6. [Conclusion](#6conclusion)
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    import construction_usine.tools.environment as environment

    DEVICE = environment.get_device()
    info = f"Threads CPU : {environment.get_threads()}" if DEVICE == "cpu" else "Le projet tourne sur GPU"

    mo.vstack(
        [
            mo.md("## 1. Vérification de l'installation"),
            mo.callout(mo.md(f"- Matériel utilisé : **{DEVICE}**\n- {info}"), kind="info"),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Observation des données
    ### 2.1. NEU-DET dataset

    Le dataset Neu-DET est composoé de pairs d'images au format jpg et d'annotations XML qui représentent les boîtes YOLO à prédire ainsi que leurs classes.
    """)
    return


@app.cell
def _(mo):
    first_button = mo.ui.run_button(label="Afficher Neu-dataset")
    first_button
    return (first_button,)


@app.cell
def _(first_button):
    from construction_usine.data_loader.data_controller import load_neu_dataset
    import construction_usine.data_loader.analysis as analysis

    loaders, classes = None, None

    if first_button.value:
        loaders, classes = load_neu_dataset()
        analysis.plot_neudet_samples_with_boxes(loaders["train"])
    return analysis, classes, loaders


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Les images et les boîtes de Neu-DET sont converties en interne pour en faire des DataLoaders classiques de pytorch ; elles deviennent donc facilement utilisables comme le FashionMNIST (livré avec la bibliothèque pytorch).

    Avec :
    - Forme des tenseurs (3,200,200), à savoir que les 3 canaux RGB sont égaux pour créer un niveau de gris. On utilise 3 canaux pour pouvoir utiliser ces images directement sur des backbones pré-entraînés (en test).
    - Clés des labels :
      - "boxes": objets de type BoundingBoxes avec les coordonnées des boîtes sur l'image (une image peut avoir plusieurs boîtes)
      - "labels": le type de défauts parmi "patches", "pitted surface", "scratches"...
      - "image_id": le lien vers l'image originale
      - "area": la taille des boîtes
    """)
    return


@app.cell
def _(loaders):
    images, labels = next(iter(loaders["train"]))
    {"Forme des tenseurs d'images": images[0].shape, "Clés du dictionnaire des labels": labels[0].keys()}
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    #### Analyse du dataset

    Les images peuvent contenir plusieurs boites représentant chacune des classes de défauts différentes. Ainsi, il peut existé un déséquilibre de classes dans le dataset de base.
    C'est sur cette idée que repose le point 4 "Apprendre les défauts rares" ou l'on créer artificiellement une classe rare. L'objectif içi est de savoir si il existe déjà des classes rares pour nos modèles généralistes.
    """)
    return


@app.cell
def _(mo):
    second_button = mo.ui.run_button(label="Créer le rapport sur les classes")
    second_button
    return (second_button,)


@app.cell
def _(classes, loaders, second_button):
    from construction_usine.data_loader.analysis import report_class_balance, count_classes, splits_from_loaders

    if second_button.value:
        report_class_balance(count_classes(splits_from_loaders(loaders)), classes)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    On observe aucun déséquilibre important (ratio max/min < 10), ce qui permet d'utiliser le dataset tel quel et non de déjà faire de la data augmentation.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 2.2. SKAB dataset

    Le dataset SKAB est une série temporelle avec n features (valeurs de capteurs a l'instant t) et une feature "anomalie".
    """)
    return


@app.cell
def _(load_skab_dataset, mo):
    df_anomaly_free, cols = load_skab_dataset()

    multiselect = mo.ui.multiselect(options=cols)
    return cols, df_anomaly_free, multiselect


@app.cell
def _(mo, multiselect):
    mo.hstack([multiselect, mo.md(f"Has value: {multiselect.value}")])
    return


@app.cell
def _(analysis, df_anomaly_free, multiselect):
    if multiselect.value:
        analysis.plot_skab(df_anomaly_free, multiselect.value)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Reconnaître les défauts (NEU-DET)

    ### 3.1 Baseline
    Section réservée aux résultats de la baseline (Histogramme / LBP + SVM).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 3.2 Modèle de deep learning : YOLOv8n et MobileSAM

    Pour détecter et localiser les 6 types de défauts sur les images de Neu-DET, on utilise un modèle **YOLOv8n** (3,1 M de paramètres, 6,5 Mo) entraîné sur le split train (1 260 images, `imgsz=320`, 40 époques).

    Quelques choix faits pour l'entraînement et l'évaluation :

    - Les augmentations de teinte et de saturation (`hsv_h`, `hsv_s`) sont désactivées puisque les images sont en niveaux de gris. On garde par contre les retournements (`flipud`, `fliplr`) et les variations de luminosité (`hsv_v`).
    - Le seuil de confiance est choisi uniquement sur le jeu de validation pour éviter toute fuite de données sur le test. On compare deux seuils : celui qui maximise le score F1, et celui qui minimise un coût simple où un défaut raté coûte 5 fois plus cher qu'une fausse alerte (`5 * FN + 1 * FP`).
    """)
    return


@app.cell(hide_code=True)
def _():
    import json

    import matplotlib.pyplot as plt

    from construction_usine.detection.yolo_sam_pipeline import (
        charger_modele_neu,
        dossier_run,
        evaluer_yolo_plus_sam,
        executer_pipeline_detection,
        preparer_dataset_yolo,
        visualiser_predictions_image,
    )

    return (
        charger_modele_neu,
        dossier_run,
        evaluer_yolo_plus_sam,
        executer_pipeline_detection,
        json,
        plt,
        preparer_dataset_yolo,
        visualiser_predictions_image,
    )


@app.cell(hide_code=True)
def _(mo):
    bouton_pipeline_yolo = mo.ui.run_button(
        label="Lancer la pipeline YOLOv8n + MobileSAM",
    )
    mo.vstack([
        bouton_pipeline_yolo,
        mo.md(
            "*Télécharge yolov8n.pt et mobile_sam.pt dans ./models/ "
            "s'ils ne sont pas encore présents.*"
        ),
    ])
    return (bouton_pipeline_yolo,)


@app.cell(hide_code=True)
def _(
    bouton_pipeline_yolo,
    dossier_run,
    executer_pipeline_detection,
    json,
    mo,
):
    if bouton_pipeline_yolo.value:
        with mo.status.spinner(
            title="Exécution de la pipeline YOLOv8n + MobileSAM en cours...",
            subtitle="Téléchargement des poids dans ./models/ puis entraînement et évaluation.",
        ):
            executer_pipeline_detection(
                epochs=40,
                imgsz=320,
                modele_base="yolov8n.pt",
                nom_run="neu_yolov8n",
            )

    _json_path = dossier_run("neu_yolov8n") / "bilan_yolo_sam.json"
    bilan_yolo_neu = json.loads(_json_path.read_text(encoding="utf-8")) if _json_path.exists() else None
    return (bilan_yolo_neu,)


@app.cell(hide_code=True)
def _(bilan_yolo_neu, mo, plt):
    if bilan_yolo_neu is None:
        mo.callout(
            mo.md(
                "Fichier `bilan_yolo_sam.json` introuvable dans `./models/yolo_runs/neu_yolov8n/`. "
                "Cliquez sur **Lancer la pipeline YOLOv8n + MobileSAM** ci-dessus "
                "(ou exécutez `uv run python -m construction_usine` en option)."
            ),
            kind="warn",
        )
    else:
        _ap_val = bilan_yolo_neu["ap_val"]
        _ap_test = bilan_yolo_neu["ap_test"]
        _seuils_info = bilan_yolo_neu["seuils"]
        _c = _seuils_info["courbe_val"]
        _ap_val_cls = {d["classe"]: d["ap50"] for d in _ap_val["par_classe"]}

        # 1. Tableau des AP par classe (Validation vs Test)
        _lignes_ap = [
            "| Classe de défaut | AP@0.5 (Val) | AP@0.5 (Test) | AP@0.5:0.95 (Test) | Écart localisation (Test) |",
            "|---|---|---|---|---|",
        ]
        for _rv, _rt in zip(_ap_val["par_classe"], _ap_test["par_classe"], strict=True):
            _lignes_ap.append(
                f"| `{_rt['classe']}` | {_rv['ap50']:.3f} | **{_rt['ap50']:.3f}** | "
                f"{_rt['ap50_95']:.3f} | {_rt['ecart_localisation']:.3f} |"
            )
        _lignes_ap.append(
            f"| **Moyenne globale (mAP)** | **{_ap_val['map50']:.3f}** | **{_ap_test['map50']:.3f}** | "
            f"**{_ap_test['map50_95']:.3f}** | - |"
        )

        # 2. Double graphique sur la validation : Précision/Rappel/F1 + Coût
        _s_f1 = _seuils_info["seuil_f1_max"]
        _s_cout = _seuils_info.get("seuil_cout_min", 0.30)

        _fig_seuils, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(10.5, 3.3))
        _ax1.plot(_c["seuil"], _c["precision"], label="Précision")
        _ax1.plot(_c["seuil"], _c["rappel"], label="Rappel")
        _ax1.plot(_c["seuil"], _c["f1"], label="F1", ls="--")
        _ax1.axvline(_s_f1, color="tab:green", ls=":", label=f"Seuil F1 max ({_s_f1:.2f})")
        _ax1.axvline(_s_cout, color="tab:red", ls=":", label=f"Seuil coût min ({_s_cout:.2f})")
        _ax1.set_xlabel("Seuil de confiance")
        _ax1.set_ylim(0, 1)
        _ax1.set_title("Précision / Rappel / F1 (Validation)")
        _ax1.legend(fontsize=8)

        if "cout" in _c:
            _ax2.plot(_c["seuil"], _c["cout"], color="tab:purple", label="Coût (5*FN + 1*FP)")
            _ax2.axvline(_s_cout, color="tab:red", ls=":", label=f"Minimum ({_s_cout:.2f})")
            _ax2.set_xlabel("Seuil de confiance")
            _ax2.set_ylabel("Coût total (Validation)")
            _ax2.set_title("Coût selon le seuil (Validation)")
            _ax2.legend(fontsize=8)
        else:
            _ax2.axis("off")
        _fig_seuils.tight_layout()

        _t_f1 = _seuils_info["test_seuil_f1_max"]
        _t_cout = _seuils_info.get("test_seuil_cout_min", _seuils_info.get("test_seuil_retenu"))
        _fps = 1000.0 / _seuils_info["latence_yolo_ms"] if _seuils_info["latence_yolo_ms"] > 0 else 0.0

        _contenu_yolo = mo.vstack([
            mo.md("#### Performances par classe (Validation vs Test)"),
            mo.md("\n".join(_lignes_ap)),
            mo.md(
                f"- Pas de surapprentissage visible entre la validation (`mAP@0.5 = {_ap_val['map50']:.3f}`) et le test (`mAP@0.5 = {_ap_test['map50']:.3f}`).\n"
                f"- Les défauts bien marqués obtiennent les meilleurs scores sur la validation : `patches` (`{_ap_val_cls['patches']:.3f}`) et `scratches` (`{_ap_val_cls['scratches']:.3f}`), suivis de `pitted_surface` (`{_ap_val_cls['pitted_surface']:.3f}`) et `inclusion` (`{_ap_val_cls['inclusion']:.3f}`).\n"
                f"- Les textures diffuses restent plus difficiles, en particulier `crazing` (`{_ap_val_cls['crazing']:.3f}`) et `rolled-in_scale` (`{_ap_val_cls['rolled-in_scale']:.3f}`), car leurs contours sont moins nets, ce qui rend le recouvrement des boîtes (IoU) plus sensible."
            ),
            mo.md("#### Choix du seuil de confiance sur la validation et mesure sur le test"),
            _fig_seuils,
            mo.md(
                f"- Avec le seuil F1 max (`{_t_f1['seuil']:.2f}`) sur le test : précision de {_t_f1['precision']:.1%}, "
                f"rappel de {_t_f1['rappel']:.1%} et F1 = {_t_f1['f1']:.2f}.\n"
                f"- Avec le seuil coût min (`{_t_cout['seuil']:.2f}`) sur le test : précision de {_t_cout['precision']:.1%}, "
                f"rappel de {_t_cout['rappel']:.1%} et F1 = {_t_cout['f1']:.2f} "
                f"(TP={_t_cout['tp']}, FP={_t_cout['fp']}, FN={_t_cout['fn']}).\n"
                f"- Temps d'inférence moyen de YOLOv8n : {_seuils_info['latence_yolo_ms']:.1f} ms par image (environ {_fps:.0f} FPS)."
            ),
        ])

    _contenu_yolo
    return


@app.cell(hide_code=True)
def _(mo):
    bouton_yolo_sam = mo.ui.run_button(label="Tester la segmentation fine : YOLO + MobileSAM")
    bouton_yolo_sam
    return (bouton_yolo_sam,)


@app.cell(hide_code=True)
def _(
    bilan_yolo_neu,
    bouton_yolo_sam,
    charger_modele_neu,
    evaluer_yolo_plus_sam,
    mo,
    plt,
):
    if bouton_yolo_sam.value and bilan_yolo_neu is not None:
        _seuil_sam = bilan_yolo_neu["seuils"].get("seuil_cout_min", 0.30)
        _modele_neu = charger_modele_neu("neu_yolov8n")
        _bilan_sam = evaluer_yolo_plus_sam(_modele_neu, conf=_seuil_sam, imgsz=320)
        _visuels = _bilan_sam["visuels"]

        _fig_sam, _axes = plt.subplots(len(_visuels), 2, figsize=(7.0, 2.5 * len(_visuels)))
        for _idx, _item in enumerate(_visuels):
            _axes[_idx, 0].imshow(_item["img_yolo"])
            _axes[_idx, 0].set_title(
                f"{_item['classe']} - YOLO ({_item['dt_yolo_ms']:.0f} ms)", fontsize=8.5
            )
            _axes[_idx, 1].imshow(_item["img_sam"])
            _axes[_idx, 1].set_title(
                f"{_item['classe']} - YOLO+SAM (+{_item['dt_sam_ms']:.0f} ms)", fontsize=8.5
            )
            for _col in range(2):
                _axes[_idx, _col].axis("off")
        _fig_sam.tight_layout()

        _sortie_sam = mo.vstack([
            _fig_sam,
            mo.callout(
                mo.md(
                    f"Bilan YOLO + MobileSAM : YOLOv8n seul prend {_bilan_sam['latence_moy_yolo_ms']:.1f} ms/img, "
                    f"et MobileSAM ajoute environ {_bilan_sam['latence_moy_sam_ms']:.0f} ms/img. "
                    "Les masques suivent bien les défauts nets (`patches`, `inclusion`), mais sont moins précis sur les textures diffuses "
                    "comme `crazing` ou `pitted_surface`."
                ),
                kind="info",
            ),
        ])
    else:
        _sortie_sam = mo.md("Cliquez sur le bouton ci-dessus pour tester la segmentation MobileSAM sur une image de chaque classe.")

    _sortie_sam
    return


@app.cell(hide_code=True)
def _(
    bilan_yolo_neu,
    charger_modele_neu,
    mo,
    plt,
    preparer_dataset_yolo,
    visualiser_predictions_image,
):
    if bilan_yolo_neu is not None:
        _, _splits, _ = preparer_dataset_yolo()
        _chemin_image = _splits["test"][0]  # remplace par n'importe quel chemin d'image
        _seuil = bilan_yolo_neu["seuils"].get("seuil_cout_min", 0.30)
        _img_annotee = visualiser_predictions_image(
            _chemin_image,
            modele_yolo=charger_modele_neu("neu_yolov8n"),
            conf=_seuil,
            imgsz=320,
        )
        _fig_test, _ax = plt.subplots(figsize=(4.5, 4.5))
        _ax.imshow(_img_annotee)
        _ax.set_title(_chemin_image.name, fontsize=9)
        _ax.axis("off")
        _fig_test.tight_layout()
        _visuel_test = mo.vstack([
            mo.md("#### Exemple de détection sur une image de test"),
            _fig_test,
        ])
    else:
        _visuel_test = mo.md("Lancez d'abord le pipeline (`uv run python -m construction_usine`) pour voir un exemple.")
    _visuel_test
    return



@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 3.3 Comparaisons de modèles et fiche de décision

    #TODO compléter la baseline du tableau
    | Critère | Baseline (Histogramme/LBP + SVM) | YOLOv8n (retenu) | YOLOv8n + MobileSAM |
    |---|---|---|---|
    | Sortie du modèle |  | Boîtes et classes des défauts | Boîtes, classes et masques de segmentation |
    | Score sur le test |  | mAP@0.5 = 0,716 (mAP@0.5:0.95 = 0,391) | Même détection que YOLOv8n |
    | Temps d'inférence |  | 0,6 ms d'inférence (1,1 ms total) sur GPU / ~6,4 ms (~155 FPS) sur CPU | 150 à 400 ms / image sur CPU |
    | Poids des fichiers |  | 6,5 Mo (`best.pt`) | + 39 Mo (`mobile_sam.pt`) |
    | Usage retenu |  | Retenu pour la détection temps réel | Utile uniquement pour l'analyse hors-ligne |

    #### Fiche de décision

    - Modèle choisi : on retient **YOLOv8n seul** avec le seuil optimisé sur le coût (`5 * FN + 1 * FP`), ce qui permet de limiter les défauts non détectés.
    - Pourquoi ce choix : contrairement à une classification globale, YOLO localise chaque défaut sur l'image. Il obtient de bons scores sur la validation pour les défauts nets (`patches` : 0,943, `scratches` : 0,862) tout en restant léger (6,5 Mo) et rapide même sans GPU (~155 FPS sur CPU, 0,6 ms d'inférence sur GPU RTX PRO 2000). MobileSAM ajoute trop de latence et fonctionne mal sur les textures floues.
    - Limites et améliorations possibles : les classes `crazing` (AP@0.5 = 0,325 sur la validation) et `rolled-in_scale` (0,426 sur la validation) restent moins bien détectées à cause de leurs contours peu marqués. Ajouter plus d'exemples ou utiliser des techniques adaptées aux classes difficiles (section 4) pourrait améliorer ce point.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Séries temporelles - Maintenance des pompes
    ### 5.1. Objectif et présentation des données SKAB

    L'objectif est de détecter les anomalies de fonctionnement sur une pompe industrielle à partir de plusieurs capteurs (vibrations, courant, pression, température, tension, débit) afin d'intervenir avant la panne critique.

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
def _(
    PROTO_A,
    PROTO_B,
    SKABController,
    cols,
    df_anomaly_free,
    mo,
    preparer_protocole_a,
    preparer_protocole_b,
):
    # Chargement de anomaly-free (Protocole A)
    # df_anomaly_free, cols = load_skab_dataset()

    # Répertorie tous les groupes d'expériences (valve1, valve2, other)
    skab_ctrl = SKABController()
    entries = skab_ctrl.list_all_entries(skab_ctrl.config_handler["dataset_dir"])

    # Chargement des fichiers de valve1, valve2, other
    df_valve1 = [SKABController.load_skab_data(p) for p in sorted(entries["valve1"])]
    df_valve2 = [SKABController.load_skab_data(p) for p in sorted(entries["valve2"])]
    df_other  = [SKABController.load_skab_data(p) for p in sorted(entries["other"])]

    # Colonnes capteurs (on retire datetime, anomaly, changepoint)
    sensor_cols = [c for c in cols if c not in ("datetime", "anomaly", "changepoint")]

    # Découpage strict validation (25%) / test (75%)
    splits_groupes = {
        "valve1": {"val": df_valve1[:4], "test": df_valve1[4:]},
        "valve2": {"val": df_valve2[:1], "test": df_valve2[1:]},
        "other": {"val": df_other[:3], "test": df_other[3:]},
    }

    # Protocoles
    protocoles = [
        (PROTO_A, lambda dfs: preparer_protocole_a(df_anomaly_free, dfs, sensor_cols)),
        (PROTO_B, lambda dfs: preparer_protocole_b(dfs, sensor_cols)),
    ]

    # Etats des cellules marimo
    get_pompe_res_baseline_val, set_pompe_res_baseline_val = mo.state(None)
    get_pompe_res_dl_val, set_pompe_res_dl_val = mo.state(None)
    get_pompe_params_baseline_val, set_pompe_params_baseline_val = mo.state(None)
    get_pompe_params_dl_val, set_pompe_params_dl_val = mo.state(None)

    print(sensor_cols)
    return (
        get_pompe_params_baseline_val,
        get_pompe_params_dl_val,
        get_pompe_res_baseline_val,
        get_pompe_res_dl_val,
        protocoles,
        sensor_cols,
        set_pompe_params_baseline_val,
        set_pompe_params_dl_val,
        set_pompe_res_baseline_val,
        set_pompe_res_dl_val,
        splits_groupes,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 5.2. La baseline classique : PCA et Isolation Forest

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


@app.cell
def _(mo):
    pompe_baseline_button_val = mo.ui.run_button(label="Lancer PCA et IF sur la validation")
    pompe_baseline_button_val
    return (pompe_baseline_button_val,)


@app.cell(hide_code=True)
def _(
    evaluer_scores,
    mo,
    pompe_baseline_button_val,
    protocoles,
    rechercher_hyperparams_baseline,
    scorer_if,
    scorer_pca,
    set_pompe_params_baseline_val,
    set_pompe_res_baseline_val,
    splits_groupes,
    tracer_comparaison_baselines_val,
):
    mo.stop(
        not pompe_baseline_button_val.value,
        mo.callout(
            mo.md("Cliquez sur le bouton ci-dessus."),
            kind="warn",
            title="Validation PCA / IF non lancée.",
        ),
    )

    # Réglage des hyperparamètres sur la validation de valve1 
    historique_val = []
    meilleurs_params_baseline = {}

    for _proto_nom, _prep_fn in protocoles:
        _X_tr_v, _X_ev_v, _y_ev_v = _prep_fn(splits_groupes["valve1"]["val"])
        _hist_p, _meilleurs_p = rechercher_hyperparams_baseline(_X_tr_v, _X_ev_v, _y_ev_v, _proto_nom)
        historique_val.extend(_hist_p)
        meilleurs_params_baseline[_proto_nom] = _meilleurs_p

    # Comparaison A vs B et PCA vs IF sur la VALIDATION des 3 groupes
    resultats_baseline_val = []
    res_baseline_val_groupes = {}

    for _groupe, _split in splits_groupes.items():
        res_baseline_val_groupes[_groupe] = {}
        for _proto_nom, _prep_fn in protocoles:
            _X_tr_v, _X_ev_v, _y_ev_v = _prep_fn(_split["val"])
            _n_comp_opt = meilleurs_params_baseline[_proto_nom]["pca"]
            _n_est_opt, _max_samp_opt = meilleurs_params_baseline[_proto_nom]["if"]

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

    set_pompe_res_baseline_val(res_baseline_val_groupes)
    set_pompe_params_baseline_val(meilleurs_params_baseline)

    mo.vstack([
        mo.md("**Exploration des hyperparamètres sur `valve1` (Validation)**"),
        mo.ui.table(historique_val),
        mo.md("**Comparaison des configurations retenues sur la Validation (`valve1`, `valve2`, `other`)**"),
        _fig_base,
        mo.ui.table(resultats_baseline_val),
    ])
    return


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
    ### 5.3. L'approche par Deep Learning (Autoencodeur Convolutif 1D)

    Les baselines classiques (`PCA` et `Isolation Forest`) aplatissent chaque fenêtre de 32s en un vecteur de 256 valeurs indépendantes et perdent la structure temporelle du signal. Nous testons un **Autoencodeur Convolutif 1D** entraîné uniquement sur les fenêtres saines .

    Nous allons :
    1. **Tester la taille de l'espace latent (`canaux` $\in \{4, 8, 16\}$) et le nombre d'époques (`epochs` $\in \{15, 30\}$) :**
       - Avec 8 capteurs sur 32 pas de temps (256 valeurs), deux convolutions de pas 2 réduisent la longueur temporelle à `8` et produisent 2 $\times$ canaux latents (soit 16 $\times$ canaux valeurs au goulot d'étranglement) :
         - `canaux = 4` -> `64` valeurs latentes (compression $\times$ 4) ;
         - `canaux = 8` -> `128` valeurs latentes (compression $\times$ 2) ;
         - `canaux = 16` -> `256` valeurs latentes (compression $\times$ 1) ;
       - Nous testons 15 et 30 époques (`lr = 1e-3`, `batch_size = 64`)
    2. **Comparer les Protocoles A et B** sur les 3 groupes (`valve1`, `valve2`, `other`).
    3. **Comparaison avec la baseline**
    """)
    return


@app.cell
def _(mo):
    ae_button = mo.ui.run_button(label="Lancer l'entrainement de la grille Conv1D")
    ae_button
    return (ae_button,)


@app.cell(hide_code=True)
def _(
    ae_button,
    entrainer_ae,
    evaluer_scores,
    mo,
    predire_erreurs_ae,
    protocoles,
    rechercher_hyperparams_dl,
    set_pompe_params_dl_val,
    set_pompe_res_dl_val,
    splits_groupes,
    tracer_comparaison_dl_val,
):
    mo.stop(
            not ae_button.value,
            mo.callout(
                mo.md("Cliquez sur le bouton ci-dessus."),
                kind="warn",
                title="Validation Autoencodeurs non lancée.",
            ),
        )



    # Exploration des hyperparamètres sur la validation de valve1 (Protocoles A et B)
    historique_dl_val = []
    meilleurs_params_dl = {}

    for _proto_nom, _prep_fn in protocoles:
        _X_tr_v, _X_ev_v, _y_ev_v = _prep_fn(splits_groupes["valve1"]["val"])
        _hist_dl, _meilleurs_dl = rechercher_hyperparams_dl(_X_tr_v, _X_ev_v, _y_ev_v, _proto_nom)
        historique_dl_val.extend(_hist_dl)
        meilleurs_params_dl[_proto_nom] = _meilleurs_dl

    # Comparaison sur la validation des 3 groupes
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

    set_pompe_res_dl_val(res_dl_val_groupes)
    set_pompe_params_dl_val(meilleurs_params_dl)

    # Figure : comparaison globale sur validation (PCA vs IF vs Conv1D)
    _fig_dl = tracer_comparaison_dl_val(res_baseline_groupes=None, res_dl_groupes=res_dl_val_groupes)
    mo.vstack([
        mo.md("**Grille d'hyperparamètres Conv1D sur `valve1` (Validation)**"),
        mo.ui.table(historique_dl_val),
        mo.md("**Meilleures configs Conv1D sur la Validation (`valve1`, `valve2`, `other`)**"),
        _fig_dl,
        mo.ui.table(_resultats_dl_val),
    ])
    return (res_dl_val_groupes,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Graphique de validation avec celle de la baseline côte à côte :**
    """)
    return


@app.cell(hide_code=True)
def _(
    get_pompe_res_baseline_val,
    get_pompe_res_dl_val,
    mo,
    tracer_comparaison_dl_val,
):
    _res_baseline = get_pompe_res_baseline_val()
    _res_dl = get_pompe_res_dl_val()

    if not (_res_baseline and _res_dl):
        _sortie = mo.callout(
            mo.md("Veuillez exécuter la ou les cellules correspondantes."),
            kind="warn",
            title="Partie Baseline ou Autoencodeur non lancé",
        )
    else:
        _fig_dl = tracer_comparaison_dl_val(
            res_baseline_groupes=_res_baseline,
            res_dl_groupes=_res_dl,
        )
        _sortie = mo.vstack([_fig_dl])

    _sortie
    return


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
    ### 5.4. Résultats et analyse
    """)
    return


@app.cell
def _(mo):
    pompe_test_button = mo.ui.run_button(label="Entraîner et évaluer les 3 modèles (test)")
    pompe_test_button
    return (pompe_test_button,)


@app.cell(hide_code=True)
def _(
    PROTO_B,
    construire_tableau_moyennes_test,
    evaluer_groupe_test,
    get_pompe_params_baseline_val,
    get_pompe_params_dl_val,
    mo,
    pompe_test_button,
    protocoles,
    splits_groupes,
    tracer_comparaison_test,
):
    _params_baseline = get_pompe_params_baseline_val()
    _params_dl = get_pompe_params_dl_val()

    mo.stop(
        not pompe_test_button.value,
        mo.callout(
            mo.md("Cliquez sur le bouton ci-dessus pour lancer l'évaluation sur le test."),
            kind="warn",
            title="Test non lancé",
        ),
    )

    mo.stop(
        _params_baseline is None or _params_dl is None,
        mo.callout(
            mo.md("Lancez d'abord l'entraînement/calibrage de la baseline et de la grille autoencodeur dans la validation."),
            kind="warn",
            title="Paramètres indisponibles",
        ),
    )

    _proto_retenu = PROTO_B
    _prep_b = dict(protocoles)[_proto_retenu]

    _k_opt = _params_baseline[_proto_retenu]["pca"]
    _n_est_opt, _ms_opt = _params_baseline[_proto_retenu]["if"]
    _c_opt = _params_dl[_proto_retenu]["canaux"]
    _ep_opt = _params_dl[_proto_retenu]["epochs"]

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
        mo.md(f"** Résultats finaux sur le test - {_proto_retenu} **"),
        _fig_test,
        mo.ui.table(tableau_test),
    ])

    tableau_moyennes_test = construire_tableau_moyennes_test(tableau_test)
    mo.vstack([
        mo.md(f"**Résultats finaux sur le test - {_proto_retenu}**"),
        _fig_test,
        mo.ui.table(tableau_test),
        mo.md("**Moyennes sur les groupes (test)**"),
        mo.ui.table(tableau_moyennes_test),
    ])
    return (res_test,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    On applique ici le seuil issu de la validation (`0.3029`) aux scores de test de `Conv1D` afin d'obtenir un bilan concret (alertes déclenchées, fausses alertes, anomalies manquées) et d'identifier les capteurs les plus sollicités.

    - **Échelle linéaire (1er bloc) :** met en évidence les pics d'erreur les plus forts, mais leur amplitude élevée écrase la lecture fine près du seuil et fait ressortir fortement `Current` en moyenne.
    - **Échelle logarithmique et médiane (2e bloc) :** facilite la lecture des écarts autour du seuil (`0.303`) et réduit l'influence des valeurs extrêmes pour mieux repérer les capteurs impliqués de façon plus régulière.
    """)
    return


@app.cell(hide_code=True)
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
    ### 5.5 Fiche de décision

    | Rubrique | Votre réponse |
    |---|---|
    | Problème métier | Détection d'anomalies sur une pompe à eau industrielle |
    | Baseline classique et son score | PCA (k=10) et Isolation Forest (n=100, ms=256) |
    | Modèle retenu et pourquoi | Autoencodeur Conv1D (canaux=16, epochs=30, lr=1e-3, batch_size=64) sous Protocole B car c'est la config la plus performante en validation sur valve1 (AP = 0.935, F1 = 0.856) et le meilleur modèle en test sur valve1 (AP = 0.886, F1 = 0.841). |
    | Métrique principale et score obtenu | AP , Conv1D (c=16, ep=30) avec 0.782 d'AP moyen sur les 3 groupes. |
    | Seuil ou réglage retenu, justification métier | Hyperparamètres choisis sur la validation de valve1 (canaux=16, epochs=30, lr=1e-3, batch_size=64), et seuil d'alerte (0.3029) issu de la validation de valve1 en Protocole B |
    | Coût (annotation, entraînement, inférence, matériel) | 1 à 2 secondes d'entrainement |
    | Principaux cas d'échec | Baisse de performance sur le groupe other en test et retrait face à Isolation Forest et PCA sur valve2 en test |
    | Le deep learning est-il justifié ici ? | Non la PCA (k=10) garde un AP moyen légèrement supérieur sur le test  |
    | Déployable en l'état ? Sinon, que manque-t-il ? | Performance insuffisante : sur valve1 en test, 23 % des anomalies sont manquées (1155 sur 5078) et environ 15 % des fenêtres normales déclenchent une fausse alerte (496 sur 3332). - Résultats instables : l'AP de Conv1D passe de 0.931 en validation à 0.600 en test sur other. - Le protocole B suppose 400 s de fonctionnement sain à chaque démarrage.|
    """)
    return


if __name__ == "__main__":
    app.run()
