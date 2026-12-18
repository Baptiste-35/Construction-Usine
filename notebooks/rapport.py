import marimo

__generated_with = "0.25.2"
app = marimo.App()


@app.cell
def _():
    import marimo as mo
    import logging
    from construction_usine.tools.config import ConfigController, ROOT

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(levelname)s | %(filename)s | %(message)s", datefmt="%H:%M:%S"
    )

    LOGGER = logging.getLogger("Marimo")

    config = ConfigController.get_config(ROOT / "configs" / "default.yaml").cfg
    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Projet Usine 4.0

    ## Sommaire

    1. Vérification de la configuration
    2. Visualisation des datasets
        1. Neu-DET
        2. SKAB
    3. Reconnaître les défauts
       1. Baseline
       2. Modèle de deep learning YOLO
       3. Comparaisons de modèles et fiche de décision
    4. Apprendre les défauts rares
       1. Baseline
       2. Modèle de deep learning
       3. Comparaisons de modèles et fiche de décision
    5. Séries temporelles
       1. Baseline
       2. Modèle de deep learning
       3. Comparaisons de modèles et fiche de décision
    6. Conclusion
    """)
    return


@app.cell
def _(mo):
    import construction_usine.tools.environment as environment

    DEVICE = environment.get_device()
    info = f"Threads CPU : {environment.get_threads()}" if DEVICE == "cpu" else "Le projet tourne sur GPU"

    mo.vstack(
        [
            mo.md("## Vérification de l'installation"),
            mo.callout(mo.md(f"- Matériel utilisé : **{DEVICE}**\n- {info}"), kind="info"),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Observation des données
    ### NEU-DET dataset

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
    ## SKAB

    Le dataset SKAB est une série temporelle avec n features (valeurs de capteurs a l'instant t) et une feature "anomalie".
    """)
    return


@app.cell
def _(mo):
    from construction_usine.data_loader.data_controller import load_skab_dataset

    train_skab_df, cols = load_skab_dataset()

    multiselect = mo.ui.multiselect(options=cols)
    return multiselect, train_skab_df


@app.cell
def _(mo, multiselect):
    mo.hstack([multiselect, mo.md(f"Has value: {multiselect.value}")])
    return


@app.cell
def _(analysis, multiselect, train_skab_df):
    if multiselect.value:
        analysis.plot_skab(train_skab_df, multiselect.value)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Reconnaître les défauts (NEU-DET)

    ### 3.1 Baseline

    La baseline choisis sert de point de comparaison avec YOLO. Elle extrait des descripteurs visuels simples basé sur des variations en échelle de gris grâce à l'histogramme LBP, puis Un SVM apprend ensuite à associer ces caractéristiques à une classe.

    Contrairement à YOLO, cette approche prédit une classe pour l'image entière : elle ne localise pas les défauts et ne fournit donc pas de boîtes.

    Pour la sélection des paramètres du LBP, nous avons comparé visuellement et à l'aide de l'histogramme différentes combinaison pour finalement retenir 24 points pour un rayon de 3 pixels.
    """)
    return


@app.cell(hide_code=True)
def _(plt):
    from PIL import Image
    from skimage.feature import local_binary_pattern
    import numpy as np


    def plot_exemple_lbp(image_path: str, n_points: int = 24, radius: int = 3) -> None:
        """Affiche une image, sa carte LBP et l'histogramme normalisé associé."""
        with Image.open(image_path) as image:
            img_gris = np.asarray(image.convert("L").resize((200, 200)), dtype=np.uint8)

        lbp = local_binary_pattern(img_gris, n_points, radius, method="uniform")
        hist = np.bincount(lbp.astype(np.int32).ravel(), minlength=n_points + 2).astype(np.float32)
        hist /= hist.sum()

        fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))

        axes[0].imshow(img_gris, cmap="gray")
        axes[0].set_title("Image niveaux de gris")
        axes[0].axis("off")

        axes[1].imshow(lbp, cmap="viridis")
        axes[1].set_title(f"Carte LBP (P={n_points}, R={radius})")
        axes[1].axis("off")

        axes[2].bar(range(len(hist)), hist)
        axes[2].set_title("Histogramme LBP normalisé")
        axes[2].set_xlabel("Motif LBP")
        axes[2].set_ylabel("Fréquence")

        plt.tight_layout()
        plt.show()

    plot_exemple_lbp('./data/raw/NEU-DET/IMAGES/crazing_20.jpg', 24, 3)
    plot_exemple_lbp('./data/raw/NEU-DET/IMAGES/crazing_20.jpg', 8, 3)
    plot_exemple_lbp('./data/raw/NEU-DET/IMAGES/crazing_20.jpg', 24, 1)
    return


@app.cell
def _():
    from construction_usine.detection.baseline import baseline_detection

    metrics = baseline_detection()
    return (metrics,)


@app.cell(hide_code=True)
def _(metrics, plt):
    from sklearn.metrics import ConfusionMatrixDisplay

    def afficher_et_critiquer_resultats(resultats: dict) -> None:
        """Affiche et critique les résultats retournés par baseline_detection."""
        val_acc = resultats["validation_accuracy"]
        test_acc = resultats["test_accuracy"]
        ecart_val_test = val_acc - test_acc
        duree = resultats["inference_time"]
        rapport = resultats["classification_report"]
        classes = resultats["classes"]
        meilleur_c = resultats["best_c"]
        matrix = resultats["confusion_matrix"]

        sep2 = "=" * 68
        sep1 = "-" * 68

        # Tableau global
        print(f"\n{sep2}")
        print(f"{'RÉSULTATS DE LA BASELINE (LBP + SVM)':^68}")
        print(sep2)
        print(f"  Meilleur C          : {meilleur_c}")
        print(f"  Temps d'inférence   : {duree*100000:.1f} ms")
        print(f"  Accuracy validation : {val_acc * 100:.2f} %")
        print(f"  Accuracy test       : {test_acc * 100:.2f} %")

        # Tableau par classe
        print(f"\n{'DÉTAIL PAR CLASSE':^68}")
        print(sep1)
        print(f"  {'Classe':<22} {'Precision':>10} {'Recall':>10} {'F1-score':>10}")
        print(sep1)

        scores_f1 = {}
        supports = {}
        for cls in classes:
            m = rapport[cls]
            scores_f1[cls] = m["f1-score"]
            print(
                f"  {cls:<22} {m['precision']:>10.2f} {m['recall']:>10.2f} "
                f"{m['f1-score']:>10.2f}"
            )
    
        print(sep2)

        disp = ConfusionMatrixDisplay(confusion_matrix=matrix, display_labels=classes)
        disp.plot(cmap="Blues", xticks_rotation=45)
        plt.title("Matrice de confusion - Baseline LBP + SVM")
        plt.tight_layout()
        plt.show()
    
    afficher_et_critiquer_resultats(metrics)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    L'accuracy de validation étant plus élevée que celle de test d'environ 6 points de pourcentage, le modèle fait probablement preuve d'un surapprentissage. Cela peut être dû au fait que la meilleure valeur de C a été sélectionnée en ne prenant en compre que l'accuracy à chaque essai.

    De plus, nous pouvoir voir que certains défauts sont confondus par le modèle, c'est le cas par exemple des "crazing" et des "rolled-in scale", tandis que les défauts de type "scratches" sont très mal détecté. Les métriques montrent que le modèle à plus tendance à attribuer certaines classes comme "crazing" ou "patches", ce qui peut être expliqué par effectivement un surapprentissage de certaine classes comparée à d'autres qui aurait été moins présentent dans les données d'entrainement.

    Appliquer de la data augmentation pourrait nous permettre d'avoir de meilleur résultat pour cette baseline.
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


@app.cell
def _():
    import json
    import matplotlib.pyplot as plt
    from construction_usine.detection.yolo_sam_pipeline import (
        charger_modele_neu,
        dossier_run,
        evaluer_yolo_plus_sam,
        preparer_dataset_yolo,
        visualiser_predictions_image,
    )

    _run_dir = dossier_run("neu_yolov8n")
    _json_path = _run_dir / "bilan_yolo_sam.json"
    bilan_yolo_neu = json.loads(_json_path.read_text(encoding="utf-8")) if _json_path.exists() else None
    return (
        bilan_yolo_neu,
        charger_modele_neu,
        evaluer_yolo_plus_sam,
        plt,
        preparer_dataset_yolo,
        visualiser_predictions_image,
    )


@app.cell(hide_code=True)
def _(bilan_yolo_neu, mo, plt):
    if bilan_yolo_neu is None:
        _contenu_yolo = mo.callout(
            mo.md(
                "Fichier `bilan_yolo_sam.json` introuvable. Lancer d'abord `uv run python -m construction_usine`."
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


@app.cell
def _(mo):
    bouton_yolo_sam = mo.ui.run_button(label="Tester la segmentation fine : YOLO + MobileSAM")
    bouton_yolo_sam
    return (bouton_yolo_sam,)


@app.cell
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


@app.cell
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

    | Critère | Baseline (Histogramme/LBP + SVM) | YOLOv8n (retenu) | YOLOv8n + MobileSAM |
    |---|---|---|---|
    | Sortie du modèle | Classe globale de l'image | Boîtes et classes des défauts | Boîtes, classes et masques de segmentation |
    | Score sur le test | À compléter avec la baseline | mAP@0.5 = 0,716 (mAP@0.5:0.95 = 0,391) | Même détection que YOLOv8n |
    | Temps d'inférence | ~0.04 ms | 0,6 ms d'inférence (1,1 ms total) sur GPU / ~6,4 ms (~155 FPS) sur CPU | 150 à 400 ms / image sur CPU |
    | Poids des fichiers | ~120 Ko | 6,5 Mo (`best.pt`) | + 39 Mo (`mobile_sam.pt`) |
    | Usage retenu | Non retenu (pas de localisation) | Retenu pour la détection temps réel | Utile uniquement pour l'analyse hors-ligne |

    #### Fiche de décision

    - Modèle choisi : on retient **YOLOv8n seul** avec le seuil optimisé sur le coût (`5 * FN + 1 * FP`), ce qui permet de limiter les défauts non détectés.
    - Pourquoi ce choix : contrairement à une classification globale, YOLO localise chaque défaut sur l'image. Il obtient de bons scores sur la validation pour les défauts nets (`patches` : 0,943, `scratches` : 0,862) tout en restant léger (6,5 Mo) et rapide même sans GPU (~155 FPS sur CPU, 0,6 ms d'inférence sur GPU RTX PRO 2000). MobileSAM ajoute trop de latence et fonctionne mal sur les textures floues.
    - Limites et améliorations possibles : les classes `crazing` (AP@0.5 = 0,325 sur la validation) et `rolled-in_scale` (0,426 sur la validation) restent moins bien détectées à cause de leurs contours peu marqués. Ajouter plus d'exemples ou utiliser des techniques adaptées aux classes difficiles (section 4) pourrait améliorer ce point.
    """)
    return


if __name__ == "__main__":
    app.run()
