import marimo

__generated_with = "0.25.2"
app = marimo.App()


@app.cell
def _():
    import marimo as mo
    import logging
    from construction_usine.tools.config import ConfigController, ROOT
    import construction_usine.data_loader.analysis as analysis
    from construction_usine.data_loader.data_controller import load_neu_dataset
    import construction_usine.tools.environment as environment


    logging.basicConfig(level=logging.INFO,
                            format="%(asctime)s | %(levelname)s | %(filename)s | %(message)s",
                            datefmt="%H:%M:%S")

    LOGGER = logging.getLogger("Marimo")

    config = ConfigController.get_config(ROOT / "configs" / "default.yaml").cfg
    return analysis, environment, load_neu_dataset, mo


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
def _(environment, mo):
    DEVICE = environment.get_device()
    info = f"Threads CPU : {environment.get_threads()}" if DEVICE == "cpu" else "Le projet tourne sur GPU"

    mo.vstack([mo.md("## Vérification de l'installation"),
                   mo.callout(mo.md(f"- Matériel utilisé : **{DEVICE}**\n- {info}"), kind="info")])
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
def _(analysis, first_button, load_neu_dataset):
    loaders, classes = None, None

    if first_button.value:
        loaders, classes = load_neu_dataset()
        analysis.plot_neudet_samples_with_boxes(loaders["train"])
    return classes, loaders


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
    {
        "Forme des tenseurs d'images": images[0].shape, 
        "Clés du dictionnaire des labels": labels[0].keys()}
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
        report_class_balance(count_classes(
        splits_from_loaders(loaders)), classes)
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
    from pathlib import Path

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


if __name__ == "__main__":
    app.run()
