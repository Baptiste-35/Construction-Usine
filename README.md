<<<<<<< HEAD
# Projet Usine 4.0 : Groupe 4
=======
# Projet Usine 4.0 : groupe 42
>>>>>>> 55bdaac77eb85426fd4e341cb84e5b43f129d286

[![Python](https://img.shields.io/badge/python-%3E%3D3.11-blue.svg)](https://www.python.org/)
[![Package Manager](https://img.shields.io/badge/package%20manager-uv-blueviolet.svg)](https://docs.astral.sh/uv/)

Modèle de classification de pièces d'usine défectueuses

## Table des matières

- [Aperçu](#aperçu)
- [Prérequis](#prérequis)
- [Installation](#installation)
- [Utilisation](#utilisation)
- [Tests](#tests)
- [Structure du projet](#structure-du-projet)
- [Travail en groupe & Contribution](#travail-en-groupe--contribution)
- [Licence](#licence)

## Aperçu

Ce projet est développé en groupe dans un cadre académique. Il s'appuie sur l'écosystème Python pour le traitement de données, la visualisation, l'expérimentation interactive et l'apprentissage automatique / vision par ordinateur.

Principales bibliothèques utilisées :
- **Calcul scientifique & données** : `numpy`, `pandas`, `pillow`
- **Deep Learning / Vision** : `torch`, `torchvision`
- **Visualisation & notebooks** : `matplotlib`, `jupyter`, `marimo`
- **Tests** : `pytest`

## Prérequis

- **Python** : version `>= 3.11`
- **uv** : gestionnaire de paquets et d'environnements Python ([installation de uv](https://docs.astral.sh/uv/getting-started/installation/))

## Installation

1. Cloner le dépôt :
   ```bash
   git clone <URL_DU_DEPOT>
   cd construction-usine
   ```

2. Installer les dépendances et créer l'environnement virtuel à partir de `uv.lock` :
   ```bash
   uv sync
   ```

Pour exécuter une commande dans l'environnement géré par `uv`, utilisez `uv run <commande>` (ou activez `.venv` manuellement).

## Utilisation

### Notebooks Jupyter
```bash
uv run jupyter lab
```
*(ou `uv run jupyter notebook` selon vos habitudes)*

### Notebooks réactifs Marimo
```bash
uv run marimo edit <chemin_vers_notebook.py>
```

### Scripts Python
```bash
uv run python <chemin_vers_script.py>
```

## Tests

Lancer la suite de tests avec `pytest` :
```bash
uv run pytest
```

## Structure du projet

À adapter selon l'organisation réelle de votre dépôt :

```text
construction-usine/
├── data/              # Jeux de données (bruts ou traités, si applicable)
├── notebooks/         # Notebooks Jupyter et/ou Marimo d'exploration et d'analyse
├── src/               # Code source principal du projet
│   └── construction_usine/
├── tests/             # Tests unitaires et d'intégration (pytest)
├── pyproject.toml     # Configuration du projet et dépendances déclarées
├── uv.lock            # Versions verrouillées des dépendances
└── README.md
```

## Travail en groupe & Contribution

1. Récupérer les dernières mises à jour avant de commencer :
   ```bash
   git pull origin main
   uv sync
   ```
2. Créer une branche dédiée pour vos modifications :
   ```bash
   git checkout -b feat/nom-de-la-fonctionnalite
   ```
3. Si vous ajoutez ou mettez à jour des dépendances, mettez à jour `pyproject.toml` et `uv.lock` via `uv` (ex. `uv add <paquet>`) et commitez les deux fichiers ensemble.
4. Vérifier que les tests passent (`uv run pytest`) avant d'ouvrir une Pull Request / Merge Request.

## Licence

Projet académique — MIT License