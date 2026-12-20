# Projet Deep Learning — Usine 4.0

[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/get-started/locally/)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co/)

[![Python](https://img.shields.io/badge/python-%3E%3D3.11-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/downloads/)
[![uv](https://img.shields.io/badge/uv-package%20manager-DE5FE9?style=flat-square&logo=uv&logoColor=white)](https://docs.astral.sh/uv/getting-started/installation/)
[![marimo](https://img.shields.io/badge/marimo-notebook-1C7362?style=flat-square)](https://marimo.io)
[![pytest](https://img.shields.io/badge/pytest-tests-0A9EDC?style=flat-square&logo=pytest&logoColor=white)](https://docs.pytest.org/)

## Sommaire
<img src="https://upload.wikimedia.org/wikipedia/commons/f/f8/CY_Tech.svg" align="right"
     alt="Logo CY Tech" width="170">

- [Présentation](#présentation) : Présentation du projet et de ses membres
- [Environnement](#environnement) : Prérequis et outils utilisés
- [Lancer le projet](#lancer-le-projet) : Instructions pour lancer le rapport et les pipelines

## Présentation
Projet d'Application Deep Learning de l'année 2026-2027 de CY Tech réalisé par :
- Baptiste LAMBERT
- Jonathan NGO
- Bari-Joris BOICOS
- Tom CONTI

Le projet est présenté sous forme d'un rapport interactif Marimo couvrant la détection de défauts visuels sur pièces industrielles (**NEU-DET**), le déséquilibrage forcé avec data augmentation, et la détection d'anomalies sur séries temporelles de pompes (**SKAB**).

## Environnement

- Python `>= 3.11`
- `uv` (gestionnaire de paquets et d'environnements)
- PyTorch & TorchVision *(GPU recommandé pour réentraîner YOLOv8n, optionnel pour l'évaluation)*
- YOLOv8n & MobileSAM (Ultralytics), OpenCV
- Marimo
- `pytest`
- `huggingface_hub`

**Besoin d'installer `uv` ?** Voir le [guide d'installation officiel](https://docs.astral.sh/uv/getting-started/installation/).

## Lancer le projet
Toutes les commandes ci-dessous s'exécutent depuis la **racine du projet**, sauf mention contraire.

Avant tout, cloner le dépôt et installer les dépendances à partir de `uv.lock` :

```bash
git clone <URL_DU_DEPOT>
cd Construction-Usine
uv sync
```

### Ouvrir le rapport interactif (Marimo)
En mode lecture seule (recommandé pour consulter et tester les cellules sans modifier le code) :

```bash
uv run marimo run notebooks/rapport.py
```

En mode édition :

```bash
uv run marimo edit notebooks/rapport.py
```

> Un export HTML du rapport est également présent dans `notebooks/__marimo__/rapport.html`.