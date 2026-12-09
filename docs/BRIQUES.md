# Toutes les briques des TD


## TD 1 — Vision avancée et transfer learning

**Pistes pour le projet** (le code du projet est un pipeline, dans `projet/`)

1. Remplacez les histogrammes de couleur, redondants sur des images en niveaux de gris (les trois canaux sont
   identiques : il ne reste qu'un histogramme d'intensité), par un descripteur de
   texture adapté (par exemple LBP, `skimage.feature.local_binary_pattern`). La baseline progresse-t-elle ?
2. NEU est dans la case « peu de données, domaine éloigné » de la grille du cours. Fine-tunez EfficientNet-B0
   en ne dégelant que peu d'étages (0, 1, puis 2), et essayez aussi la piste de CS231n : un classifieur linéaire
   sur des activations plus basses du réseau (par exemple la sortie moyennée de `features[:6]`). Comme dans
   le TD : comparez et réglez sur la validation, face à la baseline, et gardez le test pour la mesure finale.
3. Faites varier le nombre d'images par type (10, 30, 100) et tracez l'accuracy **de validation** des deux approches :
   comment l'écart entre les deux approches évolue-t-il avec le nombre d'images ?
4. Appliquez Grad-CAM aux erreurs : le modèle regarde-t-il bien le défaut ?
5. Remplissez la fiche de décision pour cette brique.

### Pour aller plus loin (si vous avez terminé)

- Remplacez EfficientNet-B0 par DeiT-tiny dans le fine-tuning : le Transformer fait-il mieux avec si peu de données ?
- Ajoutez de l'augmentation de données plus forte (rotations, variations de contraste) et mesurez son effet.

## TD 2 — Détection et segmentation

**Pistes pour le projet** (le code du projet est un pipeline, dans `projet/`)

1. Entraînez YOLO plus longtemps (laissez tourner pendant une pause ou le soir) et suivez le mAP par classe.
   Quels défauts sont les plus difficiles à localiser ? Pourquoi (forme, contraste, contour flou) ?
2. Améliorez la baseline classique (taille du flou, seuil, morphologie : la fermeture) : jusqu'où peut-elle aller ?
3. Choisissez un seuil de confiance et justifiez-le par le coût d'un défaut non détecté sur la ligne.
4. Testez SAM avec les boîtes de YOLO : les masques épousent-ils bien des défauts diffus comme les piqûres ?
5. Remplissez la fiche de décision pour cette brique.

### Pour aller plus loin (si vous avez terminé)

- **Le coût de l'annotation.** Ouvrez [makesense.ai](https://www.makesense.ai) (gratuit, sans compte),
  annotez les casques de 5 images de test en chronométrant, exportez au format YOLO, puis comparez vos boîtes
  aux annotations officielles avec votre fonction `iou`. Le format YOLO donne, par ligne, `classe cx cy w h`,
  le centre et la taille divisés par la taille de l'image : convertissez en `[x1, y1, x2, y2]` en pixels
  avant d'appeler `iou` (`tp.lire_annotations` le fait pour les fichiers du jeu). Combien de temps faudrait-il pour annoter les
  700 images d'entraînement ? Vos boîtes sont-elles d'accord avec celles du jeu ?
- **Faster R-CNN.** Comparez la vitesse de `torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn`
  (pré-entraîné COCO) à celle de YOLOv8n sur la classe personne (classe 1 dans torchvision, où 0 est le fond ;
  classe 0 chez YOLO).

## TD 3 — Séries temporelles

**Pistes pour la partie maintenance du projet** (le code du projet est un pipeline, dans `projet/`).

1. Lequel des deux protocoles donne les meilleurs résultats ? Le protocole A voit pourtant *plus* de
   données normales : comparez les distributions des capteurs entre `anomaly-free` et le début des
   expériences pour expliquer ce que vous observez. Le phénomène en jeu sera repris au TD 6.
2. Refaites la comparaison sur les autres groupes d'expériences (`valve2` et `other`), déjà chargés dans `skab`.
3. Choisissez un seuil d'alerte et justifiez-le par le coût d'une panne de pompe face à celui d'une
   intervention inutile.
4. Quel capteur contribue le plus à l'erreur de reconstruction lors d'une anomalie ? C'est une
   information précieuse pour le technicien qui intervient.
5. Remplissez la fiche de décision pour ce volet : l'autoencodeur vaut-il son coût face à
   l'Isolation Forest ?

### Pour aller plus loin (si vous avez terminé)

- Remplacez l'autoencodeur convolutif par un autoencodeur LSTM (encodeur et décodeur `nn.LSTM`) et comparez.
- Prévision : passez l'horizon de 24 à 96 heures. Le classement des modèles change-t-il ?
- Prévision : donnez aux réseaux les 7 canaux en entrée au lieu de la seule température. Est-ce mieux ?


## TD 4 — Foundation models et IA générative

**Pistes pour la partie défauts rares du projet** (le code du projet est un pipeline, dans `projet/`).

*Piste A*

1. CLIP a été entraîné sur des photos du web, très loin de textures d'acier. Fait-il mieux que la méthode
   classique sur tous les types de défauts ?
2. Remplacez CLIP par **DINOv2** (`tp.charger_dino()`, puis passez les images dans le modèle pour obtenir les
   embeddings). DINO a été entraîné sans texte, sur des images seules : la précision change-t-elle ?
3. Réduisez votre classe rare à 15 images dans l'historique : la retrouve-t-on encore ?

*Piste B*

1. Reprenez vos fonctions `bruiter` et `etape_debruitage` et le `PetitUNet` de `outils/tp_utils.py`.
   Entraînez-le sur les images de votre classe rare, réduites à 32 x 32 (prévoyez 20 à 30 minutes sur CPU).
2. Générez 100 images. Sont-elles réalistes ? Sont-elles variées, ou des copies des 15 images d'origine ?
3. Réentraînez votre classifieur de type de défaut avec et sans ces images, et comparez **sur de vraies images**.
   Comparez aussi à une augmentation classique (rotations, symétries, variations de contraste).
   Un résultat négatif, documenté honnêtement, est un résultat valable.

### Pour aller plus loin (si vous avez terminé)

- **Stable Diffusion.** Si votre machine dispose de 8 Go de mémoire et d'une bonne connexion, installez
  `diffusers` (`uv pip install diffusers` : il restera jusqu'au prochain `uv sync`) et essayez le modèle
  `stabilityai/sd-turbo`, qui génère une image en 1 à 4 étapes. Retrouvez dans
  son code les trois composants du cours : le VAE, l'encodeur de texte CLIP et le U-Net débruiteur.
- **Entraînez votre propre U-Net** sur Fashion-MNIST pendant 5 minutes (`tp.charger_fashion_mnist()`) et
  comparez ses images à celles du modèle fourni : que change la durée d'entraînement ?

