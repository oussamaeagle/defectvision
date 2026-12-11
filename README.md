# DefectVision – détection de défauts de surface sur pièces industrielles

Contrôle qualité visuel **non supervisé** : les modèles n'apprennent que sur des pièces **conformes**, puis détectent et localisent les défauts (rayures, déformations, contaminations, filetage abîmé…) sans jamais avoir vu d'exemple de défaut. Évaluation sur le jeu public **MVTec AD** (Bergmann et al., CVPR 2019), sur 4 catégories : `screw` (vis), `metal_nut` (écrou), `grid` (grille métallique) et `carpet` (texture tissée).

**Stack :** Python, PyTorch (autoencodeurs convolutifs, ResNet18 pré-entraîné via torchvision), scikit-learn (AUROC), matplotlib, Streamlit (démo), pytest. Tout tourne sur **CPU**.

![Cartes d'anomalie sur metal_nut](reports/figures/heatmaps_metal_nut.png)

## Résultats

Test officiel MVTec AD (470 images, dont 358 défectueuses), mesuré par [`run_all.py`](run_all.py). AUROC = probabilité qu'une pièce défectueuse reçoive un score plus élevé qu'une pièce conforme (0,5 = hasard, 1 = parfait).

| Catégorie | AE MSE – image | AE MSE – pixel | AE SSIM+L1 – image | AE SSIM+L1 – pixel | **PaDiM – image** | **PaDiM – pixel** |
|---|---:|---:|---:|---:|---:|---:|
| screw (vis) | 0,667 | 0,962 | 0,634 | 0,956 | **0,778** | **0,978** |
| metal_nut (écrou) | 0,606 | 0,917 | 0,603 | 0,921 | **0,974** | **0,978** |
| grid (grille) | 0,720 | 0,618 | 0,736 | 0,499 | **0,956** | **0,916** |
| carpet (texture) | 0,492 | 0,746 | 0,506 | 0,765 | **0,975** | **0,989** |
| **Moyenne** | 0,621 | 0,811 | 0,620 | 0,785 | **0,921** | **0,965** |

**Décision conforme / défaut** au seuil fixé **sans étiquette de test** (quantile 99 % des scores de pièces conformes de validation), méthode PaDiM :

| Catégorie | Précision | Rappel | F1 | Défauts détectés | Fausses alertes |
|---|---:|---:|---:|---:|---:|
| metal_nut | 0,99 | 0,78 | 0,87 | 73 / 93 | 1 / 22 |
| grid | 1,00 | 0,82 | 0,90 | 47 / 57 | 0 / 21 |
| carpet | 0,99 | 0,91 | 0,95 | 81 / 89 | 1 / 28 |
| screw | 1,00 | 0,08 | 0,16 | 10 / 119 | 0 / 41 |

Détail complet (les trois méthodes, défauts signalés par type, époques réalisées) : [`reports/metrics.md`](reports/metrics.md).

**Lecture :**

- **Les caractéristiques pré-entraînées l'emportent nettement** (AUROC image moyenne 0,92 contre 0,62). Un ResNet18 entraîné sur ImageNet décrit déjà finement textures et formes ; il suffit de modéliser la distribution « normale » de ces descripteurs en chaque position (une gaussienne par position, distance de Mahalanobis), sans aucune descente de gradient : 16 à 33 secondes d'ajustement par catégorie sur CPU.
- **Les autoencodeurs localisent mieux qu'ils ne décident.** Sur `screw`, leur AUROC pixel (0,96) est proche de PaDiM, mais le score image (maximum de la carte) est noyé par l'erreur de reconstruction des pièces saines : bords, reflets, filetage. Le score d'une pièce conforme et celui d'une pièce rayée se recouvrent largement (voir histogrammes).
- **Échec sur les textures fines, pour une raison identifiable.** Sur `grid`, les deux autoencodeurs ne dépassent pas la reconstruction d'une image moyenne floue (perte plate dès la 2e époque, [courbes](reports/figures/training_curves.png)) : un vecteur latent de 128 valeurs ne peut pas encoder un maillage fin dont la phase et l'orientation changent d'une image à l'autre. L'erreur est alors forte partout, défaut ou non (AUROC pixel 0,50 à 0,62). Sur `carpet`, la perte MSE plafonne dès la 3e époque, signe d'une reconstruction lissée du tissage : AUROC image au niveau du hasard (0,49 à 0,51).
- **La vis reste difficile pour tout le monde.** Les vis sont posées dans des orientations quelconques et les défauts sont petits (filetage). L'AUROC image PaDiM chute à 0,78 et, au seuil conservateur à 1 % de fausses alertes, seuls 10 défauts sur 119 sont signalés. Un seuil plus bas rattraperait des défauts au prix de fausses alertes : c'est un choix métier (coût d'un rebut contre coût d'un défaut livré).
- **Perte MSE ou SSIM+L1 : pas de différence significative ici** (0,621 contre 0,620 en moyenne), à budget d'entraînement égal et réduit.

<p float="left">
  <img src="reports/figures/auroc_image.png" width="49%" />
  <img src="reports/figures/score_histograms.png" width="49%" />
</p>

## Démarche

1. **Données** ([`src/download.py`](src/download.py)) : les liens officiels par catégorie (mydrive.ch) ne répondent plus (404) depuis que MVTec impose un formulaire. Le script télécharge fichier par fichier depuis un miroir Hugging Face ([`TheoM55/mvtec_anomaly_detection`](https://huggingface.co/datasets/TheoM55/mvtec_anomaly_detection), révision figée), reconstruit l'arborescence officielle et **vérifie les effectifs officiels** (train/test) de chaque catégorie. 15 % des images conformes du train sont mises de côté en **validation**, jamais vues à l'entraînement : elles servent au suivi de la perte et au choix des seuils.
2. **Autoencodeurs** ([`src/models.py`](src/models.py), [`src/train_ae.py`](src/train_ae.py)) : encodeur convolutif 128×128 → vecteur latent de 128 valeurs → décodeur (sur-échantillonnage + convolutions). Le goulot dense empêche d'apprendre l'identité : le réseau ne sait reconstruire que ce qu'il a vu, donc un défaut est mal reconstruit. Deux variantes : perte **MSE** (carte = erreur quadratique) et perte **SSIM + L1** (carte = 1 − SSIM, plus sensible aux structures qu'aux intensités, approche de Bergmann et al., 2018). Augmentation légère : symétries (sauf `metal_nut`, dont une classe de défaut est justement l'écrou retourné) et ±5 % de luminosité.
3. **Référence à caractéristiques pré-entraînées** ([`src/padim.py`](src/padim.py)) : PaDiM (Defard et al., 2021) avec un ResNet18 ImageNet gelé, couches 1 à 3, 100 dimensions tirées au hasard, une gaussienne par position d'une grille 56×56, accumulée par lots pour tenir dans peu de mémoire.
4. **Cartes et scores** : chaque carte est lissée (filtre gaussien) et ramenée en 224×224 ; le score image est le maximum de la carte. AUROC image (`sklearn`) et AUROC pixel contre les masques de vérité terrain à la même résolution, pour les trois méthodes.
5. **Seuils sans étiquette de test** ([`src/metrics.py`](src/metrics.py)) : seuil image = quantile 99 % des scores des images conformes de validation ; seuil pixel (masque prédit) = quantile 99,5 % des pixels de ces mêmes images. Un test vérifie que permuter les étiquettes de test ne change pas le seuil.

## Lancer le projet

```bash
pip install torch==2.3.0 torchvision==0.18.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python src/download.py     # ~1,2 Go pour les 4 catégories, dans data/mvtec/
python run_all.py          # entraînement des AE, PaDiM, évaluation, figures, reports/metrics.*
pytest -q                  # tests (formes, cartes, normalisation, métriques, seuils, PaDiM)
streamlit run app.py       # démo : déposer une image, obtenir la carte d'anomalie
```

`python run_all.py --skip-train` réévalue à partir des poids présents dans `models/`. Mesuré ici sur un CPU partagé (2 threads) : environ 36 min d'entraînement des 8 autoencodeurs, puis 5 à 8 min pour PaDiM et l'évaluation.

## Structure

```
src/config.py        catégories, hyperparamètres, chemins
src/download.py      téléchargement MVTec AD (miroir HF, effectifs vérifiés)
src/data.py          chargement, découpage train/validation, augmentation
src/models.py        autoencodeur, SSIM, cartes d'anomalie, normalisation
src/train_ae.py      entraînement par catégorie (good uniquement)
src/padim.py         PaDiM (ResNet18 gelé)
src/metrics.py       AUROC image/pixel, seuil sur validation, précision/rappel/F1
src/evaluate.py      évaluation des 3 méthodes sur le test officiel
src/figures.py       figures
run_all.py           pipeline complet
app.py               démo Streamlit
reports/             metrics.json, metrics.md, figures/
tests/               tests pytest
```

Figures : cartes d'anomalie par catégorie ([screw](reports/figures/heatmaps_screw.png), [metal_nut](reports/figures/heatmaps_metal_nut.png), [grid](reports/figures/heatmaps_grid.png), [carpet](reports/figures/heatmaps_carpet.png)), [courbes d'apprentissage](reports/figures/training_curves.png), [histogrammes des scores](reports/figures/score_histograms.png), [AUROC image](reports/figures/auroc_image.png) et [pixel](reports/figures/auroc_pixel.png).

## Limites

- **Calcul limité (CPU partagé, 2 threads)** : autoencodeurs entraînés 10 à 15 époques seulement (budget de 4,5 min par modèle), en 128×128. L'AE SSIM sur `carpet` progressait encore à l'arrêt : ses scores sont un plancher, pas le potentiel de l'approche. Les publications entraînent des centaines d'époques en 256×256 et plus.
- **Basse résolution** : images d'origine en 1024×1024 réduites à 128 (AE) ou 224 (PaDiM). Les petits défauts de filetage de la vis deviennent quelques pixels, ce qui explique en partie le faible rappel sur `screw`.
- **4 catégories sur 15**, une seule graine aléatoire, pas d'intervalle de confiance : avec 22 à 41 images conformes de test par catégorie, une fausse alerte de plus ou de moins change nettement la précision.
- **PaDiM avec ResNet18**, la variante la plus légère : la littérature rapporte de meilleurs scores avec WideResNet50 ou PatchCore, non testés ici.
- **Faiblesses connues des autoencodeurs**, confirmées ici : ils reconstruisent aussi une partie des défauts (sur `carpet`, la tache de couleur n'apparaît pas dans la carte SSIM, voir [la figure](reports/figures/heatmaps_carpet.png)), lissent les textures fines et produisent une erreur forte sur les zones saines à haute fréquence (contours, reflets), ce qui brouille le score image.
- Les seuils sont fixés sur 33 à 48 images de validation : le quantile 99 % est donc proche du maximum observé, un réglage volontairement prudent.

## Source des données

P. Bergmann, M. Fauser, D. Sattlegger, C. Steger, *MVTec AD – A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection*, CVPR 2019. Licence **CC BY-NC-SA 4.0** (usage non commercial) : les images ne sont pas versionnées dans ce dépôt ; les figures de `reports/figures/` en reproduisent des extraits réduits à titre d'illustration des résultats, sous la même licence.

Références de méthode : P. Bergmann et al., *Improving Unsupervised Defect Segmentation by Applying Structural Similarity to Autoencoders*, VISAPP 2019 ; T. Defard et al., *PaDiM: a Patch Distribution Modeling Framework for Anomaly Detection and Localization*, ICPR Workshops 2021.
