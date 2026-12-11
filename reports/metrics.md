# DefectVision : résultats mesurés

Test officiel MVTec AD. Seuils fixés sur une validation de 15 % des images *good* du train (jamais d'étiquette de test).

## AUROC image / pixel

| Catégorie | AE (MSE) image | AE (MSE) pixel | AE (SSIM + L1) image | AE (SSIM + L1) pixel | PaDiM (ResNet18) image | PaDiM (ResNet18) pixel |
|---|---:|---:|---:|---:|---:|---:|
| screw | 0,667 | 0,962 | 0,634 | 0,956 | 0,778 | 0,978 |
| metal_nut | 0,606 | 0,917 | 0,603 | 0,921 | 0,974 | 0,978 |
| grid | 0,720 | 0,618 | 0,736 | 0,499 | 0,956 | 0,916 |
| carpet | 0,492 | 0,746 | 0,506 | 0,765 | 0,975 | 0,989 |
| **moyenne** | 0,621 | 0,811 | 0,620 | 0,785 | 0,921 | 0,965 |

## Détection au seuil de validation (quantile 99 % des scores good)

| Catégorie | Méthode | Précision | Rappel | F1 | Défauts détectés | Fausses alertes (good) |
|---|---|---:|---:|---:|---:|---:|
| screw | AE (MSE) | 1,00 | 0,13 | 0,22 | 15 / 119 | 0 / 41 |
| screw | AE (SSIM + L1) | 0,67 | 0,08 | 0,15 | 10 / 119 | 5 / 41 |
| screw | PaDiM (ResNet18) | 1,00 | 0,08 | 0,16 | 10 / 119 | 0 / 41 |
| metal_nut | AE (MSE) | 1,00 | 0,18 | 0,31 | 17 / 93 | 0 / 22 |
| metal_nut | AE (SSIM + L1) | 0,93 | 0,28 | 0,43 | 26 / 93 | 2 / 22 |
| metal_nut | PaDiM (ResNet18) | 0,99 | 0,78 | 0,87 | 73 / 93 | 1 / 22 |
| grid | AE (MSE) | 0,00 | 0,00 | 0,00 | 0 / 57 | 0 / 21 |
| grid | AE (SSIM + L1) | 1,00 | 0,02 | 0,03 | 1 / 57 | 0 / 21 |
| grid | PaDiM (ResNet18) | 1,00 | 0,82 | 0,90 | 47 / 57 | 0 / 21 |
| carpet | AE (MSE) | 1,00 | 0,13 | 0,24 | 12 / 89 | 0 / 28 |
| carpet | AE (SSIM + L1) | 0,86 | 0,07 | 0,12 | 6 / 89 | 1 / 28 |
| carpet | PaDiM (ResNet18) | 0,99 | 0,91 | 0,95 | 81 / 89 | 1 / 28 |

## Défauts signalés par type (PaDiM, même seuil)

- **screw** : manipulated_front 3/24, scratch_head 1/24, scratch_neck 5/25, thread_side 0/23, thread_top 1/23 (fausses alertes sur good : 0/41)
- **metal_nut** : bent 20/25, color 18/22, flip 23/23, scratch 12/23 (fausses alertes sur good : 1/22)
- **grid** : bent 11/12, broken 12/12, glue 7/11, metal_contamination 9/11, thread 8/11 (fausses alertes sur good : 0/21)
- **carpet** : color 16/19, cut 17/17, hole 17/17, metal_contamination 15/17, thread 16/19 (fausses alertes sur good : 1/28)

## Données et entraînement

| Catégorie | Train good | Validation good | Test (dont défauts) | Époques AE MSE | Époques AE SSIM |
|---|---:|---:|---:|---:|---:|
| screw | 272 | 48 | 160 (119) | 15 | 10 |
| metal_nut | 187 | 33 | 115 (93) | 12 | 12 |
| grid | 224 | 40 | 78 (57) | 11 | 13 |
| carpet | 238 | 42 | 117 (89) | 15 | 15 |
