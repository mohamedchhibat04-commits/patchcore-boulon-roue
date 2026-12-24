# Détection des défauts visuels d'un boulon de roue

Projet de détection automatique des anomalies de surface sur un boulon de roue automobile. Le système utilise une caméra de téléphone reliée au PC par Camo, un prétraitement OpenCV et la méthode PatchCore.

## Objectif

Le programme apprend l'apparence normale du boulon à partir d'images saines. Pour une nouvelle image, il calcule un score d'anomalie et affiche :

```text
score <= seuil : conforme
score > seuil  : non conforme
```

Une carte de chaleur indique la zone qui ressemble le moins aux surfaces apprises. Une poussière ou une graisse sur le filetage peut donc être signalée comme anomalie visuelle, même si la pièce reste mécaniquement utilisable.

## Technologies

- Python 3.10 ou plus récent
- OpenCV : caméra, recadrage et traitement d'image
- NumPy : calculs numériques
- PyTorch et Torchvision : extracteur ResNet18 utilisé par PatchCore
- Matplotlib : affichage des résultats
- Camo : liaison entre la caméra du téléphone et le PC

## Installation

```powershell
python -m pip install -r requirements_patchcore.txt
```

Le modèle déjà entraîné est placé dans `models/`. Pour une nouvelle base, modifier `config_patchcore.json`, organiser les images, puis relancer l'entraînement.

## Organisation des images

Les images ne sont pas incluses dans ce dépôt. Pour utiliser une nouvelle base, créer :

```text
data/pieces_reelles/ecrou_roue_banc/
├── saines/
├── test_saines/
└── test_defectueuses/
```

Les images de `saines/` servent à l'apprentissage. Les deux autres dossiers servent au test.

## Fichiers principaux

- `config_patchcore.json` : chemins et paramètres.
- `preprocessing.py` : redimensionnement, niveaux de gris, filtrage et contraste.
- `patchcore_data.py` : lecture et préparation des images.
- `patchcore.py` : caractéristiques, mémoire saine, score et carte d'anomalie.
- `train_patchcore.py` : apprentissage sain et calcul du seuil.
- `inspect_patchcore.py` : inspection d'une image fixe.
- `collecter_base.py` : collecte avec caméra et recadrage automatique.
- `camera_patchcore.py` : inspection temps réel, cadre, décision et sauvegarde.
- `metrics.py` : métriques d'évaluation.
- `evaluate_patchcore.py` : comparaison avec la méthode classique.

## Exécution

### Entraînement

```powershell
python train_patchcore.py
```

Le programme utilise uniquement les images saines, construit une mémoire de caractéristiques et sauvegarde le modèle dans `models/`.

### Image fixe

```powershell
python inspect_patchcore.py --image chemin/vers/image.png
```

### Collecte avec le téléphone

Après avoir lancé Camo et identifié l'indice de la caméra :

```powershell
python collecter_base.py --camera 3 --classe saines --nombre 100
python collecter_base.py --camera 3 --classe test_saines --nombre 20
python collecter_base.py --camera 3 --classe test_defectueuses --nombre 30
```

### Inspection temps réel

Calibration avec des pièces saines :

```powershell
python camera_patchcore.py --config config_patchcore.json --camera 3 --calibrer --nombre-calibration 20
```

Inspection normale :

```powershell
python camera_patchcore.py --config config_patchcore.json --camera 3
```

La touche `Q` quitte la fenêtre. Les résultats sont sauvegardés dans `captures_camera/` dans l'environnement de travail.

### Évaluation quantitative

```powershell
python evaluate_patchcore.py --config config_patchcore.json
```

L'évaluation produit la matrice de confusion, l'AUROC image, l'AUROC pixel, l'IoU et le temps moyen. Le seuil pixel est calculé sur les images saines de validation, puis l'IoU est mesuré sur les images défectueuses annotées.

## Résultats de référence

Le modèle a été entraîné sur 80 images saines, puis testé sur 20 images saines et 29 images défectueuses. PatchCore a obtenu un AUROC image de 0,943, un AUROC pixel de 0,832, un IoU moyen de 0,122, 20 vrais négatifs sur 20 images saines, 11 vrais positifs sur 29 images défectueuses et un temps moyen d'environ 82 ms par image. La méthode classique a obtenu un AUROC image de 0,450, un AUROC pixel de 0,762, un IoU moyen de 0,051 et un temps moyen d'environ 12 ms.

Une validation complémentaire hors ligne sur la catégorie `metal_nut` de MVTec AD a obtenu un AUROC image de 0,980, un AUROC pixel de 0,976 et un IoU moyen de 0,484 avec PatchCore.

Ces chiffres concernent des images et non un nombre équivalent de boulons physiques. Les essais caméra représentent 16 observations de deux pièces.

## Limites

- Le nombre de pièces physiques testées reste limité.
- L'éclairage, la distance et l'orientation doivent rester stables.
- Une poussière ou une graisse peut être considérée comme anomalie visuelle.
- L'AUROC pixel et l'IoU nécessitent des masques annotés.
- Le système détecte une anomalie d'image ; il ne remplace pas une inspection mécanique.
