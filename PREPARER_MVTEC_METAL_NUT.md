# Préparation de MVTec AD – metal_nut

Le téléchargement doit être effectué depuis la page officielle :

https://www.mvtec.com/research-teaching/datasets/mvtec-ad

Après téléchargement et extraction, ne conserver que le dossier `metal_nut` dans :

```text
data/mvtec_ad/metal_nut/
├── train/good/
├── test/good/
├── test/<type_defaut>/
└── ground_truth/<type_defaut>/
```

Ne pas ajouter `screw` ni les autres catégories. Les masques officiels doivent garder leur organisation et leur nom d'origine.

## Entraînement

```powershell
.\.venv314\Scripts\python.exe train_patchcore.py --config config_mvtec_metal_nut.json
```

Le script utilise uniquement `train/good`. Une partie de ces images est conservée pour fixer le seuil de validation ; aucune image défectueuse ne construit la mémoire saine.

## Évaluation

```powershell
.\.venv314\Scripts\python.exe evaluate_patchcore.py --config config_mvtec_metal_nut.json
```

Les résultats seront écrits dans :

```text
results/patchcore_metal_nut/
```

Le modèle sera enregistré dans `models/patchcore_metal_nut.pth`.

Cette expérimentation est un benchmark hors ligne. Elle ne modifie pas l'application caméra du boulon de roue.
