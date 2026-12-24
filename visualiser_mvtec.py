import argparse
from pathlib import Path
import cv2
import numpy as np
from patchcore_data import charger_config, dossier_donnees
from patchcore import charger_patchcore, inspecter

parser = argparse.ArgumentParser()
parser.add_argument("--config", default="config_mvtec_metal_nut.json")
parser.add_argument("--image", default=None)
args = parser.parse_args()
config = charger_config(args.config)
dossier = dossier_donnees(config)
chemin = Path(args.image) if args.image else next(p for p in sorted((dossier / "test").glob("*/*.png")) if p.parent.name != "good")
extracteur, memoire, seuil = charger_patchcore(config)
score, carte = inspecter(chemin, extracteur, memoire, config)
image = cv2.imread(str(chemin))
image = cv2.resize(image, (256, 256))
heat = cv2.applyColorMap(cv2.normalize(carte, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8), cv2.COLORMAP_JET)
overlay = cv2.addWeighted(image, 0.55, heat, 0.45, 0)
mask_path = dossier / "ground_truth" / chemin.parent.name / (chemin.stem + "_mask.png")
mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
if mask is None:
    raise FileNotFoundError("Masque officiel absent : " + str(mask_path))
mask = cv2.resize(mask, (256, 256), interpolation=cv2.INTER_NEAREST)
mask_rgb = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
canvas = np.hstack((image, heat, mask_rgb, overlay))
sortie = Path("results") / "patchcore_metal_nut" / "visualisations"
sortie.mkdir(parents=True, exist_ok=True)
destination = sortie / (chemin.stem + "_visualisation.png")
cv2.imwrite(str(destination), canvas)
print("Image :", chemin)
print("Score :", score, "Seuil :", seuil)
print("Sortie :", destination)
