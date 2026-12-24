import argparse
import json
from pathlib import Path
import cv2
import torch
import matplotlib.pyplot as plt
from patchcore_data import RACINE, charger_config
from patchcore import charger_patchcore, inspecter

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config_patchcore.json")
    parser.add_argument("--image", required=True)
    parser.add_argument("--sans-affichage", action="store_true")
    args = parser.parse_args()
    config = charger_config(args.config)
    torch.set_num_threads(4)
    extracteur, memoire, seuil = charger_patchcore(config)
    score, carte = inspecter(args.image, extracteur, memoire, config)
    decision = "Non conforme" if score > seuil else "Conforme"
    image = cv2.imread(args.image)
    image = cv2.cvtColor(cv2.resize(image, (config["taille_image"], config["taille_image"])), cv2.COLOR_BGR2RGB)
    fig, ax = plt.subplots(1, 2, figsize=(10, 5))
    ax[0].imshow(image)
    ax[0].set_title(decision + " | score=" + str(round(score, 3)))
    ax[1].imshow(image)
    heatmap = ax[1].imshow(carte, cmap="jet", alpha=0.55, vmin=0, vmax=seuil)
    ax[1].set_title("Carte de distances | echelle fixe au seuil image")
    fig.colorbar(heatmap, ax=ax[1], fraction=0.046)
    for a in ax:
        a.axis("off")
    plt.tight_layout()
    dossier = RACINE / "results" / ("patchcore_" + config["categorie"])
    dossier.mkdir(parents=True, exist_ok=True)
    chemin = Path(args.image)
    nom = chemin.parent.name + "_" + chemin.stem
    plt.savefig(dossier / ("inspection_" + nom + ".png"), dpi=150)
    with open(dossier / ("inspection_" + nom + ".json"), "w", encoding="utf-8") as fichier:
        json.dump({"image": str(chemin), "score": score, "seuil": seuil, "decision": decision}, fichier, indent=4)
    print("Score :", score, "Seuil :", seuil, "Decision :", decision)
    if not args.sans_affichage:
        plt.show()
    plt.close()
