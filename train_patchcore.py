import argparse
import json
import torch
import numpy as np
from patchcore_data import RACINE, charger_config, separer_images, preparer_image, chemin_modele
from patchcore import Extracteur, construire_memoire, inspecter

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config_patchcore.json")
    args = parser.parse_args()
    config = charger_config(args.config)
    torch.manual_seed(config["seed"])
    torch.set_num_threads(4)
    train, validation = separer_images(config)
    print("Apprentissage sain :", len(train), "Validation saine :", len(validation), flush=True)
    extracteur = Extracteur()
    tous_vecteurs = []
    taille_lot = config["taille_lot"]
    with torch.inference_mode():
        for debut in range(0, len(train), taille_lot):
            chemins = train[debut:debut + taille_lot]
            lot = torch.stack([preparer_image(chemin, config) for chemin in chemins])
            vecteurs, hauteur, largeur = extracteur(lot)
            tous_vecteurs.append(vecteurs)
            if debut % (4 * taille_lot) == 0:
                print("Images apprises :", min(debut + taille_lot, len(train)), "/", len(train), flush=True)
    tous_vecteurs = torch.cat(tous_vecteurs)
    print("Vecteurs sains :", len(tous_vecteurs), "Construction du coreset...", flush=True)
    memoire = construire_memoire(tous_vecteurs, config)
    del tous_vecteurs
    scores_validation = []
    for chemin in validation:
        score, carte = inspecter(chemin, extracteur, memoire, config)
        scores_validation.append(score)
    seuil = float(np.percentile(scores_validation, config["percentile_seuil"], method="higher"))
    alertes = sum(score > seuil for score in scores_validation)
    sauvegarde = {
        "config": config, "extracteur": extracteur.state_dict(), "memoire": memoire,
        "seuil": seuil, "train": [str(p.relative_to(RACINE)) if p.is_relative_to(RACINE) else str(p) for p in train],
        "validation": [str(p.relative_to(RACINE)) if p.is_relative_to(RACINE) else str(p) for p in validation],
        "scores_validation": scores_validation
    }
    chemin_modele(config).parent.mkdir(parents=True, exist_ok=True)
    torch.save(sauvegarde, chemin_modele(config))
    bilan = {
        "config": config, "methode": "PatchCore simplifie ResNet18, agregation locale, coreset projete sur candidats tires au hasard, score max sans reponderation",
        "nombre_train": len(train), "nombre_validation": len(validation),
        "taille_memoire": len(memoire), "dimension_vecteur": memoire.shape[1],
        "seuil": seuil, "scores_validation": scores_validation,
        "fausses_alertes_validation": alertes,
        "train": sauvegarde["train"], "validation": sauvegarde["validation"]
    }
    dossier_sortie = RACINE / "results" / ("patchcore_" + config["categorie"])
    dossier_sortie.mkdir(parents=True, exist_ok=True)
    with open(dossier_sortie / "apprentissage.json", "w", encoding="utf-8") as fichier:
        json.dump(bilan, fichier, indent=4)
    print("Memoire :", len(memoire), "Seuil :", seuil, flush=True)
    print("Fausses alertes validation :", alertes, "/", len(validation), flush=True)
    print("Modele sauvegarde :", chemin_modele(config), flush=True)
