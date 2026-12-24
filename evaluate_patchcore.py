import argparse
import csv
import json
import time
from pathlib import Path
import cv2
import numpy as np
import torch
from metrics import calculer_auroc
from preprocessing import pretraiter
from patchcore_data import RACINE, charger_config, dossier_donnees, separer_images, images_test
from patchcore import charger_patchcore, inspecter


def images_evaluation(config):
    dossier = dossier_donnees(config)
    mvtec = sorted((dossier / "test").glob("*/*"))
    if mvtec:
        return mvtec, True
    reel = [(p, 0) for p in images_test(config, False)]
    reel += [(p, 1) for p in images_test(config, True)]
    return [p for p, _ in sorted(reel, key=lambda x: str(x[0]))], False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config_patchcore.json")
    args = parser.parse_args()
    config = charger_config(args.config)
    torch.set_num_threads(4)
    extracteur, memoire, seuil_patchcore = charger_patchcore(config)
    train, validation = separer_images(config)
    reference = np.mean([pretraiter(cv2.imread(str(p))) for p in train], axis=0).astype(np.uint8)
    scores_validation = [float(cv2.absdiff(pretraiter(cv2.imread(str(p))), reference).mean()) for p in validation]
    seuil_classique = float(np.percentile(scores_validation, config["percentile_seuil"], method="higher"))
    fichiers_test, est_mvtec = images_evaluation(config)
    if not fichiers_test:
        raise ValueError("Aucune image de test trouvee")
    methodes = {}
    for nom, seuil in [("classique", seuil_classique), ("patchcore", seuil_patchcore)]:
        methodes[nom] = {"seuil": seuil, "scores": [], "temps": [], "lignes": [], "VN": 0, "FP": 0, "VP": 0, "FN": 0, "cartes": []}
    labels_image = []
    labels_pixel = []
    cartes_pixel = {"classique": [], "patchcore": []}
    for numero, chemin in enumerate(fichiers_test, 1):
        reel = int(chemin.parent.name != "good") if est_mvtec else int(chemin.parent.name == "test_defectueuses")
        labels_image.append(reel)
        masque = None
        if est_mvtec and reel:
            chemin_masque = dossier_donnees(config) / "ground_truth" / chemin.parent.name / (chemin.stem + "_mask.png")
            masque = cv2.imread(str(chemin_masque), cv2.IMREAD_GRAYSCALE)
            if masque is None:
                raise ValueError("Masque manquant : " + str(chemin_masque))
            masque = (cv2.resize(masque, (256, 256), interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8)
        elif est_mvtec:
            masque = np.zeros((256, 256), dtype=np.uint8)
        elif reel:
            chemin_masque = dossier_donnees(config) / "ground_truth" / chemin.parent.name / (chemin.stem + "_mask.png")
            masque = cv2.imread(str(chemin_masque), cv2.IMREAD_GRAYSCALE)
            if masque is not None:
                masque = (cv2.resize(masque, (256, 256), interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8)
        else:
            masque = np.zeros((256, 256), dtype=np.uint8)
        debut = time.perf_counter()
        image = cv2.imread(str(chemin))
        classique_image = pretraiter(image)
        carte_classique = cv2.absdiff(classique_image, reference)
        score_classique = float(carte_classique.mean())
        temps_classique = 1000 * (time.perf_counter() - debut)
        debut = time.perf_counter()
        score_patchcore, carte_patchcore = inspecter(chemin, extracteur, memoire, config)
        temps_patchcore = 1000 * (time.perf_counter() - debut)
        valeurs = [("classique", score_classique, int(score_classique > seuil_classique), temps_classique), ("patchcore", score_patchcore, int(score_patchcore > seuil_patchcore), temps_patchcore)]
        for nom, score, prediction, duree in valeurs:
            m = methodes[nom]
            if reel == 0 and prediction == 0:
                m["VN"] += 1
            elif reel == 0 and prediction == 1:
                m["FP"] += 1
            elif reel == 1 and prediction == 1:
                m["VP"] += 1
            else:
                m["FN"] += 1
            m["scores"].append(score)
            m["temps"].append(duree)
            m["lignes"].append([str(chemin), reel, score, m["seuil"], prediction, duree])
        if masque is not None:
            labels_pixel.append(masque.ravel())
            cartes_pixel["classique"].append(cv2.resize(carte_classique, (256, 256)).ravel())
            cartes_pixel["patchcore"].append(carte_patchcore.ravel())
        if numero % 25 == 0 or numero == len(fichiers_test):
            print("Images evaluees :", numero, "/", len(fichiers_test), flush=True)
    dossier_sortie = RACINE / "results" / ("patchcore_" + config["categorie"])
    dossier_sortie.mkdir(parents=True, exist_ok=True)
    bilan = {"categorie": config["categorie"], "nombre_test": len(fichiers_test), "base": "MVTec" if est_mvtec else "pieces_reelles", "methodes": {}}
    for nom, m in methodes.items():
        mesures = {"seuil": m["seuil"], "VN": m["VN"], "FP": m["FP"], "VP": m["VP"], "FN": m["FN"], "auroc_image": calculer_auroc(labels_image, m["scores"]), "temps_moyen_ms": float(np.mean(m["temps"])), "temps_median_ms": float(np.median(m["temps"]))}
        if labels_pixel:
            mesures["auroc_pixel"] = calculer_auroc(np.concatenate(labels_pixel), np.concatenate(cartes_pixel[nom]))
        else:
            mesures["auroc_pixel"] = None
        bilan["methodes"][nom] = mesures
        with open(dossier_sortie / (nom + "_images.csv"), "w", newline="", encoding="utf-8") as fichier:
            writer = csv.writer(fichier)
            writer.writerow(["image", "reel_defaut", "score", "seuil", "prediction_defaut", "temps_ms"])
            writer.writerows(m["lignes"])
        print(nom, json.dumps(mesures), flush=True)
    with open(dossier_sortie / "comparaison.json", "w", encoding="utf-8") as fichier:
        json.dump(bilan, fichier, indent=4)


if __name__ == "__main__":
    main()
