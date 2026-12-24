import argparse
import csv
import json
import time
from datetime import datetime
from pathlib import Path
import cv2
import numpy as np
import torch
from patchcore_data import RACINE, charger_config, trouver_contour_piece, isoler_piece
from patchcore import charger_patchcore, inspecter_tableau


def boite_piece(image):
    contour = trouver_contour_piece(image)
    if contour is None:
        return None
    x, y, largeur, hauteur = cv2.boundingRect(contour)
    aire = largeur * hauteur
    if aire < image.shape[0] * image.shape[1] * 0.015:
        return None
    if largeur > image.shape[1] * 0.92 or hauteur > image.shape[0] * 0.92:
        return None
    marge = int(max(largeur, hauteur) * 0.18)
    x1 = max(0, x - marge)
    y1 = max(0, y - marge)
    x2 = min(image.shape[1], x + largeur + marge)
    y2 = min(image.shape[0], y + hauteur + marge)
    cote = max(x2 - x1, y2 - y1)
    centre_x = (x1 + x2) // 2
    centre_y = (y1 + y2) // 2
    x1 = max(0, centre_x - cote // 2)
    y1 = max(0, centre_y - cote // 2)
    x2 = min(image.shape[1], x1 + cote)
    y2 = min(image.shape[0], y1 + cote)
    x1 = max(0, x2 - cote)
    y1 = max(0, y2 - cote)
    return x, y, largeur, hauteur, x1, y1, x2, y2


def est_stable(boite_precedente, boite_actuelle):
    if boite_precedente is None or boite_actuelle is None:
        return False
    x1, y1, l1, h1 = boite_precedente[:4]
    x2, y2, l2, h2 = boite_actuelle[:4]
    return abs(x1 - x2) + abs(y1 - y2) < 12 and abs(l1 - l2) + abs(h1 - h2) < 12


def distance_valide(boite, image):
    rapport = max(boite[2], boite[3]) / min(image.shape[:2])
    if rapport < 0.20:
        return False, "Approchez la piece de la camera"
    if rapport > 0.75:
        return False, "Eloignez la piece de la camera"
    return True, ""


def localiser_defaut(carte):
    valeurs = carte[carte > 0]
    if len(valeurs) == 0:
        return None
    limite = max(float(np.percentile(valeurs, 97)), float(valeurs.max()) * 0.72)
    masque = (carte >= limite).astype(np.uint8) * 255
    noyau = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    masque = cv2.morphologyEx(masque, cv2.MORPH_CLOSE, noyau)
    contours, _ = cv2.findContours(masque, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    return cv2.boundingRect(max(contours, key=cv2.contourArea))


def nom_zone_defaut(zone, taille):
    centre_y = zone[1] + zone[3] / 2
    if centre_y > taille * 0.66:
        return "bas du filetage"
    if centre_y > taille * 0.38:
        return "filetage central"
    return "tete de la vis"


def dessiner_resultat(image, boite, piece, carte, score, seuil, decision):
    affichage = image.copy()
    x, y, largeur, hauteur, x1, y1, x2, y2 = boite
    couleur = (0, 180, 0) if decision == "Conforme" else (0, 0, 255)
    taille_apercu = min(360, image.shape[0] - 150)
    apercu = cv2.resize(isoler_piece(piece), (taille_apercu, taille_apercu))
    carte = cv2.resize(carte, (taille_apercu, taille_apercu))
    valeurs = np.clip(carte / seuil * 255, 0, 255).astype(np.uint8)
    chaleur = cv2.applyColorMap(valeurs, cv2.COLORMAP_JET)
    cv2.rectangle(affichage, (x, y), (x + largeur, y + hauteur), couleur, 3)
    texte = decision + " | score: " + str(round(score, 3)) + " | seuil: " + str(round(seuil, 3))
    cv2.putText(affichage, texte, (20, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.72, couleur, 2, cv2.LINE_AA)
    panneau = cv2.addWeighted(apercu, 0.52, chaleur, 0.48, 0)
    zone = localiser_defaut(carte) if decision == "Non conforme" else None
    if zone is not None:
        zx, zy, zl, zh = zone
        cv2.rectangle(panneau, (zx, zy), (zx + zl, zy + zh), (0, 0, 255), 2)
        cv2.putText(panneau, "Defaut : " + nom_zone_defaut(zone, taille_apercu), (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 255), 2, cv2.LINE_AA)
    else:
        cv2.putText(panneau, "Carte de la piece analysee", (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2, cv2.LINE_AA)
    px = image.shape[1] - taille_apercu - 20
    py = 90
    affichage[py:py + taille_apercu, px:px + taille_apercu] = panneau
    return affichage


parser = argparse.ArgumentParser()
parser.add_argument("--config", default="config_patchcore.json")
parser.add_argument("--camera", default="0")
parser.add_argument("--captures", default="captures_camera")
parser.add_argument("--stabilite", type=int, default=12)
parser.add_argument("--calibrer", action="store_true")
parser.add_argument("--nombre-calibration", type=int, default=10)
parser.add_argument("--verite", choices=["saines", "defectueuses", "inconnue"], default="inconnue")
args = parser.parse_args()

if args.nombre_calibration < 10:
    raise ValueError("--nombre-calibration doit etre au moins 10")

source = int(args.camera) if args.camera.isdigit() else args.camera
config = charger_config(args.config)
torch.set_num_threads(4)
extracteur, memoire, seuil_modele = charger_patchcore(config)
dossier = Path(args.captures)
if not dossier.is_absolute():
    dossier = RACINE / dossier
dossier = dossier / config["categorie"]
dossier.mkdir(parents=True, exist_ok=True)
fichier_seuil = dossier / "seuil_camera.json"
fichier_csv = dossier / "resultats_camera.csv"
seuil = seuil_modele
if fichier_seuil.exists() and not args.calibrer:
    with open(fichier_seuil, encoding="utf-8") as fichier:
        calibration = json.load(fichier)
    if calibration.get("version") == 2:
        seuil = float(calibration["seuil"])
    else:
        print("Ancienne calibration ignoree. Relancez le mode --calibrer apres l'entrainement.")

camera = cv2.VideoCapture(source)
if not camera.isOpened():
    raise RuntimeError("Camera introuvable. Essaie --camera 0, --camera 1 ou --camera 2.")

boite_precedente = None
frames_stables = 0
arme = True
absence = 0
resultat = None
scores_calibration = []
dernier_temps = 0.0
calibration_terminee = False
if not fichier_csv.exists():
    with open(fichier_csv, "w", newline="", encoding="utf-8") as fichier:
        csv.writer(fichier).writerow(["date", "verite", "score", "seuil", "decision", "temps_ms", "capture"])


def sauvegarder_calibration(scores, chemin, config, nombre_demande):
    if len(scores) < nombre_demande:
        print("Calibration non sauvegardee :", len(scores), "/", nombre_demande, "captures saines.")
        return False
    seuil = float(np.percentile(scores, config["percentile_seuil"], method="higher"))
    with open(chemin, "w", encoding="utf-8") as fichier:
        json.dump({"version": 2, "seuil": seuil, "nombre_images": len(scores), "scores": scores}, fichier, indent=4)
    print("Calibration sauvegardee :", chemin)
    print("Nouveau seuil camera :", seuil)
    return True

while True:
    succes, image = camera.read()
    if not succes:
        break
    boite = boite_piece(image)
    affichage = image.copy()

    valide = False
    message_distance = ""
    if boite is not None:
        valide, message_distance = distance_valide(boite, image)

    if boite is None or not valide:
        absence += 1
        frames_stables = 0
        boite_precedente = None
        if absence >= 10:
            arme = True
            resultat = None
        if boite is not None:
            x, y, largeur, hauteur = boite[:4]
            cv2.rectangle(affichage, (x, y), (x + largeur, y + hauteur), (0, 0, 255), 3)
            message = message_distance
            couleur = (0, 0, 255)
        elif args.calibrer and calibration_terminee:
            message = "Calibration terminee. Appuyez sur Q pour sauvegarder le seuil."
            couleur = (0, 180, 255)
        elif args.calibrer:
            message = "Placez un ecrou sain dans l'image"
            couleur = (0, 180, 255)
        else:
            message = "Placez une piece dans l'image"
            couleur = (0, 180, 255)
    else:
        absence = 0
        x, y, largeur, hauteur = boite[:4]
        stable = est_stable(boite_precedente, boite)
        frames_stables = frames_stables + 1 if stable else 0
        boite_precedente = boite
        couleur_boite = (0, 255, 255) if frames_stables < args.stabilite else (0, 180, 0)
        cv2.rectangle(affichage, (x, y), (x + largeur, y + hauteur), couleur_boite, 3)
        if args.calibrer and calibration_terminee:
            message = "Calibration terminee. Appuyez sur Q pour sauvegarder le seuil."
        elif args.calibrer and not arme:
            message = "Capture saine " + str(len(scores_calibration)) + "/" + str(args.nombre_calibration) + " faite. Retirez puis replacez l'ecrou."
        else:
            message = "Stabilisez la piece : " + str(frames_stables) + "/" + str(args.stabilite)
        couleur = couleur_boite

        if arme and not calibration_terminee and frames_stables >= args.stabilite and time.time() - dernier_temps > 1:
            x1, y1, x2, y2 = boite[4:]
            piece = image[y1:y2, x1:x2].copy()
            debut_inspection = time.perf_counter()
            score, carte = inspecter_tableau(piece, extracteur, memoire, config)
            temps_inspection = 1000 * (time.perf_counter() - debut_inspection)
            dernier_temps = time.time()
            if args.calibrer:
                scores_calibration.append(score)
                if len(scores_calibration) >= args.nombre_calibration:
                    calibration_terminee = True
                    message = "Calibration terminee. Appuyez sur Q pour sauvegarder le seuil."
                else:
                    message = "Capture saine " + str(len(scores_calibration)) + "/" + str(args.nombre_calibration) + " faite. Retirez puis replacez l'ecrou."
                couleur = (255, 180, 0)
                arme = False
            else:
                decision = "Non conforme" if score > seuil else "Conforme"
                resultat = dessiner_resultat(image, boite, piece, carte, score, seuil, decision)
                instant = datetime.now().strftime("%Y%m%d_%H%M%S")
                cv2.imwrite(str(dossier / ("capture_" + instant + ".png")), piece)
                cv2.imwrite(str(dossier / ("resultat_" + instant + ".png")), resultat)
                with open(fichier_csv, "a", newline="", encoding="utf-8") as fichier:
                    csv.writer(fichier).writerow([instant, args.verite, score, seuil, decision, temps_inspection, "capture_" + instant + ".png"])
                print(decision, "score:", round(score, 3), "capture:", instant)
                arme = False

    if resultat is not None:
        affichage = resultat.copy()
        message = "Resultat sauvegarde. Retirez la piece pour le test suivant."
        couleur = (255, 255, 255)

    titre = "MODE CALIBRATION : ECROU SAIN SEULEMENT" if args.calibrer else "MODE INSPECTION AUTOMATIQUE"
    couleur_titre = (255, 180, 0) if args.calibrer else (255, 255, 255)
    cv2.putText(affichage, titre, (20, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.64, couleur_titre, 2, cv2.LINE_AA)
    cv2.rectangle(affichage, (12, 76), (image.shape[1] - 12, 122), (25, 25, 25), cv2.FILLED)
    cv2.putText(affichage, message, (24, 108), cv2.FONT_HERSHEY_SIMPLEX, 0.58, couleur, 2, cv2.LINE_AA)
    cv2.putText(affichage, "Q: quitter", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imshow("Inspection automatique - " + config["categorie"], affichage)
    touche = cv2.waitKey(1) & 0xFF
    if touche in (ord("q"), ord("Q")):
        if args.calibrer:
            sauvegarder_calibration(scores_calibration, fichier_seuil, config, args.nombre_calibration)
        break

camera.release()
cv2.destroyAllWindows()

if args.calibrer:
    if not fichier_seuil.exists():
        sauvegarder_calibration(scores_calibration, fichier_seuil, config, args.nombre_calibration)
