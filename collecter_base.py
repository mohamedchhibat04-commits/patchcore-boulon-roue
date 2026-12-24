import argparse
from pathlib import Path
import cv2
from patchcore_data import RACINE, trouver_contour_piece


def boite_piece(image):
    contour = trouver_contour_piece(image)
    if contour is None:
        return None
    x, y, largeur, hauteur = cv2.boundingRect(contour)
    if largeur * hauteur < image.shape[0] * image.shape[1] * 0.015:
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


def stable(ancienne, nouvelle):
    if ancienne is None or nouvelle is None:
        return False
    return abs(ancienne[0] - nouvelle[0]) + abs(ancienne[1] - nouvelle[1]) < 12 and abs(ancienne[2] - nouvelle[2]) + abs(ancienne[3] - nouvelle[3]) < 12


def distance_valide(boite, image):
    rapport = max(boite[2], boite[3]) / min(image.shape[:2])
    if rapport < 0.20:
        return False, "Approchez la piece de la camera"
    if rapport > 0.75:
        return False, "Eloignez la piece de la camera"
    return True, ""


parser = argparse.ArgumentParser()
parser.add_argument("--camera", default="3")
parser.add_argument("--classe", choices=["saines", "test_saines", "test_defectueuses"], required=True)
parser.add_argument("--nombre", type=int, required=True)
args = parser.parse_args()

if args.nombre < 1:
    raise ValueError("--nombre doit etre positif")

source = int(args.camera) if args.camera.isdigit() else args.camera
dossier = RACINE / "data" / "pieces_reelles" / "ecrou_roue_banc" / args.classe
dossier.mkdir(parents=True, exist_ok=True)
compteur = len(list(dossier.glob("*.png")))
camera = cv2.VideoCapture(source)
if not camera.isOpened():
    raise RuntimeError("Camera introuvable. Verifiez le numero de Camo.")

ancienne = None
stabilite = 0
arme = True
absence = 0

while compteur < args.nombre:
    succes, image = camera.read()
    if not succes:
        break
    boite = boite_piece(image)
    affichage = image.copy()
    titre = "COLLECTE " + args.classe.upper() + " : " + str(compteur) + "/" + str(args.nombre)
    cv2.putText(affichage, titre, (20, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 180, 0), 2, cv2.LINE_AA)

    valide = False
    message_distance = ""
    if boite is not None:
        valide, message_distance = distance_valide(boite, image)

    if boite is None or not valide:
        absence += 1
        stabilite = 0
        ancienne = None
        if absence >= 10:
            arme = True
        if boite is None:
            message = "Placez la piece au centre"
            couleur = (0, 180, 255)
        else:
            x, y, largeur, hauteur = boite[:4]
            cv2.rectangle(affichage, (x, y), (x + largeur, y + hauteur), (0, 0, 255), 3)
            message = message_distance
            couleur = (0, 0, 255)
    else:
        absence = 0
        x, y, largeur, hauteur, x1, y1, x2, y2 = boite
        stabilite = stabilite + 1 if stable(ancienne, boite) else 0
        ancienne = boite
        couleur = (0, 180, 0) if stabilite >= 12 else (0, 255, 255)
        cv2.rectangle(affichage, (x, y), (x + largeur, y + hauteur), couleur, 3)
        if not arme:
            message = "Image sauvegardee. Retirez puis replacez la piece."
        else:
            message = "Ne bougez pas la piece : " + str(stabilite) + "/12"
        if arme and stabilite >= 12:
            piece = image[y1:y2, x1:x2].copy()
            compteur += 1
            nom = args.classe.rstrip("s") + "_" + str(compteur).zfill(3) + ".png"
            cv2.imwrite(str(dossier / nom), piece)
            print("Image", compteur, "/", args.nombre, "sauvegardee :", nom)
            arme = False
            message = "Image " + str(compteur) + "/" + str(args.nombre) + " sauvegardee. Retirez puis replacez la piece."
            couleur = (0, 180, 0)

    cv2.rectangle(affichage, (12, 62), (image.shape[1] - 12, 108), (25, 25, 25), cv2.FILLED)
    cv2.putText(affichage, message, (24, 94), cv2.FONT_HERSHEY_SIMPLEX, 0.58, couleur, 2, cv2.LINE_AA)
    cv2.putText(affichage, "Q: quitter", (20, image.shape[0] - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imshow("Collecte base ecrou roue", affichage)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()
print("Collection terminee :", compteur, "/", args.nombre, "images dans", dossier)
