import json
import random
from pathlib import Path
import cv2
import torch

RACINE = Path(__file__).resolve().parent

def charger_config(chemin="config_patchcore.json"):
    with open(chemin, encoding="utf-8") as fichier:
        config = json.load(fichier)
    if not 0 < config["part_validation"] < 1:
        raise ValueError("part_validation doit etre entre 0 et 1")
    if Path(config["categorie"]).name != config["categorie"]:
        raise ValueError("Categorie invalide")
    return config

def dossier_donnees(config):
    chemin = Path(config["data_dir"])
    if not chemin.is_absolute():
        chemin = RACINE / chemin
    return chemin / config["categorie"]

def separer_images(config):
    dossier = dossier_donnees(config)
    dossier_sain = dossier / "train" / "good"
    # Jeu personnel simple : les images saines et defectueuses restent separees.
    # PatchCore apprend uniquement les caracteristiques des pieces saines.
    if not dossier_sain.exists():
        dossier_sain = dossier / "saines"
    if (dossier / "test_saines").exists():
        reservees = {p.name.lower() for p in (dossier / "test_saines").iterdir() if p.is_file()}
    else:
        reservees = set()
    fichiers = sorted(p for p in dossier_sain.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    fichiers = [p for p in fichiers if p.name.lower() not in reservees]
    if len(fichiers) < 10:
        raise ValueError("Il faut au moins 10 images saines dans train/good ou saines")
    hasard = random.Random(config["seed"])
    hasard.shuffle(fichiers)
    nombre_train = int(len(fichiers) * (1 - config["part_validation"]))
    return fichiers[:nombre_train], fichiers[nombre_train:]

def images_test(config, defectueuses=False):
    dossier = dossier_donnees(config) / ("test_defectueuses" if defectueuses else "test_saines")
    if not dossier.exists():
        return []
    return sorted(p for p in dossier.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))

def preparer_image(chemin, config):
    image = cv2.imread(str(chemin))
    if image is None:
        raise ValueError("Image illisible : " + str(chemin))
    return preparer_tableau(image, config)

def preparer_tableau(image, config):
    tenseur, masque = preparer_tableau_avec_masque(image, config)
    return tenseur

def preparer_tableau_avec_masque(image, config):
    if image is None:
        raise ValueError("Image vide")
    if config.get("recadrer_piece", False):
        image, masque = isoler_piece_avec_masque(image)
    else:
        masque = image[:, :, 0].copy() * 0 + 255
    taille = config["taille_image"]
    image = cv2.resize(image, (taille, taille))
    masque = cv2.resize(masque, (taille, taille), interpolation=cv2.INTER_NEAREST)
    if config["filtre_gaussien"]:
        image = cv2.GaussianBlur(image, (3, 3), 0)
    if config["clahe"]:
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        image = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    tenseur = torch.from_numpy(rgb.copy()).permute(2, 0, 1).float() / 255.0
    moyenne = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    ecart_type = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    return (tenseur - moyenne) / ecart_type, masque

def trouver_contour_piece(image):
    """Trouve le plus grand contour sombre sur le fond clair des photos reelles."""
    gris = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gris = cv2.GaussianBlur(gris, (5, 5), 0)
    _, masque = cv2.threshold(gris, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(masque, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < image.shape[0] * image.shape[1] * 0.01:
        return None
    return contour

def isoler_piece(image):
    carre, masque = isoler_piece_avec_masque(image)
    return carre

def isoler_piece_avec_masque(image):
    """Masque l'exterieur du contour, recadre la piece et neutralise le fond."""
    contour = trouver_contour_piece(image)
    if contour is None:
        return image, image[:, :, 0].copy() * 0 + 255
    masque = cv2.drawContours(image[:, :, 0].copy() * 0, [contour], -1, 255, cv2.FILLED)
    noyau = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
    interieur = cv2.erode(masque, noyau, iterations=1)
    y, x = (interieur > 0).nonzero()
    if len(x) == 0:
        interieur = masque
        y, x = (interieur > 0).nonzero()
    marge = int(max(x.max() - x.min(), y.max() - y.min()) * 0.06)
    x1, x2 = max(0, x.min() - marge), min(image.shape[1], x.max() + marge + 1)
    y1, y2 = max(0, y.min() - marge), min(image.shape[0], y.max() + marge + 1)
    objet = image[y1:y2, x1:x2]
    masque_objet = interieur[y1:y2, x1:x2]
    taille = max(objet.shape[:2])
    carre = cv2.copyMakeBorder(objet, (taille-objet.shape[0])//2, (taille-objet.shape[0]+1)//2,
                              (taille-objet.shape[1])//2, (taille-objet.shape[1]+1)//2,
                              cv2.BORDER_CONSTANT, value=(127, 127, 127))
    masque_carre = cv2.copyMakeBorder(masque_objet, (taille-masque_objet.shape[0])//2,
                                     (taille-masque_objet.shape[0]+1)//2,
                                     (taille-masque_objet.shape[1])//2,
                                     (taille-masque_objet.shape[1]+1)//2,
                                     cv2.BORDER_CONSTANT, value=0)
    carre[masque_carre == 0] = (127, 127, 127)
    return carre, masque_carre

def chemin_modele(config):
    return RACINE / "models" / ("patchcore_" + config["categorie"] + ".pth")
