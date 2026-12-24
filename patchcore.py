import math
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18, ResNet18_Weights
from patchcore_data import chemin_modele, preparer_image, preparer_tableau, preparer_tableau_avec_masque

class Extracteur(nn.Module):
    def __init__(self, preentraine=True):
        super().__init__()
        poids = ResNet18_Weights.IMAGENET1K_V1 if preentraine else None
        reseau = resnet18(weights=poids)
        self.debut = nn.Sequential(reseau.conv1, reseau.bn1, reseau.relu, reseau.maxpool, reseau.layer1)
        self.couche2 = reseau.layer2
        self.couche3 = reseau.layer3
        for parametre in self.parameters():
            parametre.requires_grad = False
        self.eval()

    def forward(self, images):
        debut = self.debut(images)
        niveau2 = self.couche2(debut)
        niveau3 = self.couche3(niveau2)
        niveau2 = F.avg_pool2d(niveau2, 3, stride=1, padding=1)
        niveau3 = F.avg_pool2d(niveau3, 3, stride=1, padding=1)
        niveau3 = F.interpolate(niveau3, size=niveau2.shape[-2:], mode="bilinear", align_corners=False)
        cartes = torch.cat([niveau2, niveau3], dim=1)
        hauteur, largeur = cartes.shape[-2:]
        vecteurs = cartes.permute(0, 2, 3, 1).reshape(-1, cartes.shape[1])
        return vecteurs, hauteur, largeur

def construire_memoire(vecteurs, config):
    generateur = torch.Generator().manual_seed(config["seed"])
    nombre = min(config["maximum_candidats"], len(vecteurs))
    indices = torch.randperm(len(vecteurs), generator=generateur)[:nombre]
    candidats = vecteurs[indices]
    dimension = config["dimension_projection"]
    projection = torch.randn(candidats.shape[1], dimension, generator=generateur) / math.sqrt(dimension)
    reduits = candidats @ projection
    distances_min = torch.full((nombre,), float("inf"))
    selection = []
    disponibles = torch.ones(nombre, dtype=torch.bool)
    centre = reduits.mean(dim=0)
    prochain = int(((reduits - centre) ** 2).sum(dim=1).argmax())
    taille = min(config["taille_memoire"], nombre)
    if taille < 1:
        raise ValueError("La memoire doit contenir au moins un vecteur")
    for i in range(taille):
        selection.append(prochain)
        disponibles[prochain] = False
        distances = ((reduits - reduits[prochain]) ** 2).sum(dim=1)
        distances_min = torch.minimum(distances_min, distances)
        distances_min[~disponibles] = -1
        prochain = int(distances_min.argmax())
    return candidats[selection].contiguous()

@torch.inference_mode()
def inspecter(chemin, extracteur, memoire, config):
    image = cv2.imread(str(chemin))
    if image is None:
        raise ValueError("Image illisible : " + str(chemin))
    entree, masque = preparer_tableau_avec_masque(image, config)
    return calculer_anomalie(entree.unsqueeze(0), masque, extracteur, memoire, config)

@torch.inference_mode()
def inspecter_tableau(image, extracteur, memoire, config):
    entree, masque = preparer_tableau_avec_masque(image, config)
    return calculer_anomalie(entree.unsqueeze(0), masque, extracteur, memoire, config)

def calculer_anomalie(entree, masque, extracteur, memoire, config):
    vecteurs, hauteur, largeur = extracteur(entree)
    distances = torch.cdist(vecteurs, memoire).min(dim=1).values
    masque = torch.from_numpy(masque).float().unsqueeze(0).unsqueeze(0)
    masque = F.interpolate(masque, size=(hauteur, largeur), mode="nearest").reshape(-1) > 0
    score = float(distances[masque].max())
    carte = distances.reshape(hauteur, largeur).numpy()
    taille = config["taille_image"]
    carte = cv2.resize(carte, (taille, taille), interpolation=cv2.INTER_LINEAR)
    carte = cv2.GaussianBlur(carte, (0, 0), 4)
    masque = cv2.resize(masque.reshape(hauteur, largeur).numpy().astype("uint8"), (taille, taille), interpolation=cv2.INTER_NEAREST)
    carte[masque == 0] = 0
    return score, carte

def charger_patchcore(config):
    sauvegarde = torch.load(chemin_modele(config), map_location="cpu", weights_only=True)
    if sauvegarde["config"] != config:
        raise ValueError("Configuration modifiee : relancer train_patchcore.py ou reprendre la configuration sauvegardee")
    extracteur = Extracteur(preentraine=False)
    extracteur.load_state_dict(sauvegarde["extracteur"])
    extracteur.eval()
    return extracteur, sauvegarde["memoire"], sauvegarde["seuil"]
