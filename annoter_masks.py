from pathlib import Path
import cv2
import numpy as np

RACINE = Path(__file__).resolve().parent
DOSSIER_IMAGES = RACINE / "data" / "pieces_reelles" / "ecrou_roue_banc" / "test_defectueuses"
DOSSIER_MASKS = RACINE / "data" / "pieces_reelles" / "ecrou_roue_banc" / "ground_truth" / "test_defectueuses"

images = sorted(DOSSIER_IMAGES.glob("*.png"))
DOSSIER_MASKS.mkdir(parents=True, exist_ok=True)

if not images:
    raise SystemExit("Aucune image defectueuse trouvee.")

dessin = None
image = None
nom = ""
dessiner = False

def souris(event, x, y, flags, param):
    global dessiner
    if image is None or x < 0 or y < 0 or x >= image.shape[1] or y >= image.shape[0]:
        return
    if event == cv2.EVENT_LBUTTONDOWN:
        dessiner = True
        cv2.circle(dessin, (x, y), 10, 255, -1)
    elif event == cv2.EVENT_MOUSEMOVE and dessiner:
        cv2.circle(dessin, (x, y), 10, 255, -1)
    elif event == cv2.EVENT_LBUTTONUP:
        dessiner = False

cv2.namedWindow("Masque", cv2.WINDOW_NORMAL)
cv2.setMouseCallback("Masque", souris)

for numero, chemin in enumerate(images, 1):
    image = cv2.imread(str(chemin))
    if image is None:
        continue
    dessin = np.zeros(image.shape[:2], dtype=np.uint8)
    nom = chemin.stem + "_mask.png"
    while True:
        couleur = image.copy()
        couleur[dessin > 0] = (0, 0, 255)
        affichage = np.hstack((image, couleur, cv2.cvtColor(dessin, cv2.COLOR_GRAY2BGR)))
        cv2.putText(affichage, f"{numero}/{len(images)}  {chemin.name}  |  S sauver  R reset  N suivant  Q quitter", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
        cv2.imshow("Masque", affichage)
        touche = cv2.waitKey(20) & 0xFF
        if touche == ord("s"):
            cv2.imwrite(str(DOSSIER_MASKS / nom), dessin)
            print("Masque sauvegarde :", nom)
            break
        if touche == ord("r"):
            dessin[:] = 0
        if touche == ord("n"):
            print("Image ignoree :", chemin.name)
            break
        if touche == ord("q"):
            cv2.destroyAllWindows()
            raise SystemExit

cv2.destroyAllWindows()
print("Annotation terminee.")
