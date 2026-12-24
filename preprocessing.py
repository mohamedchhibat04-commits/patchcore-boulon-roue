import cv2 
def pretraiter(image):
    img_dem=cv2.resize(image,(256,256))
    img_gris=cv2.cvtColor(img_dem,cv2.COLOR_BGR2GRAY)
    img_filtre=cv2.GaussianBlur(img_gris,(3,3),0)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    img_final=clahe.apply(img_filtre)
    return img_final