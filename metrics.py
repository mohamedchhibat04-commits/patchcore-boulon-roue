import numpy as np

def calculer_auroc(labels, scores):
    labels = np.asarray(labels, dtype=np.uint8)
    scores = np.asarray(scores)
    nombre_positifs = int(labels.sum())
    nombre_negatifs = len(labels) - nombre_positifs
    if nombre_positifs == 0 or nombre_negatifs == 0:
        raise ValueError('AUROC impossible avec une seule classe')
    ordre = np.argsort(scores)
    scores_tries = scores[ordre]
    labels_tries = labels[ordre]
    debuts = np.r_[0, np.flatnonzero(np.diff(scores_tries)) + 1]
    tailles = np.diff(np.r_[debuts, len(scores_tries)])
    positifs = np.add.reduceat(labels_tries.astype(np.int64), debuts)
    negatifs = tailles - positifs
    negatifs_avant = np.cumsum(negatifs) - negatifs
    paires = np.sum(positifs * (negatifs_avant + 0.5 * negatifs))
    return float(paires / (nombre_positifs * nombre_negatifs))
