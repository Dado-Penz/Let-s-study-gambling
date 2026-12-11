"""Classificatore delle carte di Table Eye (Persona 1).

Interfaccia concordata nel README del repo:
    import classifier
    valore = classifier.classifica(crop_img)   # "A", "2", ..., "10" oppure "?"

crop_img è il ritaglio dell'angolo in alto a sinistra della carta, così come
lo produce screen_parser.angolo() di Persona 3: array **BGR** uint8 (H, W, 3),
cioè il formato di OpenCV. Per avere anche la confidenza:
    valore, confidenza = classifier.classifica_con_confidenza(crop_img)

Il preprocessing sta tutto in prepara_immagine(): la usa sia il notebook di
training sia classifica(), così training e inferenza sono identici.

Prova veloce da riga di comando:
    python -m classifier.classifier percorso/ritaglio.png
"""
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

# Ordine delle classi: indice in uscita dal modello -> valore della carta
CLASSI = ["A", "2", "3", "4", "5", "6", "7", "8", "9", "10"]

DIM_IMMAGINE = 224  # lato dell'immagine in ingresso al modello

# Tipo di ritaglio (deciso con Persona 3: "angolo", perché le carte si sovrappongono):
#   "carta"  -> Persona 3 passa la carta intera
#   "angolo" -> Persona 3 passa solo l'angolo in alto a sinistra della carta,
#               grande ANGOLO_ALTEZZA x ANGOLO_LARGHEZZA della carta
TIPO_RITAGLIO = "angolo"
# Frazioni della carta occupate dall'angolo (valore + seme), usate nel training
# per ritagliare l'angolo dalle carte Kaggle.
# ATTENZIONE: screen_parser.angolo() di Persona 3 ritaglia 2-30% dell'altezza e
# 2-24% della larghezza: va riaddestrato con le stesse frazioni.
ANGOLO_ALTEZZA = 0.35
ANGOLO_LARGHEZZA = 0.30

# Sotto questa confidenza classifica() risponde "?" (da scegliere con evaluate.py)
SOGLIA_CONFIDENZA = 0.60

CARTELLA_MODELLI = Path(__file__).resolve().parent.parent / "models"
PERCORSO_MODELLO = CARTELLA_MODELLI / "card_classifier.keras"
PERCORSO_ETICHETTE = CARTELLA_MODELLI / "labels.json"


# ---------------------------------------------------------------------------
# Preprocessing condiviso (training + inferenza)
# ---------------------------------------------------------------------------
def prepara_immagine(img):
    """Ritaglio RGB (H, W, 3), uint8 o float in [0, 255] -> tensore float32 (224, 224, 3).

    Fa solo il resize: la normalizzazione in [-1, 1] è il primo layer del modello.
    """
    img = tf.cast(tf.convert_to_tensor(img), tf.float32)
    return tf.image.resize(img, (DIM_IMMAGINE, DIM_IMMAGINE), method="bilinear", antialias=True)


def ritaglia_angolo(img):
    """Ritaglia l'angolo in alto a sinistra di una carta intera.

    Serve solo nel training, sulle immagini Kaggle (che sono carte intere),
    quando TIPO_RITAGLIO == "angolo". A runtime l'angolo lo ritaglia Persona 3.
    """
    img = tf.convert_to_tensor(img)  # funziona sia con tensori sia con array numpy
    altezza = tf.cast(tf.shape(img)[0], tf.float32)
    larghezza = tf.cast(tf.shape(img)[1], tf.float32)
    h = tf.cast(altezza * ANGOLO_ALTEZZA, tf.int32)
    w = tf.cast(larghezza * ANGOLO_LARGHEZZA, tf.int32)
    return img[:h, :w, :]


# ---------------------------------------------------------------------------
# Modello
# ---------------------------------------------------------------------------
_modello = None  # caricato alla prima chiamata, poi riusato


def carica_modello(percorso=PERCORSO_MODELLO):
    """Carica un modello Keras salvato (serve anche a evaluate.py per confrontare modelli)."""
    return tf.keras.models.load_model(percorso)


def _modello_predefinito():
    global _modello
    if _modello is None:
        etichette = json.loads(PERCORSO_ETICHETTE.read_text(encoding="utf-8"))
        if etichette != CLASSI:
            raise RuntimeError(f"labels.json {etichette} non coincide con CLASSI {CLASSI}")
        _modello = carica_modello()
    return _modello


def controlla_immagine(img) -> None:
    """Errore chiaro se il ritaglio non è nel formato concordato."""
    if not isinstance(img, np.ndarray):
        raise TypeError(f"Serve un np.ndarray, arrivato {type(img).__name__}")
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(
            f"Serve un'immagine a 3 canali (H, W, 3), arrivata forma {img.shape}. "
            "Se arriva da mss è BGRA: usa cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)."
        )
    if img.dtype != np.uint8:
        raise ValueError(f"Serve dtype uint8, arrivato {img.dtype}")
    # Nota: un'immagine BGR ha la stessa forma di una RGB, quindi qui non si può
    # riconoscere. Per questo classifica() va provata su uno screenshot vero.


def probabilita(img: np.ndarray, modello=None) -> np.ndarray:
    """Probabilità delle 10 classi (nell'ordine di CLASSI) per un ritaglio RGB uint8."""
    controlla_immagine(img)
    if modello is None:
        modello = _modello_predefinito()
    x = prepara_immagine(img)[tf.newaxis]  # aggiungo la dimensione del batch
    return modello(x, training=False).numpy()[0]


# ---------------------------------------------------------------------------
# Contratto con il gruppo
# ---------------------------------------------------------------------------
def classifica_con_confidenza(crop_img: np.ndarray) -> tuple[str, float]:
    """crop_img: angolo della carta, array BGR uint8 (H, W, 3) come da OpenCV.
    Ritorna (valore, confidenza) con valore in {"A","2",...,"9","10"}.
    Se confidenza < SOGLIA_CONFIDENZA ritorna ("?", confidenza)."""
    controlla_immagine(crop_img)
    rgb = np.ascontiguousarray(crop_img[:, :, ::-1])  # BGR (OpenCV) -> RGB (training)
    prob = probabilita(rgb)
    indice = int(np.argmax(prob))
    confidenza = float(prob[indice])
    if confidenza < SOGLIA_CONFIDENZA:
        return "?", confidenza
    return CLASSI[indice], confidenza


def classifica(crop_img: np.ndarray) -> str:
    """Interfaccia del README: angolo della carta (BGR uint8) -> "A", "2", ..., "10".
    Ritorna "?" se il modello non è abbastanza sicuro (screen_parser lo tratta come carta non letta)."""
    valore, _ = classifica_con_confidenza(crop_img)
    return valore


if __name__ == "__main__":
    import sys

    from PIL import Image

    for percorso in sys.argv[1:]:
        rgb = np.array(Image.open(percorso).convert("RGB"))  # PIL legge in RGB
        bgr = rgb[:, :, ::-1]  # come lo passerebbe screen_parser (OpenCV)
        valore, confidenza = classifica_con_confidenza(bgr)
        print(f"{percorso}: {valore} (confidenza {confidenza:.2f})")
