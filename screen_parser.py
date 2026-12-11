"""Persona 3 — Screen Parser & Estrazione Carte per Table Eye.

Interfaccia concordata (README & evaluate.py):
    estrai_crops_tavolo(img_path_o_frame) -> tuple[list[np.ndarray], np.ndarray]

    Accetta un percorso immagine (str / Path) oppure un frame BGR (np.ndarray).
    Ritorna `(crops_giocatore, crop_banco)` dove ogni crop è il ritaglio
    dell'angolo in alto a sinistra della carta (valore + seme), ordinati da
    sinistra a destra per il giocatore.

Funzioni aggiuntive per l'overlay live:
    trova_carte(img)      -> lista di box (x, y, w, h), anche carte sovrapposte
    separa(box, H)        -> (box_banco, box_giocatore) ordinati da sinistra a destra
    raggruppa_mani(box)   -> divide le carte del giocatore in mani (dopo uno Split)
    angolo(img, box)      -> ritaglio dell'angolo in alto a sinistra
    Classificatore        -> usa classifica() della Persona 1 se presente,
                             altrimenti fallback template matching su templates/
"""

from __future__ import annotations

import glob
import importlib
import os
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from strategia import ETICHETTE

ASPETTO = 0.714  # larghezza / altezza di una carta standard
CLASSI = set(ETICHETTE)
CLASSIFIER_CANDIDATI = ("classificatore", "classifier", "modello")


def carica_frame(img_path_o_frame: str | os.PathLike[str] | np.ndarray) -> np.ndarray:
    """Carica un'immagine BGR da percorso oppure valida un frame numpy già in memoria."""
    if isinstance(img_path_o_frame, np.ndarray):
        if img_path_o_frame.size == 0:
            raise ValueError("Frame immagine vuoto")
        if img_path_o_frame.ndim == 2:
            return cv2.cvtColor(img_path_o_frame, cv2.COLOR_GRAY2BGR)
        if img_path_o_frame.ndim == 3 and img_path_o_frame.shape[2] == 4:
            return cv2.cvtColor(img_path_o_frame, cv2.COLOR_BGRA2BGR)
        return img_path_o_frame

    percorso = str(Path(img_path_o_frame))
    img = cv2.imread(percorso, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Impossibile leggere l'immagine: {percorso}")
    return img


def maschera_bianco(img: np.ndarray) -> np.ndarray:
    """Isola le superfici bianche brillanti delle carte, escludendo scritte grigie e cornici sottili."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    # Le facce delle carte hanno V >= 238 e bassa saturazione; le scritte/linee sul panno sono più grigie
    m = cv2.inRange(hsv, (0, 0, 238), (180, 35, 255))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))


def _ha_inchiostro(img: np.ndarray, x: int, y: int, w: int, h: int) -> bool:
    """Una carta ha simboli: contiene pixel scuri o colorati in quantità ragionevole."""
    zona = img[y : y + h, x : x + w]
    hsv = cv2.cvtColor(zona, cv2.COLOR_BGR2HSV)
    ink = ((hsv[:, :, 2] < 120) | (hsv[:, :, 1] > 100)).mean()
    return bool(0.01 < ink < 0.6)


def _bordi_sinistri(img: np.ndarray, x: int, y: int, w: int, h: int, cw: float) -> list[int]:
    """Trova il bordo sinistro di ogni carta in un blocco di carte sovrapposte a ventaglio."""
    g = cv2.cvtColor(img[y : y + h, x : x + w], cv2.COLOR_BGR2GRAY).astype(np.float32)
    # Controlliamo quasi tutta l'altezza (0.04..0.96): il bordo vero della carta arriva fino agli
    # angoli, mentre la cornice interna delle figure (J/Q/K) si ferma prima dell'indice in alto.
    banda = g[int(h * 0.04) : int(h * 0.96)]
    sx = np.abs(cv2.Sobel(banda, cv2.CV_32F, 1, 0, ksize=3))
    forte = (sx > 40).mean(axis=0)
    bordi = [0]
    min_dist = cw * 0.28  # una carta sovrapposta lascia scoperto almeno ~30% della larghezza
    for cx in np.argsort(-forte):
        if forte[cx] < 0.92:
            break
        if cx > w - cw * 0.85 + min_dist:  # oltre l'ultima carta
            continue
        if all(abs(int(cx) - b) > min_dist for b in bordi):
            bordi.append(int(cx))
    ultimo = int(round(w - cw))
    if ultimo > 0 and all(abs(ultimo - b) > min_dist for b in bordi):
        bordi.append(ultimo)
    return sorted(x + b for b in bordi)


def trova_carte(img: np.ndarray, area_min: float = 0.004) -> list[tuple[int, int, int, int]]:
    """Individua tutte le carte scoperte nel frame come bounding box (x, y, w, h)."""
    H, W = img.shape[:2]
    mask = maschera_bianco(img)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidati: list[tuple[int, int, int, int]] = []
    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        if w * h < area_min * W * H or h < max(45, int(0.12 * H)) or h > 0.9 * H:
            continue
        if cv2.contourArea(c) < 0.50 * w * h:  # le carte sono rettangoli pieni (scarta fiches/archi)
            continue
        if not _ha_inchiostro(img, x, y, w, h):
            continue
        candidati.append((x, y, w, h))

    if not candidati:
        return []

    # Tutte le carte hanno circa la stessa altezza: scarta pulsanti/scritte fuori misura
    h_rif = float(np.median([b[3] for b in candidati]))
    candidati = [b for b in candidati if 0.7 * h_rif <= b[3] <= 1.3 * h_rif]
    # Altezza di una carta: il blocco più basso (un blocco su due righe è più alto)
    h_carta = min(b[3] for b in candidati)
    carte: list[tuple[int, int, int, int]] = []
    for x, y, w, h in candidati:
        if h > 1.2 * h_carta:  # dalla 4a carta il gioco va su una seconda riga più in basso
            carte += _due_righe(img, mask, x, y, w, h, h_carta)
            continue
        r = w / h
        cw = ASPETTO * h
        if 0.18 <= r <= 0.95:  # carta singola (anche coperta in parte dalla carta girata del banco)
            carte.append((x, y, w, h))
        elif r > 0.95:  # carte sovrapposte a ventaglio
            for xs in _bordi_sinistri(img, x, y, w, h, cw):
                carte.append((xs, y, int(min(cw, x + w - xs)), h))
    return carte


def _due_righe(
    img: np.ndarray, mask: np.ndarray, x: int, y: int, w: int, h: int, hc: int
) -> list[tuple[int, int, int, int]]:
    """Blocco di carte su due righe (la seconda riga è più in basso e copre la prima).

    Ogni riga è un ventaglio a sé. Per la prima riga i bordi si cercano solo nella
    striscia in alto che la seconda riga non copre.
    """
    cw = ASPETTO * hc
    y2 = y + h - hc  # bordo superiore della seconda riga
    carte: list[tuple[int, int, int, int]] = []
    for alto, alt_visibile, righe in [
        (y, y2 - y, slice(y, y + int(0.2 * hc))),  # prima riga
        (y2, hc, slice(y + h - int(0.2 * hc), y + h)),  # seconda riga
    ]:
        colonne = np.where(mask[righe, x : x + w].any(axis=0))[0]
        if colonne.size == 0:
            continue
        xa, xb = x + int(colonne[0]), x + int(colonne[-1]) + 1
        if xb - xa <= 0.95 * hc:  # una carta sola
            carte.append((xa, alto, xb - xa, hc))
            continue
        for xs in _bordi_sinistri(img, xa, alto, xb - xa, alt_visibile, cw):
            carte.append((xs, alto, int(min(cw, xb - xs)), hc))
    return carte


def separa(
    carte: list[tuple[int, int, int, int]], H: int
) -> tuple[list[tuple[int, int, int, int]], list[tuple[int, int, int, int]]]:
    """Separa le carte del banco (metà superiore) da quelle del giocatore (metà inferiore).

    Ordine: per riga, poi da sinistra a destra (= ordine in cui sono state date le carte,
    anche quando la 4a carta va su una seconda riga).
    """

    def ordina(lista: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
        if not lista:
            return lista
        y0 = min(c[1] for c in lista)
        return sorted(lista, key=lambda c: (round((c[1] - y0) / (0.25 * c[3])), c[0]))

    banco = ordina([c for c in carte if c[1] + c[3] / 2 < H / 2])
    giocatore = ordina([c for c in carte if c[1] + c[3] / 2 >= H / 2])
    return banco, giocatore


def raggruppa_mani(
    box: list[tuple[int, int, int, int]]
) -> list[list[tuple[int, int, int, int]]]:
    """Dopo uno Split le mani sono separate da uno spazio vuoto: le divide in gruppi."""
    mani: list[list[tuple[int, int, int, int]]] = []
    for b in box:
        if mani:
            p = mani[-1][-1]
            spazio = b[0] - (p[0] + ASPETTO * p[3])
            if spazio <= 0.1 * ASPETTO * p[3]:
                mani[-1].append(b)
                continue
        mani.append([b])
    return mani


def angolo(img: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    """Ritaglia l'angolo in alto a sinistra della carta (valore e seme sempre visibili)."""
    x, y, w, h = box
    cw = ASPETTO * h
    y1, y2 = max(0, y + int(h * 0.02)), min(img.shape[0], y + int(h * 0.30))
    x1, x2 = max(0, x + int(cw * 0.02)), min(img.shape[1], x + int(min(cw * 0.24, w)))
    return img[y1:y2, x1:x2].copy()


def estrai_crops_tavolo(
    img_path_o_frame: str | os.PathLike[str] | np.ndarray,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Interfaccia ufficiale Persona 3 per valutazione E2E e pipeline.

    Ritorna `(crops_giocatore, crop_banco)` con i ritagli dell'angolo in alto
    a sinistra delle carte del giocatore (da sinistra a destra) e della carta
    scoperta del banco. Solleva `ValueError` se non trova la carta del banco
    o le carte del giocatore.
    """
    img = carica_frame(img_path_o_frame)
    box_banco, box_giocatore = separa(trova_carte(img), img.shape[0])
    if not box_banco:
        raise ValueError("Nessuna carta del banco rilevata nell'immagine")
    if not box_giocatore:
        raise ValueError("Nessuna carta del giocatore rilevata nell'immagine")

    crops_giocatore = [angolo(img, b) for b in box_giocatore]
    crop_banco = angolo(img, box_banco[0])
    return crops_giocatore, crop_banco


def _prep(a: np.ndarray) -> np.ndarray:
    """Binarizza l'angolo e ritaglia stretto sul simbolo per il fallback a template."""
    g = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY) if a.ndim == 3 else a
    g = cv2.resize(g, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    _, b = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    n, lab, st, _ = cv2.connectedComponentsWithStats(b)
    H, W = b.shape
    keep = np.zeros_like(b)
    for i in range(1, n):
        x, y, w, h, area = st[i]
        tocca = x == 0 or y == 0 or x + w >= W or y + h >= H
        if area >= 0.002 * H * W and not (tocca and (h > 0.8 * H or w > 0.8 * W)):
            keep[lab == i] = 255
    pts = cv2.findNonZero(keep)
    if pts is not None:
        x, y, w, h = cv2.boundingRect(pts)
        keep = keep[y : y + h, x : x + w]
        lato = max(w, h)
        q = np.zeros((lato, lato), np.uint8)
        q[(lato - h) // 2 : (lato - h) // 2 + h, (lato - w) // 2 : (lato - w) // 2 + w] = keep
        keep = q
    return cv2.resize(keep, (40, 40), interpolation=cv2.INTER_AREA)


def normalizza(etichetta: Any) -> str | None:
    """Converte l'etichetta di un classificatore nelle 10 classi concordate."""
    if etichetta is None:
        return None
    s = str(etichetta).strip().upper()
    if s in ("J", "Q", "K", "T"):
        return "10"
    if s in ("1", "11", "ACE", "ASSO"):
        return "A"
    return s if s in CLASSI else None


def _carica_classifica_p1() -> Callable[[np.ndarray], str] | None:
    """Cerca automaticamente `classifica(crop_img)` nei moduli candidati della Persona 1."""
    for nome in CLASSIFIER_CANDIDATI:
        try:
            mod = importlib.import_module(nome)
            fn = getattr(mod, "classifica", None)
            if callable(fn):
                return fn
        except ImportError:
            continue
    return None


_USA_TEMPLATE = object()


class Classificatore:
    """Wrapper per l'overlay: usa Persona 1 (`classifica`) o fallback template matching."""

    def __init__(
        self,
        cartella_template: str | os.PathLike[str] | None = None,
        soglia: float = 0.78,
        margine: float = 0.08,
        classifica_fn: Any = None,
    ):
        if classifica_fn is _USA_TEMPLATE:
            self.f = None
        else:
            self.f = classifica_fn if classifica_fn is not None else _carica_classifica_p1()
        self.soglia, self.margine = soglia, margine
        self.template: list[tuple[str, np.ndarray]] = []
        if cartella_template:
            for p in glob.glob(os.path.join(str(cartella_template), "*.png")):
                img = cv2.imread(p)
                lab = normalizza(os.path.basename(p).split("_")[0])
                if img is not None and lab:
                    self.template.append((lab, _prep(img)))

    @property
    def pronto(self) -> bool:
        return self.f is not None or bool(self.template)

    def __call__(self, angolo_img: np.ndarray | None) -> str | None:
        if angolo_img is None or angolo_img.size == 0 or min(angolo_img.shape[:2]) < 4:
            return None
        if self.f is not None:
            return normalizza(self.f(angolo_img))
        q = _prep(angolo_img)
        migliori: dict[str, float] = {}
        for l, t in self.template:
            s = float(cv2.matchTemplate(q, t, cv2.TM_CCOEFF_NORMED)[0][0])
            migliori[l] = max(s, migliori.get(l, -1.0))
        if not migliori:
            return None
        ordinati = sorted(migliori.items(), key=lambda kv: -kv[1])
        lab, best = ordinati[0]
        secondo = ordinati[1][1] if len(ordinati) > 1 else -1.0
        return lab if best >= self.soglia and best - secondo >= self.margine else None


class Lettura:
    """Risultato strutturato della lettura di un frame per l'overlay."""

    def __init__(
        self,
        mani: list[list[str | None]],
        banco: str | None,
        box_banco: list[tuple[int, int, int, int]],
        box_giocatore: list[tuple[int, int, int, int]],
    ):
        self.mani = mani
        self.banco = banco
        self.box_banco = box_banco
        self.box_giocatore = box_giocatore

    @property
    def incerta(self) -> bool:
        return any(l is None for m in self.mani for l in m)

    @property
    def firma(self) -> tuple[tuple[tuple[str | None, ...], ...], str | None]:
        return tuple(tuple(m) for m in self.mani), self.banco


def leggi_tavolo(img: np.ndarray, clf: Callable[[np.ndarray], str | None]) -> Lettura:
    """Estrae e classifica tutte le mani del giocatore e la carta scoperta del banco."""
    banco, gioc = separa(trova_carte(img), img.shape[0])
    mani = [[clf(angolo(img, b)) for b in m] for m in raggruppa_mani(gioc)]
    mani = [m for m in mani if any(m)]  # gruppi senza nessuna carta riconosciuta = non carte
    lb = [l for l in (clf(angolo(img, b)) for b in banco) if l]
    return Lettura(mani, lb[0] if lb else None, banco, gioc)
