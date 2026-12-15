"""Table Eye — interfaccia grafica della demo (Tkinter, tema scuro da tavolo da gioco).

Uso:
    python demo_gui.py              # apre la finestra
    python demo_gui.py --autotest   # prova automatica senza intervento umano
                                    # (exit code 0 = tutto giusto, 1 = qualcosa non va)

Due viste, scelte in alto a destra:
  - "Dal vivo", in due passi:
        1. "Scegli la zona del gioco": si trascina un rettangolo attorno al tavolo con le carte;
        2. la lettura parte da sola (circa 3 frame al secondo). "Pausa" la ferma.
    Al centro c'è quello che vede Table Eye, a destra il consiglio: carte lette, mossa,
    valore atteso (EV) e spiegazione.
  - "Prova senza gioco": le 29 mani di eval_set/ (o un'altra immagine), con il confronto
    con le carte e la mossa giuste, "Prova tutte" e la "Mano finta": una finestra con uno
    screenshot vero che fa da gioco finto per provare il dal vivo.

Come funziona: Tk si usa SOLO dal thread principale. Il caricamento del modello e le
letture girano in un thread di lavoro; i risultati tornano con una queue.Queue che il
thread di Tk controlla ogni 50 ms con root.after (niente root.update() in un ciclo).
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import subprocess
import sys
import threading
import time
import tkinter as tk
import traceback
from datetime import datetime
from functools import lru_cache
from tkinter import filedialog, ttk

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageTk

# table_eye va importato PRIMA di creare la finestra: imposta la DPI awareness di Windows,
# così Tk e mss usano le stesse coordinate (pixel reali dello schermo).
from table_eye import COLORI, CONFIG, MSS, NOMI, consigli, grab, seleziona_regione, testo_vantaggio_banco
from ev import calcola_ev
from screen_parser import Classificatore, leggi_tavolo, raggruppa_mani
from strategia import DOUBLE, HIT, SPLIT, STAND, mossa_ottimale, valuta_mano

QUI = os.path.dirname(os.path.abspath(__file__))
ETICHETTE_EVAL = os.path.join(QUI, "eval_set", "labels.json")
CATTURE = os.path.join(QUI, "catture")
INTERVALLO_DAL_VIVO = 333  # ms tra due catture (circa 3 frame al secondo)
STABILE = 2  # frame uguali di fila prima di aggiornare il consiglio
SECONDI_SENZA_CARTE = 5  # dopo quanti secondi senza carte avviso che la zona forse è sbagliata

# ---------------------------------------------------------------- colori e misure

SFONDO = "#0E2A20"  # verde molto scuro del tavolo
TESTATA = "#0A2018"  # barra in alto e in basso
PANNELLO = "#16382B"
PANNELLO_CHIARO = "#1E4636"  # pulsanti secondari, riga evidenziata
BORDO = "#2A5A47"
TESTO = "#F5F2EA"  # crema
TESTO_TENUE = "#A8C4B6"
ORO = "#E3B341"
ORO_CHIARO = "#F2C960"
SU_ORO = "#1B1606"  # testo sopra l'oro
ROSSO = "#D9534F"
ROSSO_CHIARO = "#EE8E8A"
VERDE = "#3FB37F"
BLU = "#5AA9F0"
VIOLA = "#B48CE6"
ARANCIO = "#F0A04B"
CARTA = "#F5F2EA"
DORSO = "#8E2F2F"

# Per ogni mossa: (scritta grande, frase, colore). La mossa è sempre scritta anche a parole.
STILE_MOSSE = {
    HIT: ("HIT", "Chiedi un'altra carta", VERDE),
    STAND: ("STAND", "Stai: non chiedere altre carte", ROSSO),
    DOUBLE: ("DOUBLE", "Raddoppia la puntata e prendi una sola carta", BLU),
    SPLIT: ("SPLIT", "Dividi la coppia in due mani", VIOLA),
    "Blackjack!": ("BLACKJACK!", "Blackjack: vinci 3 a 2, non devi fare niente", ORO),
    "Sballato": ("SBALLATO", "Hai superato 21: la mano è persa", TESTO_TENUE),
}

# Misure e font dipendono dallo zoom di Windows e dall'altezza dello schermo:
# le riempie imposta_misure() all'avvio. "compatto" = schermo basso (es. 1366x768 con zoom 125%).
MISURE = {"scala": 1.0, "compatto": False}
FONT: dict[str, tuple] = {}


def imposta_misure(root: tk.Tk) -> tuple[int, int]:
    """Calcola scala, font e dimensione della finestra in base allo schermo."""
    scala = root.winfo_fpixels("1i") / 96  # 1.25 con lo zoom di Windows al 125%
    larghezza = min(round(1200 * scala), root.winfo_screenwidth() - 20)
    altezza = min(round(800 * scala), root.winfo_screenheight() - 90)  # meno la barra delle applicazioni
    compatto = altezza / scala < 640
    MISURE.update(scala=scala, compatto=compatto)
    # 4 misure di carattere: piccolo, testo, grande, mossa (in punti: Tk le scala da solo con lo zoom)
    piccolo, testo, grande, mossa = (8, 10, 15, 26) if compatto else (9, 11, 18, 34)
    FONT.update(
        piccolo=("Segoe UI", piccolo),
        sezione=("Segoe UI Semibold", piccolo),
        testo=("Segoe UI", testo),
        titolo=("Segoe UI Semibold", testo),
        grande=("Segoe UI Semibold", grande),
        mossa=("Segoe UI Semibold", mossa),
    )
    return larghezza, altezza


def mis(normale: float, compatto: float | None = None) -> int:
    """Una misura in pixel, scalata con lo zoom di Windows (e più piccola se lo schermo è basso)."""
    n = compatto if MISURE["compatto"] and compatto is not None else normale
    return int(round(n * MISURE["scala"]))


# ---------------------------------------------------------------- funzioni di aiuto


def carica_campioni() -> list[dict]:
    """Le mani di eval_set/labels.json, con il percorso assoluto dell'immagine e un nome corto."""
    with open(ETICHETTE_EVAL, encoding="utf-8") as f:
        dati = json.load(f)
    campioni = []
    for c in dati["campioni"]:
        nome = os.path.splitext(os.path.basename(c["immagine"]))[0]  # es. "Hand_9"
        percorso = os.path.normpath(os.path.join(QUI, "eval_set", c["immagine"]))
        campioni.append({**c, "nome": nome, "percorso": percorso})
    return campioni


def leggi_immagine(percorso: str) -> np.ndarray:
    """Apre un'immagine BGR (funziona anche con lettere accentate nel percorso)."""
    img = cv2.imdecode(np.fromfile(percorso, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Non riesco ad aprire l'immagine {percorso}")
    return img


def salva_png(img: np.ndarray, percorso: str) -> None:
    os.makedirs(os.path.dirname(percorso), exist_ok=True)
    ok, dati = cv2.imencode(".png", img)
    if not ok:
        raise ValueError("Non riesco a codificare l'immagine in PNG")
    dati.tofile(percorso)


def testo_mani(lettura) -> str:
    """Es. "3 2 10 5" oppure "8 | 8" dopo uno Split; "?" = carta non letta."""
    return " | ".join(" ".join(c or "?" for c in m) for m in lettura.mani) or "nessuna carta"


def confronta(lettura, campione: dict) -> dict:
    """Confronta la lettura con le carte e la mossa attese (come evaluate.py)."""
    lette = [c for mano in lettura.mani for c in mano]
    attese = campione["carte_giocatore"]
    giuste = sum(l == a for l, a in zip(lette, attese)) + (lettura.banco == campione["carta_banco"])
    valide = [c for c in lette if c]
    mossa = mossa_ottimale(valide, lettura.banco) if len(valide) >= 2 and lettura.banco else None
    return {
        "lette": lette,
        "giuste": giuste,
        "totale": len(attese) + 1,
        "giocatore_ok": lette == attese,
        "banco_ok": lettura.banco == campione["carta_banco"],
        "mossa": mossa,
        "mossa_ok": mossa == campione["mossa_corretta"],
    }


def euro(valore: float, segno: bool = True) -> str:
    """0.5551 -> "+0,56" (con la virgola, come si scrive in italiano)."""
    return (f"{valore:+.2f}" if segno else f"{valore:.2f}").replace(".", ",")


def frase_ev(valore: float) -> str:
    if valore > 0.005:
        return f"In media vinci {euro(valore, False)} € per ogni € puntato"
    if valore < -0.005:
        return f"In media perdi {euro(-valore, False)} € per ogni € puntato"
    return "In media non vinci e non perdi"


@lru_cache(maxsize=None)
def font_pil(dimensione: int) -> ImageFont.ImageFont:
    """Segoe UI Semibold per le scritte disegnate sulle immagini (se manca, il font di Pillow)."""
    try:
        return ImageFont.truetype("seguisb.ttf", dimensione)
    except OSError:
        return ImageFont.load_default(dimensione)


def riquadri_con_valori(lettura) -> list[tuple[tuple[int, int, int, int], str, str]]:
    """Per ogni carta trovata: (riquadro, valore letto, colore). Banco oro, giocatore blu."""
    out = []
    for i, b in enumerate(lettura.box_banco):
        out.append((b, f"Banco {lettura.banco or '?'}" if i == 0 else "", ORO))
    gruppi = raggruppa_mani(lettura.box_giocatore)
    if len(gruppi) == len(lettura.mani):  # stesso raggruppamento di leggi_tavolo
        for gruppo, mano in zip(gruppi, lettura.mani):
            for b, carta in zip(gruppo, mano):
                out.append((b, carta or "?", BLU))
    else:
        out += [(b, "", BLU) for b in lettura.box_giocatore]
    return out


def disegna_lettura(img: np.ndarray, lettura, max_w: int, max_h: int) -> Image.Image:
    """Ridimensiona l'immagine per stare in max_w x max_h e disegna riquadri e valori letti."""
    h, w = img.shape[:2]
    k = min(max_w / w, max_h / h, 2.0)
    nuova = (max(1, int(w * k)), max(1, int(h * k)))
    foto = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).resize(nuova, Image.LANCZOS)
    if lettura is None:
        return foto
    d = ImageDraw.Draw(foto)
    spessore, raggio, f = max(2, mis(2)), mis(6), font_pil(mis(13))
    riquadri = [([int(v * k) for v in box], testo, colore) for box, testo, colore in riquadri_con_valori(lettura)]
    for (x, y, bw, bh), _, colore in riquadri:
        d.rounded_rectangle([x, y, x + bw, y + bh], radius=raggio, outline=colore, width=spessore)
    # le scritte dopo i riquadri, in basso a sinistra (la parte di carta sempre visibile)
    for (x, y, bw, bh), testo, colore in riquadri:
        if not testo:
            continue
        l, t, r, b = d.textbbox((0, 0), testo, font=f)
        x0, y1 = x + spessore + 2, y + bh - spessore - 2
        y0 = y1 - (b - t) - mis(8)
        d.rounded_rectangle([x0, y0, x0 + (r - l) + mis(12), y1], radius=mis(5), fill=colore)
        d.text((x0 + mis(6) - l, y0 + mis(4) - t), testo, font=f, fill=SFONDO)
    return foto


def immagine_badge(testo: str, fondo: str | None, colore: str) -> ImageTk.PhotoImage:
    """Cerchietto con il numero del passo (o la spunta se il passo è fatto), disegnato liscio con PIL."""
    d, k = mis(28, 24), 4  # disegno 4 volte più grande e poi riduco: bordi senza scalini
    img = Image.new("RGBA", (d * k, d * k), (0, 0, 0, 0))
    dr = ImageDraw.Draw(img)
    if fondo:
        dr.ellipse([k, k, d * k - k, d * k - k], fill=fondo)
    else:
        dr.ellipse([k, k, d * k - k, d * k - k], outline=colore, width=2 * k)
    if testo == "ok":
        punti = [(0.30 * d * k, 0.52 * d * k), (0.44 * d * k, 0.66 * d * k), (0.71 * d * k, 0.36 * d * k)]
        dr.line(punti, fill=colore, width=int(0.11 * d * k), joint="curve")
    else:
        dr.text((d * k / 2, d * k / 2), testo, font=font_pil(int(0.55 * d * k)), fill=colore, anchor="mm")
    return ImageTk.PhotoImage(img.resize((d, d), Image.LANCZOS))


def salva_foto_finestra(finestra: tk.Misc, percorso: str) -> None:
    """Foto della finestra con mss (l'istanza mss è creata e usata qui, nel thread di Tk)."""
    finestra.update_idletasks()
    zona = {
        "left": finestra.winfo_rootx(),
        "top": finestra.winfo_rooty(),
        "width": finestra.winfo_width(),
        "height": finestra.winfo_height(),
    }
    with MSS() as sct:
        salva_png(grab(sct, zona), percorso)


# ---------------------------------------------------------------- pezzi dell'interfaccia


def etichetta(parent: tk.Misc, testo: str = "", font: str = "testo", colore: str = TESTO, **kw) -> tk.Label:
    """Una scritta sullo stesso sfondo del contenitore."""
    return tk.Label(parent, text=testo, font=FONT[font], fg=colore, bg=parent.cget("bg"), bd=0, **kw)


def pulsante(parent: tk.Misc, testo: str, comando, tipo: str = "secondario", grande: bool = False) -> tk.Button:
    """Pulsante piatto: "primario" (oro), "secondario" (verde chiaro) o "link" (solo testo oro)."""
    if tipo == "primario":
        fondo, fondo_sopra, colore, colore_sopra = ORO, ORO_CHIARO, SU_ORO, SU_ORO
    elif tipo == "link":
        fondo = fondo_sopra = parent.cget("bg")
        colore, colore_sopra = ORO, ORO_CHIARO
    else:
        fondo, fondo_sopra, colore, colore_sopra = PANNELLO_CHIARO, BORDO, TESTO, TESTO
    b = tk.Button(
        parent, text=testo, command=comando, font=FONT["grande" if grande else "titolo"],
        bg=fondo, fg=colore, activebackground=fondo_sopra, activeforeground=colore_sopra,
        relief="flat", bd=0, highlightthickness=0, takefocus=0, cursor="hand2",
        padx=mis(28, 20) if grande else mis(14, 10), pady=mis(12, 8) if grande else mis(6, 4),
    )
    # colore diverso quando il mouse ci passa sopra
    b.bind("<Enter>", lambda _e: b.config(bg=fondo_sopra, fg=colore_sopra))
    b.bind("<Leave>", lambda _e: b.config(bg=fondo, fg=colore))
    return b


def cornice(parent: tk.Misc, **kw) -> tk.Frame:
    """Pannello leggermente più chiaro dello sfondo, con un bordo sottile."""
    return tk.Frame(parent, bg=PANNELLO, highlightthickness=1, highlightbackground=BORDO,
                    highlightcolor=BORDO, **kw)


def rettangolo_arrotondato(c: tk.Canvas, x1, y1, x2, y2, r, **kw) -> None:
    punti = [x1 + r, y1, x2 - r, y1, x2, y1, x2, y1 + r, x2, y2 - r, x2, y2,
             x2 - r, y2, x1 + r, y2, x1, y2, x1, y2 - r, x1, y1 + r, x1, y1]
    c.create_polygon(punti, smooth=True, **kw)


def disegna_carta(c: tk.Canvas, x, y, valore: str | None, sbagliata: bool = False, al_centro: bool = True) -> None:
    """Una piccola carta crema con il valore ("?" arancione se non letta, bordo rosso se sbagliata)."""
    cw, ch = mis(42, 34), mis(58, 46)
    contorno, spessore = (ROSSO, 3) if sbagliata else ("#CFC8B8", 1)
    rettangolo_arrotondato(c, x, y, x + cw, y + ch, mis(7, 5), fill=CARTA if valore else ARANCIO,
                           outline=contorno, width=spessore)
    if al_centro:
        c.create_text(x + cw / 2, y + ch / 2, text=valore or "?", font=FONT["grande"], fill=SU_ORO)
    else:  # carte sovrapposte: il valore nell'angolo, come sulle carte vere
        c.create_text(x + mis(4), y + mis(2), text=valore or "?", anchor="nw", font=FONT["titolo"], fill=SU_ORO)


def disegna_tavolino(c: tk.Canvas, mani: list, banco: str | None,
                     attese: list[str] | None = None, atteso_banco: str | None = None) -> None:
    """Le carte lette come piccole carte: a sinistra le tue (con il totale), a destra il banco."""
    c.delete("all")
    larghezza = int(c.cget("width"))
    cw, ch, spazio = mis(42, 34), mis(58, 46), mis(6, 5)
    y = mis(22, 18)
    xb = larghezza - 2 * cw - spazio  # dove iniziano le carte del banco
    c.create_text(0, 0, text="LE TUE CARTE", anchor="nw", font=FONT["sezione"], fill=TESTO_TENUE)
    c.create_text(xb, 0, text="BANCO", anchor="nw", font=FONT["sezione"], fill=TESTO_TENUE)

    # banco: la carta scoperta e quella coperta
    if banco:
        disegna_carta(c, xb, y, banco, sbagliata=atteso_banco is not None and banco != atteso_banco)
    else:
        rettangolo_arrotondato(c, xb, y, xb + cw, y + ch, mis(7, 5), fill="", outline=BORDO, width=2)
    x2 = xb + cw + spazio
    rettangolo_arrotondato(c, x2, y, x2 + cw, y + ch, mis(7, 5), fill=DORSO, outline="#6E2020")
    rettangolo_arrotondato(c, x2 + 4, y + 4, x2 + cw - 4, y + ch - 4, mis(5, 4), fill="", outline="#B5544F")

    # giocatore
    if not any(mani):
        for i in range(2):
            x = i * (cw + spazio)
            rettangolo_arrotondato(c, x, y, x + cw, y + ch, mis(7, 5), fill="", outline=BORDO, width=2)
        return
    una_mano = len(mani) == 1
    n = sum(len(m) for m in mani)
    salto = mis(14, 10)  # spazio in più tra due mani dopo uno Split
    posto = xb - mis(20, 14) - (mis(78, 64) if una_mano else 0) - salto * (len(mani) - 1)
    passo = min(cw + spazio, (posto - cw) / max(1, n - 1))
    x, k = 0.0, 0
    for i, mano in enumerate(mani):
        if i:
            x += salto
        for carta in mano:
            sbagliata = attese is not None and (k >= len(attese) or carta != attese[k])
            disegna_carta(c, x, y, carta, sbagliata, al_centro=passo >= cw)
            x += passo
            k += 1
    if una_mano and all(mani[0]):
        totale, morbida = valuta_mano(mani[0])
        testo = f"= {'soft ' if morbida else ''}{totale}"
        c.create_text(x - passo + cw + mis(12, 8), y + ch / 2, text=testo, anchor="w", font=FONT["titolo"], fill=TESTO)


class SchedaConsiglio(tk.Frame):
    """La "card" del consiglio, uguale nelle due viste: carte lette, mossa, EV, spiegazione e
    tabella con l'EV di tutte le mosse. Con con_verifica=True mostra anche il confronto con
    le carte e la mossa giuste di eval_set."""

    def __init__(self, parent: tk.Misc, larghezza: int, con_verifica: bool = False):
        super().__init__(parent, bg=PANNELLO, width=larghezza, highlightthickness=1, highlightbackground=BORDO)
        self.pack_propagate(False)
        self.con_verifica = con_verifica
        margine = mis(20, 14)
        L = self.L = larghezza - 2 * margine - 2  # larghezza utile
        d = tk.Frame(self, bg=PANNELLO)
        d.pack(fill="both", expand=True, padx=margine, pady=mis(16, 10))

        riga = tk.Frame(d, bg=PANNELLO)
        riga.pack(fill="x")
        self.l_titolo = etichetta(riga, "", "titolo")
        self.l_titolo.pack(side="left")
        self.l_ms = etichetta(riga, "", "piccolo", TESTO_TENUE)
        self.l_ms.pack(side="right")

        self.tavolino = tk.Canvas(d, width=L, height=mis(22, 18) + mis(58, 46) + 4, bg=PANNELLO,
                                  highlightthickness=0, bd=0)
        self.tavolino.pack(anchor="w", pady=(mis(10, 6), 0))
        if con_verifica:
            self.l_verifica_carte = etichetta(d, "", "piccolo", TESTO_TENUE, anchor="w", justify="left", wraplength=L)
            self.l_verifica_mossa = etichetta(d, "", "piccolo", TESTO_TENUE, anchor="w", justify="left", wraplength=L)
            self.l_verifica_carte.pack(fill="x", pady=(mis(8, 4), 0))
            self.l_verifica_mossa.pack(fill="x")
        tk.Frame(d, bg=BORDO, height=1).pack(fill="x", pady=mis(14, 7))

        # blocco del consiglio (mossa, EV, spiegazione, tabella)
        fc = self.f_consiglio = tk.Frame(d, bg=PANNELLO)
        etichetta(fc, "MOSSA CONSIGLIATA", "sezione", TESTO_TENUE).pack(anchor="w")
        self.l_mossa = etichetta(fc, "", "mossa", anchor="w", justify="left", wraplength=L)
        self.l_mossa.pack(fill="x")
        self.l_parole = etichetta(fc, "", "titolo", anchor="w", justify="left", wraplength=L)
        self.l_parole.pack(fill="x")
        fe = tk.Frame(fc, bg=PANNELLO)
        fe.pack(fill="x", pady=(mis(14, 7), 0))
        etichetta(fe, "VALORE ATTESO (EV)", "sezione", TESTO_TENUE).pack(anchor="w")
        riga_ev = tk.Frame(fe, bg=PANNELLO)
        riga_ev.pack(fill="x")
        self.l_ev = etichetta(riga_ev, "", "grande")
        self.l_ev.pack(side="left")
        self.l_ev_frase = etichetta(riga_ev, "", "piccolo", TESTO_TENUE, justify="left", wraplength=L - mis(100, 80))
        self.l_ev_frase.pack(side="left", padx=(mis(12, 8), 0))
        self.l_spieg = etichetta(fc, "", "testo", TESTO_TENUE, anchor="w", justify="left", wraplength=L)
        self.l_spieg.pack(fill="x", pady=(mis(10, 5), 0))
        self.l_sez_tabella = etichetta(fc, "TUTTE LE MOSSE (EV PER 1 € PUNTATO)", "sezione", TESTO_TENUE)
        self.l_sez_tabella.pack(anchor="w", pady=(mis(14, 7), mis(4, 2)))
        self.f_tabella = tk.Frame(fc, bg=PANNELLO)
        self.f_tabella.pack(fill="x")

        # blocco degli stati (in attesa, lettura incerta, nessuna carta…)
        fs = self.f_stato = tk.Frame(d, bg=PANNELLO)
        self.l_stato_titolo = etichetta(fs, "", "grande", anchor="w", justify="left", wraplength=L)
        self.l_stato_titolo.pack(fill="x")
        self.l_stato_testo = etichetta(fs, "", "testo", TESTO_TENUE, anchor="w", justify="left", wraplength=L)
        self.l_stato_testo.pack(fill="x", pady=(mis(6, 3), 0))

    # ---- stati senza consiglio

    def mostra_stato(self, titolo: str, testo: str, colore: str = TESTO, lettura=None,
                     intestazione: str | None = None) -> None:
        if intestazione is not None:
            self.l_titolo.config(text=intestazione)
            self.l_ms.config(text="")
        if lettura is None:
            disegna_tavolino(self.tavolino, [], None)
            if self.con_verifica:
                self.l_verifica_carte.config(text="")
                self.l_verifica_mossa.config(text="")
        self.f_consiglio.pack_forget()
        self.f_stato.pack(fill="x")
        self.l_stato_titolo.config(text=titolo, fg=colore)
        self.l_stato_testo.config(text=testo)

    # ---- lettura con consiglio

    def mostra_lettura(self, lettura, ms: float | None = None, titolo: str | None = None,
                       campione: dict | None = None) -> None:
        if titolo is not None:
            self.l_titolo.config(text=titolo)
        self.l_ms.config(text=f"letta in {ms:.0f} ms" if ms is not None else "")
        attese = campione["carte_giocatore"] if campione else None
        atteso_banco = campione["carta_banco"] if campione else None
        disegna_tavolino(self.tavolino, lettura.mani, lettura.banco, attese, atteso_banco)
        if self.con_verifica:
            self.mostra_verifica(lettura, campione)

        if lettura.incerta:
            self.mostra_stato("Lettura incerta", "Una carta non è stata riconosciuta (\"?\"): muovi meno la "
                              "finestra del gioco o controlla la zona.", ARANCIO, lettura)
            return
        cs = consigli(lettura)
        if not cs:
            self.mostra_stato("In attesa delle carte…", "Servono almeno 2 carte tue e la carta scoperta "
                              "del banco.", TESTO, lettura)
            return
        self.mostra_consiglio(cs, lettura.banco)

    def mostra_consiglio(self, cs: list, banco: str) -> None:
        self.f_stato.pack_forget()
        self.f_consiglio.pack(fill="x")
        mano, r = cs[0]
        if len(cs) == 1:
            scritta, frase, colore = STILE_MOSSE.get(r["mossa"], (r["mossa"].upper(), r["mossa"], COLORI.get(r["mossa"], TESTO)))
            self.l_mossa.config(text=scritta, fg=colore, font=FONT["mossa"])
            self.l_parole.config(text=frase)
            self.l_spieg.config(text=r["spiegazione"])
        else:  # dopo uno Split: un consiglio per mano (scritta più piccola, altrimenti non ci sta)
            scritte = [STILE_MOSSE.get(x["mossa"], (x["mossa"].upper(), x["mossa"], TESTO)) for _, x in cs]
            self.l_mossa.config(text="   ".join(f"M{i + 1} {s[0]}" for i, s in enumerate(scritte)),
                                fg=TESTO, font=FONT["grande"])
            self.l_parole.config(text="\n".join(f"Mano {i + 1}: {s[1]}" for i, s in enumerate(scritte)))
            self.l_spieg.config(text="\n".join(f"Mano {i + 1}: {x['spiegazione']}" for i, (_, x) in enumerate(cs)))

        # EV della mossa consigliata (della mano 1 dopo uno Split)
        ev = calcola_ev(mano, banco)["ev_azioni"] if r["mossa"] in NOMI else {}
        if r["mossa"] in ev:
            valore = ev[r["mossa"]]
        elif r.get("ev") is not None:  # Blackjack!
            valore = r["ev"]
        else:  # Sballato
            valore = -1.0
        self.l_ev.config(text=euro(valore), fg=VERDE if valore > 0.005 else ROSSO_CHIARO if valore < -0.005 else TESTO)
        frase = frase_ev(valore) + (" (mano 1)" if len(cs) > 1 else "")
        if valore < -0.005 and len(ev) > 1:
            frase += ": le altre mosse perdono di più"
        self.l_ev_frase.config(text=frase)
        self.mostra_tabella(ev, r["mossa"])

    def mostra_tabella(self, ev: dict, consigliata: str) -> None:
        """Una riga per mossa, dalla migliore alla peggiore; la consigliata è evidenziata e scritta."""
        for w in self.f_tabella.winfo_children():
            w.destroy()
        if not ev:
            self.l_sez_tabella.pack_forget()
            return
        self.l_sez_tabella.pack(anchor="w", pady=(mis(14, 7), mis(4, 2)), before=self.f_tabella)
        for mossa, valore in sorted(ev.items(), key=lambda kv: -kv[1]):
            scelta = mossa == consigliata
            riga = tk.Frame(self.f_tabella, bg=PANNELLO_CHIARO if scelta else PANNELLO)
            riga.pack(fill="x", pady=1)
            etichetta(riga, NOMI.get(mossa, mossa), "titolo" if scelta else "testo",
                      TESTO if scelta else TESTO_TENUE).pack(side="left", padx=mis(10, 6), pady=mis(3, 1))
            if scelta:
                etichetta(riga, "CONSIGLIATA", "sezione", ORO).pack(side="right", padx=mis(10, 6))
            colore = VERDE if valore > 0.005 else ROSSO_CHIARO if valore < -0.005 else TESTO
            etichetta(riga, f"{valore:+.3f}".replace(".", ","), "titolo" if scelta else "testo",
                      colore).pack(side="right", padx=mis(10, 6))

    def mostra_verifica(self, lettura, campione: dict | None) -> None:
        if campione is None:
            self.l_verifica_carte.config(text="Immagine fuori da eval_set: non conosco le carte giuste.", fg=TESTO_TENUE)
            self.l_verifica_mossa.config(text="")
            return
        e = confronta(lettura, campione)
        attese = f"{' '.join(campione['carte_giocatore'])} contro {campione['carta_banco']}"
        if e["giocatore_ok"] and e["banco_ok"]:
            self.l_verifica_carte.config(text=f"✓ Carte giuste ({attese})", fg=VERDE)
        else:
            self.l_verifica_carte.config(text=f"✗ Carte sbagliate: erano {attese}", fg=ROSSO_CHIARO)
        m = campione["mossa_corretta"]
        if e["mossa_ok"]:
            self.l_verifica_mossa.config(text=f"✓ Mossa giusta ({NOMI.get(m, m)})", fg=VERDE)
        else:
            self.l_verifica_mossa.config(
                text=f"✗ Mossa sbagliata: era {NOMI.get(m, m)}, dalle carte lette {e['mossa'] or 'nessuna'}",
                fg=ROSSO_CHIARO)


# ---------------------------------------------------------------- thread di lavoro


def leggi_con_tempo(img: np.ndarray, clf) -> tuple:
    t0 = time.perf_counter()
    lettura = leggi_tavolo(img, clf)
    return lettura, (time.perf_counter() - t0) * 1000


def ciclo_di_lavoro(lavori: queue.Queue, risultati: queue.Queue) -> None:
    """Gira nel thread di lavoro: esegue un lavoro alla volta e mette il risultato in `risultati`.

    Ogni lavoro produce esattamente UN risultato finale (o un "errore"); "stato" e
    "progresso" sono solo messaggi intermedi.
    """
    clf = None
    sct = None  # istanza mss creata qui dentro: mss non va condivisa tra thread
    while True:
        lavoro = lavori.get()
        tipo = lavoro[0]
        try:
            if tipo != "carica" and clf is None:
                raise RuntimeError("il modello non è caricato")

            if tipo == "carica":
                risultati.put(("stato", "Carico il modello… (TensorFlow, circa 15 secondi)"))
                clf = Classificatore(os.path.join(QUI, "templates"))
                if not clf.pronto:
                    raise RuntimeError("nessun classificatore trovato (manca classifier/?)")
                risultati.put(("stato", "Carico il modello… prima lettura di prova"))
                leggi_tavolo(leggi_immagine(lavoro[1]), clf)  # la prima lettura è lenta: la faccio ora
                risultati.put(("pronto", None))

            elif tipo == "leggi_file":
                _, percorso, campione = lavoro
                img = leggi_immagine(percorso)
                lettura, ms = leggi_con_tempo(img, clf)
                risultati.put(("lettura_file", (img, lettura, ms, campione, percorso)))

            elif tipo == "prova_tutte":
                campioni = lavoro[1]
                esiti = []
                t0 = time.perf_counter()
                for i, c in enumerate(campioni, start=1):
                    risultati.put(("progresso", (i, len(campioni), c["nome"])))
                    try:
                        lettura, ms = leggi_con_tempo(leggi_immagine(c["percorso"]), clf)
                        esito = confronta(lettura, c)
                        esito.update(testo=testo_mani(lettura), banco=lettura.banco, errore=None)
                    except Exception as e:  # una mano rotta non ferma le altre
                        esito = {"giuste": 0, "totale": len(c["carte_giocatore"]) + 1, "giocatore_ok": False,
                                 "banco_ok": False, "mossa": None, "mossa_ok": False, "testo": "-",
                                 "banco": None, "errore": str(e)}
                    esito.update(id=c["id"], nome=c["nome"], campione=c)
                    esiti.append(esito)
                risultati.put(("riepilogo", (esiti, time.perf_counter() - t0)))

            elif tipo == "cattura":
                if sct is None:
                    sct = MSS()
                img = grab(sct, lavoro[1])
                lettura, ms = leggi_con_tempo(img, clf)
                risultati.put(("frame", (img, lettura, ms)))

        except Exception as e:
            risultati.put(("errore", (tipo, f"{type(e).__name__}: {e}")))


# ---------------------------------------------------------------- finestra principale


class App:
    def __init__(self, root: tk.Tk, usa_config: bool = True):
        self.root = root
        self.campioni = carica_campioni()

        # comunicazione con il thread di lavoro
        self.lavori: queue.Queue = queue.Queue()
        self.risultati: queue.Queue = queue.Queue()
        self.in_corso = 0  # lavori mandati e non ancora finiti
        self.pronto = False
        self.errore_modello: str | None = None

        # vista "Prova senza gioco"
        self.ultimo_letto: str | None = None  # id della mano mostrata (per l'autotest)
        self.riepilogo: dict | None = None
        self.prova_in_corso = False  # "Prova tutte" già mandato e non ancora finito

        # vista "Dal vivo"
        self.regione: dict | None = None
        self.origine_zona = ""
        self.dal_vivo = False  # la lettura sta girando
        self.in_pausa = False  # fermata con "Pausa"
        self.id_timer = None
        self.candidata, self.conta, self.mostrata, self.lettura_stabile = None, 0, None, None
        self.ms_stabile = 0.0
        self.ultimo_frame: np.ndarray | None = None
        self.n_frame = 0
        self.t_ultime_carte = 0.0  # quando ho visto delle carte l'ultima volta
        self.chiave_scheda = None  # cosa mostra la card dal vivo (per non ridisegnarla a ogni frame)
        self.overlay: subprocess.Popen | None = None  # processo di table_eye.py, se aperto
        self.disegni: dict = {}  # ultima immagine di ogni anteprima, per ridisegnarla se cambia misura

        # finestra della mano finta
        self.finta: tk.Toplevel | None = None
        self.indice_finta = 0
        self.zona_da_finta = False

        root.title("Table Eye — coach di blackjack")
        larghezza, altezza = imposta_misure(root)
        root.geometry(f"{larghezza}x{altezza}+5+5")
        root.minsize(min(mis(980), larghezza), min(mis(560), altezza))
        root.configure(bg=SFONDO)
        root.protocol("WM_DELETE_WINDOW", self.chiudi)
        root.report_callback_exception = self.errore_tk
        self.badge = {
            "1": immagine_badge("1", ORO, SU_ORO),
            "2": immagine_badge("2", ORO, SU_ORO),
            "2 dopo": immagine_badge("2", None, TESTO_TENUE),
            "ok": immagine_badge("ok", VERDE, SFONDO),
        }
        stile = ttk.Style(root)  # solo per la barra di scorrimento della lista, in tinta col tema
        stile.theme_use("clam")
        stile.configure("Scura.Vertical.TScrollbar", troughcolor=PANNELLO, background=PANNELLO_CHIARO,
                        bordercolor=PANNELLO, lightcolor=PANNELLO_CHIARO, darkcolor=PANNELLO_CHIARO,
                        arrowcolor=TESTO_TENUE, gripcount=0)
        stile.map("Scura.Vertical.TScrollbar", background=[("active", BORDO)])

        self.crea_testata()
        self.crea_piede()
        self.corpo = tk.Frame(root, bg=SFONDO)
        self.corpo.pack(fill="both", expand=True)
        self.crea_vista_dal_vivo()
        self.crea_vista_prova()
        self.mostra_vista("vivo")
        if usa_config:
            self.carica_config()
        self.aggiorna_passi()

        threading.Thread(target=ciclo_di_lavoro, args=(self.lavori, self.risultati), daemon=True).start()
        self.manda(("carica", self.campioni[0]["percorso"]))
        root.after(50, self.controlla_risultati)

    # ---------------------------------------------------------------- costruzione dell'interfaccia

    def crea_testata(self) -> None:
        t = tk.Frame(self.root, bg=TESTATA)
        t.pack(side="top", fill="x")
        logo = tk.Frame(t, bg=TESTATA)
        logo.pack(side="left", padx=mis(18, 12), pady=mis(10, 6))
        etichetta(logo, "♠", "grande", ORO).pack(side="left")
        etichetta(logo, "Table Eye", "grande").pack(side="left", padx=(mis(6), mis(12)))
        etichetta(logo, "coach di blackjack", "piccolo", TESTO_TENUE).pack(side="left", pady=(mis(5), 0))

        self.schede = {}
        for chiave, testo in (("prova", "Prova senza gioco"), ("vivo", "Dal vivo")):  # da destra
            f = tk.Frame(t, bg=TESTATA)
            f.pack(side="right", fill="y", padx=(0, mis(18, 12) if chiave == "prova" else mis(4)))
            l = etichetta(f, testo, "titolo", TESTO_TENUE, padx=mis(14, 10), cursor="hand2")
            l.pack(fill="y", expand=True)
            riga = tk.Frame(f, bg=TESTATA, height=mis(3))
            riga.pack(fill="x", side="bottom")
            l.bind("<Button-1>", lambda _e, k=chiave: self.mostra_vista(k))
            l.bind("<Enter>", lambda _e, l=l: l.config(fg=TESTO))
            l.bind("<Leave>", lambda _e, k=chiave, l=l: l.config(fg=ORO if self.vista == k else TESTO_TENUE))
            self.schede[chiave] = (l, riga)

    def crea_piede(self) -> None:
        p = tk.Frame(self.root, bg=TESTATA)
        p.pack(side="bottom", fill="x")
        self.l_vantaggio = etichetta(p, "♠  " + testo_vantaggio_banco(), "sezione", ROSSO_CHIARO)
        self.l_vantaggio.pack(side="left", padx=mis(18, 12), pady=mis(6, 4))
        self.l_stato = etichetta(p, "Avvio…", "piccolo", TESTO_TENUE, anchor="e")
        self.l_stato.pack(side="right", fill="x", expand=True, padx=mis(18, 12))
        self.id_stato = None

    def crea_anteprima(self, parent: tk.Misc, titolo: str) -> tuple[tk.Frame, tk.Frame, tk.Label]:
        """Pannello con l'immagine (zona catturata o screenshot) e la legenda dei colori."""
        area = cornice(parent)
        testa = tk.Frame(area, bg=PANNELLO)
        testa.pack(fill="x", padx=mis(16, 10), pady=(mis(12, 7), 0))
        etichetta(testa, titolo, "sezione", TESTO_TENUE).pack(side="left")
        for testo, colore in (("giocatore", BLU), ("banco", ORO)):
            etichetta(testa, testo, "piccolo", TESTO_TENUE).pack(side="right", padx=(0, mis(10)))
            etichetta(testa, "■", "piccolo", colore).pack(side="right", padx=(0, mis(3)))
        tela = tk.Frame(area, bg=PANNELLO)
        tela.pack(fill="both", expand=True)
        immagine = tk.Label(tela, bg=PANNELLO, bd=0)
        tela.bind("<Configure>", lambda _e, t=tela: self.ridisegna_dopo(t))
        return area, tela, immagine

    def crea_vista_dal_vivo(self) -> None:
        v = self.vista_vivo = tk.Frame(self.corpo, bg=SFONDO)
        m = mis(16, 10)

        # barra dei due passi
        barra = cornice(v)
        barra.pack(fill="x", padx=m, pady=(m, mis(12, 8)))
        dentro = tk.Frame(barra, bg=PANNELLO)
        dentro.pack(fill="x", padx=mis(14, 10), pady=mis(10, 6))

        self.l_badge1 = tk.Label(dentro, bg=PANNELLO, bd=0)
        self.l_badge1.pack(side="left")
        p1 = tk.Frame(dentro, bg=PANNELLO)
        p1.pack(side="left", padx=(mis(10, 7), 0))
        etichetta(p1, "Scegli la zona del gioco", "titolo").pack(anchor="w")
        self.l_zona = etichetta(p1, "", "piccolo", TESTO_TENUE, anchor="w", width=30)
        self.l_zona.pack(anchor="w")

        etichetta(dentro, "›", "grande", BORDO).pack(side="left", padx=mis(16, 10))

        self.l_badge2 = tk.Label(dentro, bg=PANNELLO, bd=0)
        self.l_badge2.pack(side="left")
        p2 = tk.Frame(dentro, bg=PANNELLO)
        p2.pack(side="left", padx=(mis(10, 7), 0))
        etichetta(p2, "Leggo le carte da solo", "titolo").pack(anchor="w")
        r2 = tk.Frame(p2, bg=PANNELLO)
        r2.pack(anchor="w")
        self.l_punto = etichetta(r2, "●", "piccolo", TESTO_TENUE)
        self.l_punto.pack(side="left")
        self.l_info_vivo = etichetta(r2, "", "piccolo", TESTO_TENUE, anchor="w", width=30)
        self.l_info_vivo.pack(side="left", padx=(mis(4), 0))
        self.b_pausa = pulsante(dentro, "Pausa", self.pausa_riprendi)

        # azioni secondarie, a destra (le prime due solo quando c'è una zona)
        self.b_overlay = pulsante(dentro, "Overlay sul gioco", self.apri_overlay)
        self.b_overlay.pack(side="right")
        self.b_salva = pulsante(dentro, "Salva frame", self.salva_frame)
        self.b_cambia = pulsante(dentro, "Cambia zona", self.scegli_zona)

        # contenuto: anteprima al centro, consiglio a destra
        cont = tk.Frame(v, bg=SFONDO)
        cont.pack(fill="both", expand=True, padx=m, pady=(0, m))
        self.scheda_vivo = SchedaConsiglio(cont, mis(390, 330))
        self.scheda_vivo.pack(side="right", fill="y")
        self.scheda_vivo.l_titolo.config(text="Consiglio")
        area, self.tela_vivo, self.l_img_vivo = self.crea_anteprima(cont, "COSA VEDE TABLE EYE")
        area.pack(side="left", fill="both", expand=True, padx=(0, mis(12, 8)))

        # passo 1, quando non c'è ancora una zona: il pulsante oro grande al centro
        fv = self.f_vuoto = tk.Frame(self.tela_vivo, bg=PANNELLO)
        etichetta(fv, "Apri il gioco di blackjack sullo schermo", "grande").pack()
        etichetta(fv, "poi indica a Table Eye dove sono le carte: il resto lo fa da solo.", "testo",
                  TESTO_TENUE).pack(pady=(mis(4), 0))
        self.b_zona_grande = pulsante(fv, "Scegli la zona del gioco", self.scegli_zona, "primario", grande=True)
        self.b_zona_grande.pack(pady=(mis(22, 14), mis(8)))
        etichetta(fv, "Trascina un rettangolo attorno al tavolo verde con le carte, poi premi INVIO.",
                  "piccolo", TESTO_TENUE).pack()
        tk.Frame(fv, bg=BORDO, height=1, width=mis(260)).pack(pady=mis(22, 12))
        pulsante(fv, "Non hai il gioco aperto? Prova con una mano finta  ›", self.apri_mano_finta,
                 "link").pack()

    def crea_vista_prova(self) -> None:
        v = self.vista_prova = tk.Frame(self.corpo, bg=SFONDO)
        m = mis(16, 10)
        cont = tk.Frame(v, bg=SFONDO)
        cont.pack(fill="both", expand=True, padx=m, pady=m)

        # colonna di sinistra: lista delle mani e pulsanti
        larghezza = mis(300, 250)
        sinistra = cornice(cont, width=larghezza)
        sinistra.pack(side="left", fill="y")
        sinistra.pack_propagate(False)
        d = tk.Frame(sinistra, bg=PANNELLO)
        d.pack(fill="both", expand=True, padx=mis(14, 10), pady=mis(12, 8))
        etichetta(d, "Mani di prova", "titolo").pack(anchor="w")
        etichetta(d, "29 screenshot veri del gioco (eval_set). Clicca una mano per leggerla.", "piccolo",
                  TESTO_TENUE, justify="left", wraplength=larghezza - mis(32)).pack(anchor="w", pady=(0, mis(8, 4)))

        # in basso (impacchettati prima della lista, così restano sempre visibili)
        pulsante(d, "Mano finta: prova il dal vivo", self.apri_mano_finta).pack(side="bottom", fill="x", pady=(mis(6, 4), 0))
        pulsante(d, "Apri un'altra immagine…", self.apri_immagine).pack(side="bottom", fill="x", pady=(mis(6, 4), 0))
        self.b_prova_tutte = pulsante(d, "Prova tutte le 29 mani", self.prova_tutte, "primario")
        self.b_prova_tutte.pack(side="bottom", fill="x", pady=(mis(10, 6), 0))
        box = tk.Frame(d, bg=PANNELLO_CHIARO)
        box.pack(side="bottom", fill="x", pady=(mis(10, 6), 0))
        self.l_riepilogo = etichetta(box, "Nessuna prova fatta", "titolo", anchor="w", justify="left",
                                     wraplength=larghezza - mis(50))
        self.l_riepilogo.pack(fill="x", padx=mis(10, 8), pady=(mis(8, 5), 0))
        self.l_riepilogo_sotto = etichetta(box, "\"Prova tutte\" legge le 29 mani e conta le carte giuste.",
                                           "piccolo", TESTO_TENUE, anchor="w", justify="left",
                                           wraplength=larghezza - mis(50))
        self.l_riepilogo_sotto.pack(fill="x", padx=mis(10, 8), pady=(0, mis(8, 5)))
        self.t_errori = tk.Text(box, height=3, wrap="word", font=FONT["piccolo"], bg=PANNELLO_CHIARO,
                                fg=ROSSO_CHIARO, bd=0, highlightthickness=0, state="disabled", cursor="arrow")

        f_lista = tk.Frame(d, bg=PANNELLO)
        f_lista.pack(fill="both", expand=True)
        barra = ttk.Scrollbar(f_lista, orient="vertical", style="Scura.Vertical.TScrollbar")
        self.lista = tk.Listbox(f_lista, font=FONT["testo"], bg=PANNELLO, fg=TESTO, bd=0, highlightthickness=0,
                                selectbackground=ORO, selectforeground=SU_ORO, activestyle="none",
                                exportselection=False, yscrollcommand=barra.set, relief="flat")
        barra.config(command=self.lista.yview)
        barra.pack(side="right", fill="y")
        self.lista.pack(side="left", fill="both", expand=True)
        for c in self.campioni:
            self.lista.insert("end", self.testo_voce(c))
        self.lista.bind("<<ListboxSelect>>", self.clic_sulla_lista)

        # consiglio a destra (lo stesso componente del dal vivo) e screenshot al centro
        self.scheda_prova = SchedaConsiglio(cont, mis(390, 330), con_verifica=True)
        self.scheda_prova.pack(side="right", fill="y")
        self.scheda_prova.mostra_stato("Scegli una mano", "Clicca una mano nella lista a sinistra: qui vedi le "
                                       "carte lette, se sono giuste e la mossa consigliata.", TESTO_TENUE,
                                       intestazione="Consiglio")
        area, self.tela_prova, self.l_img_prova = self.crea_anteprima(cont, "SCREENSHOT")
        area.pack(side="left", fill="both", expand=True, padx=mis(12, 8))
        self.l_vuoto_prova = etichetta(self.tela_prova, "Scegli una mano dalla lista a sinistra", "testo", TESTO_TENUE)
        self.l_vuoto_prova.place(relx=0.5, rely=0.5, anchor="center")

    def mostra_vista(self, chiave: str) -> None:
        self.vista = chiave
        for k, frame in (("vivo", self.vista_vivo), ("prova", self.vista_prova)):
            if k == chiave:
                frame.pack(fill="both", expand=True)
            else:
                frame.pack_forget()
            l, riga = self.schede[k]
            l.config(fg=ORO if k == chiave else TESTO_TENUE)
            riga.config(bg=ORO if k == chiave else TESTATA)

    # ---------------------------------------------------------------- comunicazione con il worker

    def stato(self, testo: str, importante: bool = False) -> None:
        """Messaggio nella barra in fondo; quelli importanti in oro per qualche secondo."""
        if len(testo) > 110:
            testo = testo[:108] + "…"
        self.l_stato.config(text=testo, fg=ORO if importante else TESTO_TENUE)
        if self.id_stato is not None:
            self.root.after_cancel(self.id_stato)
            self.id_stato = None
        if importante:
            self.id_stato = self.root.after(6000, lambda: self.l_stato.config(fg=TESTO_TENUE))

    def manda(self, lavoro: tuple) -> None:
        self.in_corso += 1
        self.lavori.put(lavoro)

    def controlla_risultati(self) -> None:
        """Chiamata ogni 50 ms dal thread di Tk: prende i risultati del worker e aggiorna la finestra."""
        try:
            while True:
                tipo, dati = self.risultati.get_nowait()
                if tipo not in ("stato", "progresso"):
                    self.in_corso -= 1
                try:
                    self.gestisci(tipo, dati)
                except Exception as e:
                    traceback.print_exc()
                    self.stato(f"Errore nell'interfaccia: {type(e).__name__}: {e}", True)
        except queue.Empty:
            pass
        self.root.after(50, self.controlla_risultati)

    def gestisci(self, tipo: str, dati) -> None:
        if tipo == "stato":
            self.stato(dati)
        elif tipo == "progresso":
            i, n, nome = dati
            self.l_riepilogo.config(text=f"Provo le mani… {i}/{n}", fg=TESTO)
            self.l_riepilogo_sotto.config(text=f"Sto leggendo {nome}")
        elif tipo == "pronto":
            self.pronto = True
            self.stato("Modello pronto")
            self.aggiorna_passi()
        elif tipo == "lettura_file":
            self.mostra_lettura_file(*dati)
        elif tipo == "riepilogo":
            self.prova_in_corso = False
            self.mostra_riepilogo(*dati)
        elif tipo == "frame":
            self.nuovo_frame(*dati)
        elif tipo == "errore":
            lavoro, messaggio = dati
            if lavoro == "carica":
                self.errore_modello = messaggio
                self.stato(f"Il modello non si carica: {messaggio}", True)
                self.aggiorna_passi()
            elif lavoro == "cattura":
                self.stato(f"Errore nella cattura dello schermo: {messaggio}", True)
            else:
                if lavoro == "prova_tutte":
                    self.prova_in_corso = False
                    self.l_riepilogo.config(text="Prova interrotta da un errore", fg=ROSSO_CHIARO)
                self.stato(f"Errore ({lavoro}): {messaggio}", True)

    def errore_tk(self, tipo, valore, traccia) -> None:
        """Un'eccezione in un pulsante non fa cadere l'app: la mostra nella barra in fondo."""
        traceback.print_exception(tipo, valore, traccia)  # dettagli nella console, per chi corregge
        self.stato(f"Errore: {tipo.__name__}: {valore}", True)

    # ---------------------------------------------------------------- anteprime

    def mostra_immagine(self, tela: tk.Frame, etichetta_img: tk.Label, img: np.ndarray, lettura) -> None:
        """Disegna l'immagine con i riquadri al centro della tela, grande quanto ci sta."""
        self.disegni[str(tela)] = (etichetta_img, img, lettura)
        w, h = tela.winfo_width() - mis(24), tela.winfo_height() - mis(24)
        if w < 100 or h < 100:  # tela non ancora disegnata
            w, h = 500, 640
        foto = ImageTk.PhotoImage(disegna_lettura(img, lettura, w, h))
        etichetta_img.config(image=foto)
        etichetta_img.image = foto  # tengo un riferimento, altrimenti Python la cancella
        etichetta_img.place(relx=0.5, rely=0.5, anchor="center")

    def ridisegna_dopo(self, tela: tk.Frame) -> None:
        """La finestra ha cambiato misura: ridisegno l'immagine (una volta sola, dopo 150 ms)."""
        if str(tela) not in self.disegni:
            return
        if getattr(tela, "id_ridisegno", None):
            self.root.after_cancel(tela.id_ridisegno)
        tela.id_ridisegno = self.root.after(150, lambda: self.ridisegna(tela))

    def ridisegna(self, tela: tk.Frame) -> None:
        tela.id_ridisegno = None
        if str(tela) in self.disegni:
            etichetta_img, img, lettura = self.disegni[str(tela)]
            self.mostra_immagine(tela, etichetta_img, img, lettura)

    # ---------------------------------------------------------------- vista "Prova senza gioco"

    @staticmethod
    def testo_voce(c: dict, segno: str = "") -> str:
        return f"  {segno}{c['nome']}  ·  {' '.join(c['carte_giocatore'])}  contro {c['carta_banco']}"

    def clic_sulla_lista(self, _evento=None) -> None:
        sel = self.lista.curselection()
        if sel:
            self.seleziona_mano(sel[0])

    def seleziona_mano(self, indice: int) -> None:
        self.lista.selection_clear(0, "end")
        self.lista.selection_set(indice)
        self.lista.see(indice)
        c = self.campioni[indice]
        if self.in_corso:
            self.stato(f"Leggo {c['nome']} appena finisce il lavoro in corso…")
        self.manda(("leggi_file", c["percorso"], c))

    def apri_immagine(self) -> None:
        percorso = filedialog.askopenfilename(
            title="Apri uno screenshot del tavolo",
            initialdir=os.path.join(QUI, "eval_set", "images"),
            filetypes=[("Immagini", "*.png *.jpg *.jpeg *.bmp"), ("Tutti i file", "*.*")],
        )
        if not percorso:
            return
        percorso = os.path.normpath(percorso)
        # se è una mano di eval_set conosco anche le carte attese
        campione = next((c for c in self.campioni if os.path.normcase(c["percorso"]) == os.path.normcase(percorso)), None)
        self.lista.selection_clear(0, "end")
        self.manda(("leggi_file", percorso, campione))

    def mostra_lettura_file(self, img, lettura, ms, campione, percorso) -> None:
        self.l_vuoto_prova.place_forget()
        self.mostra_immagine(self.tela_prova, self.l_img_prova, img, lettura)
        titolo = campione["nome"] if campione else os.path.basename(percorso)
        self.scheda_prova.mostra_lettura(lettura, ms, titolo, campione)
        self.ultimo_letto = campione["id"] if campione else None
        self.stato(f"Letta {titolo} in {ms:.0f} ms")

    def prova_tutte(self) -> None:
        if self.prova_in_corso:  # doppio clic: la prova è già in coda
            return
        self.prova_in_corso = True
        self.l_riepilogo.config(text="Provo le mani…", fg=TESTO)
        self.l_riepilogo_sotto.config(text="Aspetto il modello…" if not self.pronto else "")
        self.manda(("prova_tutte", self.campioni))

    def mostra_riepilogo(self, esiti: list[dict], secondi: float) -> None:
        carte = sum(e["giuste"] for e in esiti)
        totale = sum(e["totale"] for e in esiti)
        mosse = sum(e["mossa_ok"] for e in esiti)
        self.riepilogo = {"carte": carte, "totale_carte": totale, "mosse": mosse, "mani": len(esiti), "esiti": esiti}
        tutto_ok = carte == totale and mosse == len(esiti)
        self.l_riepilogo.config(text=f"{'✓' if tutto_ok else '✗'} Carte {carte}/{totale}  ·  Mosse {mosse}/{len(esiti)}",
                                fg=VERDE if tutto_ok else ARANCIO)
        self.l_riepilogo_sotto.config(text=f"{len(esiti)} mani in {secondi:.1f} s "
                                           f"({secondi / len(esiti) * 1000:.0f} ms a mano)".replace(".", ","))

        righe = []
        selezionata = self.lista.curselection()  # delete/insert tolgono la selezione: la rimetto dopo
        for i, e in enumerate(esiti):
            ok = e["giocatore_ok"] and e["banco_ok"] and e["mossa_ok"]
            self.lista.delete(i)
            self.lista.insert(i, self.testo_voce(e["campione"], "✓ " if ok else "✗ "))
            self.lista.itemconfig(i, foreground=VERDE if ok else ROSSO_CHIARO)
            if not ok:
                c = e["campione"]
                motivo = f"errore: {e['errore']}" if e["errore"] else (
                    f"lette {e['testo']} contro {e['banco'] or '?'}, mossa {e['mossa'] or '-'} "
                    f"(giuste {' '.join(c['carte_giocatore'])} contro {c['carta_banco']}, {c['mossa_corretta']})"
                )
                righe.append(f"✗ {e['nome']}: {motivo}")
        for i in selezionata:
            self.lista.selection_set(i)
        self.t_errori.config(state="normal")
        self.t_errori.delete("1.0", "end")
        self.t_errori.insert("1.0", "\n".join(righe))
        self.t_errori.config(state="disabled")
        if righe:
            self.t_errori.pack(fill="x", padx=mis(10, 8), pady=(0, mis(8, 5)))
        else:
            self.t_errori.pack_forget()
        self.stato(f"Provate {len(esiti)} mani: carte {carte}/{totale}, mosse {mosse}/{len(esiti)}")

    # ---------------------------------------------------------------- dal vivo: la zona

    def carica_config(self) -> None:
        """La zona scelta l'ultima volta (config.json): la lettura riparte da sola."""
        if not os.path.exists(CONFIG):
            return
        try:
            with open(CONFIG, encoding="utf-8") as f:
                reg = json.load(f)
            self.imposta_zona({k: int(reg[k]) for k in ("left", "top", "width", "height")}, "zona di prima")
        except Exception as e:
            self.stato(f"config.json non valido: {e}", True)

    def imposta_zona(self, reg: dict, origine: str) -> None:
        self.regione = reg
        self.origine_zona = origine
        self.zona_da_finta = False
        self.candidata, self.conta, self.mostrata, self.lettura_stabile = None, 0, None, None
        if not self.in_pausa:
            self.avvia()  # passo 2: la lettura parte da sola
        self.aggiorna_passi()

    def scegli_zona(self) -> None:
        self.ferma()
        self.root.withdraw()  # nascondo la finestra così non copre il gioco nella foto dello schermo
        if self.finta is not None:  # anche la mano finta (è sempre in primo piano)
            self.finta.withdraw()
        self.root.after(400, self.scegli_zona_ora)

    def scegli_zona_ora(self) -> None:
        reg = None
        try:
            reg = seleziona_regione(1)  # finestra OpenCV: blocca finché non si sceglie (thread di Tk)
        except SystemExit as e:  # seleziona_regione esce se la zona è troppo piccola o annullata
            self.stato(f"Zona non scelta: {e}", True)
        except Exception as e:
            self.stato(f"Errore nella scelta della zona: {e}", True)
        finally:
            self.root.deiconify()
            if self.finta is not None:
                self.finta.deiconify()
        if reg:
            self.in_pausa = False
            self.imposta_zona(reg, "scelta a mano, salvata")
            self.stato("Zona salvata in config.json: la lettura è partita")
        elif self.regione is not None and not self.in_pausa:
            self.avvia()  # annullato: riprendo con la zona di prima

    def aggiorna_passi(self) -> None:
        """Aggiorna la barra dei due passi, i pulsanti e la card in base allo stato del dal vivo."""
        c_e_zona = self.regione is not None
        self.l_badge1.config(image=self.badge["ok"] if c_e_zona else self.badge["1"])
        self.l_badge2.config(image=self.badge["2"] if c_e_zona else self.badge["2 dopo"])
        if c_e_zona:
            r = self.regione
            self.l_zona.config(text=f"{r['width']} × {r['height']} px · {self.origine_zona}")
        else:
            self.l_zona.config(text="Nessuna zona: usa il pulsante oro")

        if self.errore_modello:
            punto, info = ROSSO, "Il modello non si è caricato (vedi in basso)"
        elif not c_e_zona:
            punto, info = BORDO, "Parte appena scegli la zona"
        elif self.dal_vivo and not self.pronto:
            punto, info = ARANCIO, "Carico il modello… (circa 15 s)"
        elif self.dal_vivo:
            punto, info = VERDE, "In lettura…"
        else:
            punto, info = ARANCIO, "In pausa"
        self.l_punto.config(fg=punto)
        self.l_info_vivo.config(text=info)
        self.b_pausa.config(text="Riprendi" if self.in_pausa else "Pausa")

        # pulsanti che servono solo quando c'è una zona
        for b, dopo in ((self.b_salva, self.b_overlay), (self.b_cambia, self.b_salva)):
            if c_e_zona:  # da destra: Overlay, Salva frame, Cambia zona
                b.pack(side="right", padx=(0, mis(8, 6)), after=dopo)
            else:
                b.pack_forget()
        if c_e_zona:
            self.b_pausa.pack(side="left", padx=(mis(14, 8), 0))
            self.f_vuoto.place_forget()
        else:
            self.b_pausa.pack_forget()
            self.l_img_vivo.place_forget()
            self.disegni.pop(str(self.tela_vivo), None)
            self.f_vuoto.place(relx=0.5, rely=0.5, anchor="center")
        self.aggiorna_scheda_vivo()

    def aggiorna_scheda_vivo(self) -> None:
        """Sceglie cosa mostra la card del dal vivo; la ridisegna solo se cambia qualcosa."""
        senza_carte = self.n_frame > 0 and time.monotonic() - self.t_ultime_carte > SECONDI_SENZA_CARTE
        if self.regione is None:
            chiave = ("zona",)
        elif self.errore_modello:
            chiave = ("errore",)
        elif not self.pronto:
            chiave = ("modello",)
        elif senza_carte and self.dal_vivo:
            chiave = ("nessuna",)
        elif self.lettura_stabile is None:
            chiave = ("attesa",)
        else:
            chiave = ("lettura", self.lettura_stabile.firma)
        if chiave == self.chiave_scheda:
            return
        self.chiave_scheda = chiave
        s = self.scheda_vivo
        if chiave[0] == "zona":
            s.mostra_stato("Nessuna zona", "Scegli la zona del gioco: il consiglio comparirà qui.", TESTO_TENUE)
        elif chiave[0] == "errore":
            s.mostra_stato("Modello non caricato", self.errore_modello, ROSSO_CHIARO)
        elif chiave[0] == "modello":
            s.mostra_stato("Carico il modello…", "TensorFlow ci mette circa 15 secondi, poi la lettura "
                           "parte da sola.", TESTO)
        elif chiave[0] == "nessuna":
            s.mostra_stato("Nessuna carta trovata", f"Da {SECONDI_SENZA_CARTE} secondi non vedo carte nella zona: "
                           "la zona è giusta? Se serve premi \"Cambia zona\".", ARANCIO)
        elif chiave[0] == "attesa":
            s.mostra_stato("In attesa delle carte…", "Leggo la zona circa 3 volte al secondo: il consiglio "
                           "cambia quando la lettura è stabile.", TESTO)
        else:
            s.mostra_lettura(self.lettura_stabile, self.ms_stabile)

    # ---------------------------------------------------------------- mano finta sullo schermo

    def apri_mano_finta(self, indice: int | None = None) -> None:
        """Apre la finestra con uno screenshot vero, la usa come zona e fa partire la lettura."""
        if indice is not None:
            self.indice_finta = indice
        self.mostra_vista("vivo")
        nuova = self.finta is None
        if nuova:
            top = tk.Toplevel(self.root, bg=SFONDO)
            top.title("Mano finta — Table Eye")
            top.attributes("-topmost", True)
            top.resizable(False, False)
            top.protocol("WM_DELETE_WINDOW", self.chiudi_mano_finta)
            barra = tk.Frame(top, bg=TESTATA)
            barra.pack(fill="x")
            pulsante(barra, "◀", lambda: self.cambia_mano_finta(-1)).pack(side="left", padx=mis(6), pady=mis(6))
            pulsante(barra, "▶", lambda: self.cambia_mano_finta(+1)).pack(side="right", padx=mis(6), pady=mis(6))
            self.l_finta_nome = etichetta(barra, "", "titolo")
            self.l_finta_nome.pack(side="left", fill="x", expand=True)
            etichetta(top, "Gioco finto: Table Eye legge questa immagine", "piccolo", TESTO_TENUE).pack(pady=mis(3))
            # immagine a dimensione reale: niente bordi né margini, così la zona coincide con i pixel
            self.l_finta_img = tk.Label(top, bd=0, highlightthickness=0, padx=0, pady=0, bg=SFONDO)
            self.l_finta_img.pack(anchor="w")
            top.bind("<Configure>", self.finta_spostata)
            self.finta = top
            # la metto accanto alla finestra principale, senza coprirla; se lo schermo è stretto
            # (es. 1366x768) la metto sopra l'anteprima, così il consiglio a destra resta visibile
            x = self.root.winfo_rootx() + self.root.winfo_width() + 12
            if x + 380 > self.root.winfo_screenwidth():
                x = self.tela_vivo.winfo_rootx() + mis(10)
            top.geometry(f"+{x}+0")  # in alto: la mano più alta (580 px) sta sopra la barra delle applicazioni
        self.in_pausa = False
        self.mostra_mano_finta()
        self.finta.lift()
        if nuova:  # aspetto che la finestra compaia, poi la uso come zona (e la lettura parte)
            self.root.after(300, self.usa_mano_finta_come_zona)

    def mostra_mano_finta(self) -> None:
        c = self.campioni[self.indice_finta]
        foto = ImageTk.PhotoImage(Image.open(c["percorso"]).convert("RGB"))  # 100%: nessun ridimensionamento
        self.l_finta_img.config(image=foto)
        self.l_finta_img.image = foto
        self.l_finta_nome.config(text=f"{c['nome']}  ({self.indice_finta + 1}/{len(self.campioni)})")
        if self.zona_da_finta:  # l'immagine nuova può avere un'altra dimensione: aggiorno la zona
            self.root.after(200, self.usa_mano_finta_come_zona)

    def cambia_mano_finta(self, passo: int) -> None:
        self.indice_finta = (self.indice_finta + passo) % len(self.campioni)
        self.mostra_mano_finta()

    def usa_mano_finta_come_zona(self) -> None:
        if self.finta is None:
            return
        l = self.l_finta_img
        l.update_idletasks()
        reg = {"left": l.winfo_rootx(), "top": l.winfo_rooty(), "width": l.winfo_width(), "height": l.winfo_height()}
        self.imposta_zona(reg, "mano finta")
        self.zona_da_finta = True

    def finta_spostata(self, evento) -> None:
        """Se sposto la finestra della mano finta, la zona di cattura la segue."""
        if evento.widget is self.finta and self.zona_da_finta:
            reg = self.regione
            l = self.l_finta_img
            if reg and (reg["left"], reg["top"]) != (l.winfo_rootx(), l.winfo_rooty()):
                self.usa_mano_finta_come_zona()

    def chiudi_mano_finta(self) -> None:
        if self.finta is not None:
            self.finta.destroy()
            self.finta = None
        if self.zona_da_finta:  # la zona era la finestra appena chiusa: catturerei lo schermo dietro
            self.ferma()
            self.regione = None
            self.lettura_stabile = None
            self.aggiorna_passi()
        self.zona_da_finta = False

    # ---------------------------------------------------------------- dal vivo: cattura

    def avvia(self) -> None:
        """Fa partire (o riprendere) la lettura della zona."""
        if self.regione is None:
            self.stato("Prima scegli la zona del gioco (o apri la mano finta).", True)
            return
        self.in_pausa = False
        if self.errore_modello:
            self.stato(f"La lettura non può partire, il modello non è caricato: {self.errore_modello}", True)
            return
        if self.dal_vivo:  # già avviata: non faccio partire un secondo ciclo di catture
            return
        self.dal_vivo = True
        self.n_frame = 0
        self.candidata, self.conta, self.mostrata, self.lettura_stabile = None, 0, None, None
        self.tick_dal_vivo()

    def ferma(self) -> None:
        self.dal_vivo = False
        if self.id_timer is not None:
            self.root.after_cancel(self.id_timer)
            self.id_timer = None

    def pausa_riprendi(self) -> None:
        if self.dal_vivo:
            self.ferma()
            self.in_pausa = True
        else:
            self.avvia()
        self.aggiorna_passi()

    def tick_dal_vivo(self) -> None:
        """Ogni ~333 ms chiede una cattura al worker; se è ancora occupato salta il frame."""
        if not self.dal_vivo:
            return
        if self.in_corso == 0 and self.pronto:
            self.manda(("cattura", dict(self.regione)))
        self.id_timer = self.root.after(INTERVALLO_DAL_VIVO, self.tick_dal_vivo)

    def nuovo_frame(self, img: np.ndarray, lettura, ms: float) -> None:
        if self.regione is None:  # zona tolta mentre la cattura era in corso
            return
        self.ultimo_frame = img
        self.n_frame += 1
        if self.n_frame == 1 or lettura.box_banco or lettura.box_giocatore:
            self.t_ultime_carte = time.monotonic()
        self.mostra_immagine(self.tela_vivo, self.l_img_vivo, img, lettura)
        # come table_eye: aggiorno il consiglio solo se la lettura è uguale per STABILE frame
        firma = lettura.firma
        if firma == self.candidata:
            self.conta += 1
        else:
            self.candidata, self.conta = firma, 1
        if self.conta >= STABILE and firma != self.mostrata:
            self.mostrata = firma
            self.lettura_stabile = lettura
            self.ms_stabile = ms
        self.aggiorna_scheda_vivo()
        if self.dal_vivo:
            stabile = "stabile" if self.conta >= STABILE else "la lettura sta cambiando"
            self.l_punto.config(fg=VERDE)
            self.l_info_vivo.config(text=f"In lettura · {ms:.0f} ms · {stabile}")

    def salva_frame(self) -> None:
        if self.ultimo_frame is None:
            self.stato("Nessun frame da salvare: la lettura non è ancora partita.", True)
            return
        nome = datetime.now().strftime("frame_%Y%m%d_%H%M%S_%f")[:-3] + ".png"
        percorso = os.path.join(CATTURE, nome)
        salva_png(self.ultimo_frame, percorso)
        self.stato(f"Frame salvato in catture\\{nome}", True)

    def apri_overlay(self) -> None:
        """Apre l'overlay vero di table_eye.py (un processo solo), con la zona di config.json."""
        if not os.path.exists(CONFIG):
            self.stato("L'overlay usa la zona salvata: prima premi \"Scegli la zona del gioco\".", True)
            return
        if self.overlay is not None and self.overlay.poll() is None:  # doppio clic: ne apro uno solo
            self.stato("L'overlay è già aperto (si chiude con la sua X o chiudendo questa finestra).", True)
            return
        self.overlay = subprocess.Popen([sys.executable, os.path.join(QUI, "table_eye.py")], cwd=QUI)
        nota = " (la zona salvata, non la mano finta)" if self.zona_da_finta else ""
        self.stato(f"Overlay avviato con la zona di config.json{nota}: carica il modello in ~15 s.", True)

    def chiudi(self) -> None:
        self.ferma()
        self.chiudi_mano_finta()
        if self.overlay is not None and self.overlay.poll() is None:  # non lascio processi aperti
            self.overlay.terminate()
        self.root.destroy()


# ---------------------------------------------------------------- prova automatica


class Autotest:
    """Usa l'interfaccia da sola, passo dopo passo, con root.after (niente sleep nel thread di Tk).

    Ogni passo è (descrizione, condizione, azione): ogni 200 ms controllo la condizione del
    primo passo e, quando è vera, eseguo l'azione e passo al successivo.
    """

    TEMPO_MASSIMO_MS = 170_000

    def __init__(self, app: App):
        self.app = app
        self.codice = 1
        self.finito = False
        self.scadenza = 0.0
        self.ok_riepilogo = False
        self.ok_dal_vivo = False
        self.partita_da_sola = False
        self.i_hand9 = next(i for i, c in enumerate(app.campioni) if c["id"] == "hand_09")
        self.i_hand23 = next(i for i, c in enumerate(app.campioni) if c["id"] == "hand_23")
        self.passi = [
            ("caricamento del modello", self.modello_pronto, self.prova_tutte),
            ("prova delle 29 mani", lambda: app.riepilogo is not None, self.dopo_riepilogo),
            ("lettura di Hand_9", lambda: app.ultimo_letto == "hand_09", lambda: self.aspetta(1000)),
            ("foto della vista Prova senza gioco", self.tempo_scaduto, self.foto_e_mano_finta),
            ("zona = mano finta", lambda: app.zona_da_finta, self.zona_pronta),
            ("lettura dal vivo stabile", self.lettura_dal_vivo_pronta, self.stampa_dal_vivo),
            ("foto della vista Dal vivo", self.tempo_scaduto, self.fine),
        ]
        app.root.attributes("-topmost", True)  # la finestra deve stare davanti per le foto
        app.root.after(self.TEMPO_MASSIMO_MS, self.tempo_massimo)
        app.root.after(200, self.avanza)

    def avanza(self) -> None:
        if self.finito or not self.passi:
            return
        descrizione, condizione, azione = self.passi[0]
        try:
            if condizione():
                self.passi.pop(0)
                azione()
        except Exception as e:
            print(f"AUTOTEST: errore al passo '{descrizione}': {type(e).__name__}: {e}", flush=True)
            self.finisci(1)
        if not self.finito:
            self.app.root.after(200, self.avanza)

    def aspetta(self, ms: int) -> None:
        self.scadenza = time.monotonic() + ms / 1000

    def tempo_scaduto(self) -> bool:
        return time.monotonic() >= self.scadenza

    def modello_pronto(self) -> bool:
        if self.app.errore_modello:
            raise RuntimeError(self.app.errore_modello)
        return self.app.pronto

    def prova_tutte(self) -> None:
        print("AUTOTEST: modello caricato, provo le 29 mani…", flush=True)
        self.app.mostra_vista("prova")
        self.app.prova_tutte()

    def dopo_riepilogo(self) -> None:
        r = self.app.riepilogo
        print(f"Carte giuste: {r['carte']}/{r['totale_carte']} — Mosse giuste: {r['mosse']}/{r['mani']}", flush=True)
        for e in r["esiti"]:
            if not (e["giocatore_ok"] and e["banco_ok"] and e["mossa_ok"]):
                print(f"  mano sbagliata: {e['nome']} (lette {e['testo']} vs {e['banco']}, mossa {e['mossa']})", flush=True)
        self.ok_riepilogo = r["carte"] == r["totale_carte"] == 93 and r["mosse"] == r["mani"] == 29
        self.app.seleziona_mano(self.i_hand9)

    def foto_e_mano_finta(self) -> None:
        percorso = os.path.join(CATTURE, "autotest_screenshot.png")
        salva_foto_finestra(self.app.root, percorso)
        print(f"AUTOTEST: foto della finestra salvata in {percorso}", flush=True)
        self.app.apri_mano_finta(self.i_hand23)  # come il pulsante "Mano finta": zona e lettura partono da sole

    def zona_pronta(self) -> None:
        self.partita_da_sola = self.app.dal_vivo  # nessuno ha premuto "Avvia"
        print(f"AUTOTEST: zona dal vivo = {self.app.regione}, lettura partita da sola: {self.partita_da_sola}", flush=True)

    def lettura_dal_vivo_pronta(self) -> bool:
        l = self.app.lettura_stabile
        return l is not None and l.banco is not None and bool(l.mani)

    def stampa_dal_vivo(self) -> None:
        l = self.app.lettura_stabile
        cs = consigli(l)
        mossa = cs[0][1]["mossa"] if cs else None
        print(f"Dal vivo (Hand_23): giocatore {testo_mani(l)} — banco {l.banco} — mossa {mossa}", flush=True)
        self.ok_dal_vivo = (
            self.partita_da_sola
            and [c for m in l.mani for c in m] == ["3", "2", "10", "5"] and l.banco == "10" and mossa == "Stand"
        )
        self.aspetta(1000)

    def fine(self) -> None:
        percorso = os.path.join(CATTURE, "autotest_dal_vivo.png")
        salva_foto_finestra(self.app.root, percorso)
        print(f"AUTOTEST: foto della finestra salvata in {percorso}", flush=True)
        ok = self.ok_riepilogo and self.ok_dal_vivo
        print(f"AUTOTEST: {'OK' if ok else 'FALLITO'} (29 mani: {self.ok_riepilogo}, dal vivo: {self.ok_dal_vivo})", flush=True)
        self.finisci(0 if ok else 1)

    def tempo_massimo(self) -> None:
        if not self.finito:
            descrizione = self.passi[0][0] if self.passi else "?"
            print(f"AUTOTEST: tempo scaduto al passo '{descrizione}'", flush=True)
            self.finisci(1)

    def finisci(self, codice: int) -> None:
        self.finito = True
        self.codice = codice
        self.app.chiudi()


def main() -> None:
    ap = argparse.ArgumentParser(description="Table Eye — interfaccia grafica della demo")
    ap.add_argument("--autotest", action="store_true", help="prova automatica senza intervento umano")
    a = ap.parse_args()
    if sys.stdout is not None and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")  # niente crash se la console non sa scrivere "—" o "✓"

    root = tk.Tk()
    # nell'autotest non uso la zona di config.json: la zona è la mano finta
    app = App(root, usa_config=not a.autotest)
    test = Autotest(app) if a.autotest else None
    root.mainloop()
    if test is not None:
        sys.exit(test.codice)


if __name__ == "__main__":
    main()
