"""Persona 3 — Cattura schermo con mss, integrazione P1+P2 e Overlay UI.

Uso:
  python table_eye.py --seleziona            # scegli la zona del gioco (salvata in config.json)
  python table_eye.py                        # avvia l'overlay sempre in primo piano
  python table_eye.py --debug                # + finestra con i bounding box delle carte
  python table_eye.py --immagine shot.png    # prova su uno screenshot salvato
  python table_eye.py --salva-angoli angoli  # salva gli angoli ritagliati (per creare i template)

Consiglio: seleziona solo il tavolo verde con le carte, senza i pulsanti del gioco.
"""

from __future__ import annotations

import argparse
import ctypes
import importlib
import json
import os
import sys
import time
import tkinter as tk
from typing import Any, Callable

import cv2
import mss
import numpy as np

from regole import REGOLE_DEFAULT, Regole
from screen_parser import Classificatore, Lettura, angolo, leggi_tavolo, separa, trova_carte
from strategia import DOUBLE, HIT, SPLIT, STAND, mossa_ottimale, valuta_mano, valore_carta

QUI = os.path.dirname(os.path.abspath(__file__))
CONFIG = os.path.join(QUI, "config.json")
STABILE = 3  # frame identici consecutivi prima di aggiornare la UI (evita sfarfallii)
COLORI = {HIT: "#43a047", STAND: "#e53935", DOUBLE: "#1e88e5", SPLIT: "#8e24aa"}
NOMI = {HIT: "Hit (carta)", STAND: "Stand (stai)", DOUBLE: "Double", SPLIT: "Split"}

MSS = getattr(mss, "MSS", None) or mss.mss

try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)  # coordinate reali anche con zoom Windows
except Exception:
    pass


def _carica_ev_p2() -> Callable[..., Any] | None:
    """Cerca opzionalmente una funzione EV esportata dalla Persona 2 (quando verrà unita)."""
    for mod_name in ("ev_table", "ev", "simulatore", "strategia"):
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        for fn_name in ("consiglio", "calcola_ev", "ev_mossa", "lookup_ev"):
            fn = getattr(mod, fn_name, None)
            if callable(fn):
                return fn
    return None


_EV_FN = _carica_ev_p2()


def testo_vantaggio_banco(regole: Regole = REGOLE_DEFAULT) -> str:
    """Frase per l'overlay: quanto vince il banco anche seguendo i consigli (da ev.py)."""
    try:
        from ev import vantaggio_banco

        perc = f"{vantaggio_banco(regole) * 100:.2f}".replace(".", ",")
        return f"Anche seguendo i consigli il banco vince: in media {perc} € ogni 100 € puntati"
    except Exception:
        return "Anche con la strategia perfetta il banco vince (~0,5%)"


def spiegazione_mossa(
    carte_giocatore: list[str],
    carta_banco: str,
    mossa: str | None = None,
    regole: Regole = REGOLE_DEFAULT,
) -> str:
    """Genera una spiegazione sintetica in italiano per l'overlay."""
    mossa = mossa or mossa_ottimale(carte_giocatore, carta_banco, regole=regole)
    tot, morbida = valuta_mano(carte_giocatore)
    val_banco = valore_carta(carta_banco)
    nb = "A" if val_banco == 11 else str(val_banco)
    nome = f"{'soft ' if morbida else ''}{tot}"
    banco_debole = 2 <= val_banco <= 6

    if mossa == SPLIT:
        r = "A" if valore_carta(carte_giocatore[0]) == 11 else str(valore_carta(carte_giocatore[0]))
        return f"Dividi {r}-{r} contro {nb}: due mani separate rendono più di un {nome}."
    if mossa == DOUBLE:
        return f"{nome} contro {nb}: sei in vantaggio, raddoppia e prendi una sola carta."
    if mossa == STAND:
        if tot <= 16 and banco_debole:
            return f"Con {nb} il banco rischia di sballare: stai e lascia rischiare lui."
        return f"{nome} è già un buon punteggio: chiedere carta rischia troppo."
    return f"Con {nome} contro {nb} il banco arriva spesso a 17+: chiedi carta."


def _estrai_ev(carte: list[str], banco: str, mossa: str) -> float | None:
    """Interroga la tabella EV della Persona 2 se disponibile."""
    if _EV_FN is None:
        return None
    try:
        ris = _EV_FN(carte, banco)
        if isinstance(ris, dict):
            val = ris.get("ev")
            if val is None and isinstance(ris.get("ev_azioni"), dict):
                val = ris["ev_azioni"].get(mossa)
            return float(val) if val is not None else None
        if isinstance(ris, (int, float)):
            return float(ris)
    except TypeError:
        try:
            ris = _EV_FN(carte, banco, mossa)
            if isinstance(ris, (int, float)):
                return float(ris)
        except Exception:
            return None
    except Exception:
        return None
    return None


def grab(sct: Any, reg: dict[str, int]) -> np.ndarray:
    """Cattura la regione dello schermo tramite mss restituendo un array BGR."""
    return np.ascontiguousarray(np.array(sct.grab(reg))[:, :, :3])


def seleziona_regione(monitor: int = 1) -> dict[str, int]:
    """Permette di selezionare con il mouse la zona del gioco e la salva in config.json."""
    with MSS() as s:
        mon = s.monitors[monitor]
        img = grab(s, mon)
    k = min(1.0, 1400 / img.shape[1])
    piccola = cv2.resize(img, None, fx=k, fy=k)
    r = cv2.selectROI("Seleziona la zona del gioco e premi INVIO", piccola, False)
    cv2.destroyAllWindows()
    x, y, w, h = [int(v / k) for v in r]
    if w < 50 or h < 50:
        sys.exit("Zona troppo piccola o selezione annullata.")
    reg = {"left": mon["left"] + x, "top": mon["top"] + y, "width": w, "height": h}
    with open(CONFIG, "w", encoding="utf-8") as f:
        json.dump(reg, f, indent=2)
    print("Zona salvata:", reg)
    return reg


def consiglio(carte: list[str], banco: str, regole: Regole = REGOLE_DEFAULT) -> dict[str, Any]:
    """Restituisce `{mossa, ev, spiegazione}` usando `strategia.mossa_ottimale`."""
    tot, _ = valuta_mano(carte)
    if tot > 21:
        return {"mossa": "Sballato", "ev": None, "spiegazione": f"Totale {tot}: mano persa."}
    if tot == 21:
        bj = len(carte) == 2
        return {
            "mossa": "Blackjack!" if bj else STAND,
            "ev": 1.5 if bj else None,
            "spiegazione": "Blackjack: paga 3:2." if bj else "Hai 21: stai.",
        }
    mossa = mossa_ottimale(carte, banco, regole=regole)
    ev = _estrai_ev(carte, banco, mossa)
    return {
        "mossa": mossa,
        "ev": ev,
        "spiegazione": spiegazione_mossa(carte, banco, mossa, regole=regole),
    }


def consigli(lettura: Lettura, regole: Regole = REGOLE_DEFAULT) -> list[tuple[list[str], dict[str, Any]]]:
    """Lista di `(mano, consiglio)`. Vuota se non c'è ancora una mano completa e certa."""
    if lettura.incerta or lettura.banco is None:
        return []
    out: list[tuple[list[str], dict[str, Any]]] = []
    for mano in lettura.mani:
        carte_valide = [c for c in mano if c is not None]
        if len(carte_valide) >= 2:
            out.append((carte_valide, consiglio(carte_valide, lettura.banco, regole=regole)))
    return out


def disegna_debug(img: np.ndarray, lettura: Lettura) -> np.ndarray:
    """Disegna bounding box di banco (rosso) e giocatore (blu) per verifica visiva."""
    d = img.copy()
    for b in lettura.box_banco:
        cv2.rectangle(d, b[:2], (b[0] + b[2], b[1] + b[3]), (0, 0, 255), 2)
    for b in lettura.box_giocatore:
        cv2.rectangle(d, b[:2], (b[0] + b[2], b[1] + b[3]), (255, 0, 0), 2)
    cv2.line(d, (0, d.shape[0] // 2), (d.shape[1], d.shape[0] // 2), (0, 255, 255), 1)
    cv2.putText(
        d,
        f"G: {lettura.mani}  B: {lettura.banco}",
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 255),
        2,
    )
    return d


class Overlay:
    """Finestrella sempre in primo piano accanto al gioco con mossa, EV e spiegazione."""

    def __init__(
        self,
        regione: dict[str, int],
        clf: Callable[[np.ndarray], str | None],
        fps: float = 5.0,
        debug: bool = False,
        regole: Regole = REGOLE_DEFAULT,
        cartella_salvataggio: str | None = None,
    ):
        self.reg, self.clf, self.debug, self.regole = regione, clf, debug, regole
        self.cartella_salvataggio = cartella_salvataggio
        self.intervallo = max(50, int(1000 / fps))
        self.sct = MSS()
        self.mostrata: Any = None
        self.candidata: Any = None
        self.conta = 0

        self.root = tk.Tk()
        self.root.title("Table Eye")
        self.root.attributes("-topmost", True)
        bg = "#111"
        self.root.configure(bg=bg)
        L, A = 330, 260
        x = regione["left"] + regione["width"] + 10
        if x + L > self.root.winfo_screenwidth():
            x = max(0, regione["left"] - L - 10)
        self.root.geometry(f"{L}x{A}+{x}+{max(0, regione['top'])}")

        self.l_carte = tk.Label(self.root, fg="#ccc", bg=bg, font=("Segoe UI", 11))
        self.l_mossa = tk.Label(
            self.root, text="In attesa…", fg="white", bg=bg, font=("Segoe UI", 26, "bold")
        )
        self.l_ev = tk.Label(self.root, fg="#ffd54f", bg=bg, font=("Segoe UI", 11))
        self.l_spieg = tk.Label(
            self.root,
            fg="#eee",
            bg=bg,
            font=("Segoe UI", 10),
            wraplength=L - 20,
            justify="left",
        )
        self.l_nota = tk.Label(
            self.root,
            text=testo_vantaggio_banco(regole),
            fg="#888",
            bg=bg,
            font=("Segoe UI", 8),
            wraplength=L - 20,
        )
        for w in (self.l_carte, self.l_mossa, self.l_ev, self.l_spieg):
            w.pack(pady=3)
        self.l_nota.pack(side="bottom", pady=4)

    def aggiorna_ui(self, lettura: Lettura) -> None:
        mani_str = " | ".join(" ".join(l or "?" for l in m) for m in lettura.mani) or "-"
        self.l_carte.config(text=f"Tu: {mani_str}    Banco: {lettura.banco or '-'}")
        if lettura.incerta:
            self.l_mossa.config(text="Lettura incerta", fg="#ffb300")
            self.l_ev.config(text="")
            self.l_spieg.config(text="Una carta non è stata riconosciuta: attendi o controlla la zona.")
            return
        cs = consigli(lettura, regole=self.regole)
        if not cs:
            self.l_mossa.config(text="In attesa…", fg="white")
            self.l_ev.config(text="")
            self.l_spieg.config(text="")
            return
        if len(cs) == 1:
            r = cs[0][1]
            self.l_mossa.config(
                text=NOMI.get(r["mossa"], r["mossa"]), fg=COLORI.get(r["mossa"], "white")
            )
            self.l_ev.config(
                text=f"EV: {r['ev']:+.3f} per unità puntata" if r.get("ev") is not None else "EV: non disponibile"
            )
            self.l_spieg.config(text=r["spiegazione"])
        else:  # dopo uno Split: un consiglio per mano
            self.l_mossa.config(
                text="  ".join(f"M{i + 1}: {r['mossa']}" for i, (_, r) in enumerate(cs)),
                fg="white",
            )
            ev_parts = [
                f"M{i + 1}: {r['ev']:+.2f}" for i, (_, r) in enumerate(cs) if r.get("ev") is not None
            ]
            self.l_ev.config(text="  ".join(ev_parts))
            self.l_spieg.config(
                text="\n".join(f"M{i + 1}: {r['spiegazione']}" for i, (_, r) in enumerate(cs))
            )

    def ciclo(self) -> None:
        try:
            img = grab(self.sct, self.reg)
            lettura = leggi_tavolo(img, self.clf)
            firma = lettura.firma
            if firma == self.candidata:
                self.conta += 1
            else:
                self.candidata, self.conta = firma, 1
            # Aggiornamento solo quando cambiano le carte e restano stabili per STABILE frame
            if self.conta >= STABILE and firma != self.mostrata:
                self.mostrata = firma
                self.aggiorna_ui(lettura)
                if self.debug and (lettura.mani or lettura.banco):
                    print(f"[Table Eye] Giocatore: {lettura.mani} | Banco: {lettura.banco}")
            if self.debug:
                cv2.imshow("Table Eye debug (premi S per salvare gli angoli)", disegna_debug(img, lettura))
                tasto = cv2.waitKey(1) & 0xFF
                if tasto in (ord("s"), ord("S")) and self.cartella_salvataggio:
                    salva_angoli(img, self.cartella_salvataggio, self.clf)
        except Exception as e:
            print("Errore nel frame:", e)
        self.root.after(self.intervallo, self.ciclo)

    def avvia(self) -> None:
        self.root.protocol("WM_DELETE_WINDOW", self.chiudi)
        self.root.after(100, self.ciclo)
        self.root.mainloop()

    def chiudi(self) -> None:
        cv2.destroyAllWindows()
        self.sct.close()
        self.root.destroy()


def salva_angoli(img: np.ndarray, cartella: str, clf: Callable[[np.ndarray], str | None] | None = None) -> None:
    os.makedirs(cartella, exist_ok=True)
    banco, gioc = separa(trova_carte(img), img.shape[0])
    if not banco and not gioc:
        print("Nessuna carta trovata nella zona.")
        return
    ts = int(time.time() * 1000)
    for ruolo, lista in (("banco", banco), ("giocatore", gioc)):
        for i, b in enumerate(lista):
            crop = angolo(img, b)
            pred = (clf(crop) if clf is not None else None) or "incerta"
            p = os.path.join(cartella, f"{pred}_{ruolo}_{ts}_{i}.png")
            cv2.imwrite(p, crop)
            print(f"Salvato {p} (predizione modello: {pred})")


def main() -> None:
    ap = argparse.ArgumentParser(description="Table Eye — Cattura schermo & Overlay (Persona 3)")
    ap.add_argument("--seleziona", action="store_true", help="Seleziona la zona del gioco sullo schermo")
    ap.add_argument("--monitor", type=int, default=1, help="Indice monitor mss (default: 1)")
    ap.add_argument("--debug", action="store_true", help="Mostra finestra OpenCV con i box rilevati")
    ap.add_argument("--fps", type=float, default=5.0, help="Frequenza di cattura in frame/s (default: 5)")
    ap.add_argument("--immagine", help="Analizza uno screenshot statico invece dello schermo")
    ap.add_argument("--salva-angoli", help="Salva i crop degli angoli nella cartella indicata")
    ap.add_argument("--template", default=os.path.join(QUI, "templates"), help="Cartella template di fallback")
    a = ap.parse_args()

    clf = Classificatore(a.template)
    if not clf.pronto:
        print(
            "ATTENZIONE: nessun classificatore trovato. Aggiungi classificatore.py (Persona 1) "
            "oppure crea i template di fallback con --salva-angoli."
        )

    if a.immagine:
        img = cv2.imread(a.immagine)
        if img is None:
            sys.exit(f"Impossibile aprire {a.immagine}")
        if a.salva_angoli:
            salva_angoli(img, a.salva_angoli, clf)
            return
        lettura = leggi_tavolo(img, clf)
        print(f"Carte trovate: banco {len(lettura.box_banco)}, giocatore {len(lettura.box_giocatore)}")
        print("Giocatore:", lettura.mani, " Banco:", lettura.banco)
        for m, r in consigli(lettura):
            print(" ", m, "->", r)
        print(testo_vantaggio_banco())
        cv2.imshow("Table Eye debug (premi un tasto)", disegna_debug(img, lettura))
        cv2.waitKey(0)
        return

    if a.seleziona or not os.path.exists(CONFIG):
        reg = seleziona_regione(a.monitor)
    else:
        with open(CONFIG, encoding="utf-8") as f:
            reg = json.load(f)

    if a.salva_angoli and not a.debug:
        with MSS() as s:
            salva_angoli(grab(s, reg), a.salva_angoli, clf)
            return

    Overlay(reg, clf, a.fps, a.debug, cartella_salvataggio=a.salva_angoli or os.path.join(QUI, "angoli_salvati")).avvia()


if __name__ == "__main__":
    main()
