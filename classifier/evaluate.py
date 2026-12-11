"""Valutazione del classificatore: baseline vs modelli, per classe, soglia di confidenza.

I dati sono ritagli organizzati in una cartella per classe:
    <cartella>/<valore>/*.png    con valore in A, 2, ..., 10

Uso:
    python classifier/evaluate.py --dati data/screenshots/eval --nome screenshot_eval
    python classifier/evaluate.py --dati data/kaggle10/test --nome kaggle_test

Risultati (CSV + PNG) in classifier/results/, per le slide di Persona 4.
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # salva i PNG senza aprire finestre
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import confusion_matrix

# Permette "from classifier..." anche lanciando direttamente python classifier/evaluate.py
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from classifier.classifier import (CARTELLA_MODELLI, CLASSI, carica_modello, probabilita,
                                   ritaglia_angolo)

CARTELLA_RISULTATI = Path(__file__).resolve().parent / "results"

# Nome nell'output -> file del modello (quelli che non esistono vengono saltati)
MODELLI = {
    "modello_base": "card_classifier_base.keras",
    "modello_augmentation": "card_classifier.keras",
    "modello_finetune": "card_classifier_finetune.keras",
}
SOGLIE = np.round(np.arange(0.20, 1.00, 0.05), 2)
COLORE = "#4C72B0"


def carica_ritagli(cartella: Path):
    """Ritorna (immagini RGB uint8, etichette, percorsi) da <cartella>/<valore>/*."""
    immagini, etichette, percorsi = [], [], []
    for valore in CLASSI:
        for p in sorted((cartella / valore).glob("*")):
            if p.suffix.lower() in {".png", ".jpg", ".jpeg"}:
                immagini.append(np.array(Image.open(p).convert("RGB")))
                etichette.append(valore)
                percorsi.append(str(p))
    if not immagini:
        raise FileNotFoundError(f"Nessun ritaglio trovato in {cartella}/<valore>/")
    return immagini, etichette, percorsi


def predici(modello, immagini, angolo: bool) -> np.ndarray:
    """Matrice (n_carte, 10) di probabilità, con lo stesso preprocessing di classifica()."""
    risultati = []
    for img in immagini:
        if angolo:
            img = ritaglia_angolo(img).numpy()
        risultati.append(probabilita(img, modello))
    return np.array(risultati)


def salva_matrice_confusione(veri, predetti, titolo, percorso):
    matrice = confusion_matrix(veri, predetti, labels=CLASSI)
    fig, ax = plt.subplots(figsize=(6, 5.5))
    ax.imshow(matrice, cmap="Blues")
    for i in range(len(CLASSI)):
        for j in range(len(CLASSI)):
            if matrice[i, j] > 0:
                chiaro = matrice[i, j] > matrice.max() / 2
                ax.text(j, i, matrice[i, j], ha="center", va="center", fontsize=9,
                        color="white" if chiaro else "black")
    ax.set_xticks(range(len(CLASSI)), CLASSI)
    ax.set_yticks(range(len(CLASSI)), CLASSI)
    ax.set_xlabel("predetto")
    ax.set_ylabel("vero")
    ax.set_title(titolo)
    fig.tight_layout()
    fig.savefig(percorso, dpi=150)
    plt.close(fig)
    return matrice


def analisi_soglia(veri, predetti, confidenze) -> pd.DataFrame:
    """Per ogni soglia: quante carte accetto e quanto sono giuste quelle accettate."""
    giuste = np.array(veri) == np.array(predetti)
    righe = []
    for s in SOGLIE:
        accettate = confidenze >= s
        righe.append({
            "soglia": s,
            "copertura": accettate.mean(),                       # carte non scartate con "?"
            "accuracy_accettate": giuste[accettate].mean() if accettate.any() else np.nan,
            "errori_accettati": int((accettate & ~giuste).sum()),  # errori che passano la soglia
            "giuste_scartate": int((~accettate & giuste).sum()),   # carte giuste perse con "?"
        })
    return pd.DataFrame(righe)


def salva_grafico_soglia(tabella, titolo, percorso):
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(tabella["soglia"], tabella["accuracy_accettate"], color="#4C72B0", linewidth=2,
            marker="o", label="accuracy sulle carte accettate")
    ax.plot(tabella["soglia"], tabella["copertura"], color="#DD8452", linewidth=2,
            marker="o", label="copertura (carte non '?')")
    ax.set_xlabel("SOGLIA_CONFIDENZA")
    ax.set_ylim(0, 1.05)
    ax.set_title(titolo)
    ax.legend(loc="lower left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(percorso, dpi=150)
    plt.close(fig)


def salva_grafico_confronto(confronto, titolo, percorso):
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.barh(confronto["modello"], confronto["accuracy"] * 100, color=COLORE, height=0.5)
    for i, acc in enumerate(confronto["accuracy"]):
        ax.text(acc * 100 + 1, i, f"{acc:.0%}", va="center")
    ax.set_xlim(0, 110)
    ax.set_xlabel("accuracy sulle singole carte (%)")
    ax.invert_yaxis()
    ax.set_title(titolo)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(percorso, dpi=150)
    plt.close(fig)


def valuta(cartella_dati: Path, nome: str, angolo: bool) -> None:
    CARTELLA_RISULTATI.mkdir(parents=True, exist_ok=True)
    immagini, veri, percorsi = carica_ritagli(cartella_dati)
    veri = np.array(veri)
    print(f"{len(veri)} carte da valutare in {cartella_dati}")

    # Esperimento 1: baseline classe più frequente (nel training è "10")
    confronto = [{"modello": "baseline_sempre_10", "accuracy": np.mean(veri == "10"), "n_carte": len(veri)}]
    per_classe = pd.DataFrame({"classe": CLASSI,
                               "n_carte": [int(np.sum(veri == c)) for c in CLASSI]})

    for nome_modello, file_modello in MODELLI.items():
        percorso_modello = CARTELLA_MODELLI / file_modello
        if not percorso_modello.exists():
            print(f"  (salto {nome_modello}: manca {percorso_modello.name})")
            continue

        modello = carica_modello(percorso_modello)
        prob = predici(modello, immagini, angolo)
        predetti = np.array([CLASSI[i] for i in prob.argmax(axis=1)])
        confidenze = prob.max(axis=1)
        accuracy = np.mean(predetti == veri)
        confronto.append({"modello": nome_modello, "accuracy": accuracy, "n_carte": len(veri)})
        print(f"  {nome_modello:22} accuracy {accuracy:.1%}")

        # Tutte le predizioni, per guardare gli errori uno per uno
        pd.DataFrame({"file": percorsi, "vero": veri, "predetto": predetti,
                      "confidenza": confidenze.round(3), "corretto": predetti == veri}
                     ).to_csv(CARTELLA_RISULTATI / f"predizioni_{nome}_{nome_modello}.csv", index=False)

        # Accuracy per classe (NaN se la classe non ha carte)
        per_classe[nome_modello] = [np.mean(predetti[veri == c] == c) if np.any(veri == c) else np.nan
                                    for c in CLASSI]

        # Matrice di confusione e coppie più confuse (es. 6/9, 8/3, A/4)
        matrice = salva_matrice_confusione(
            veri, predetti, f"{nome_modello} — {nome}",
            CARTELLA_RISULTATI / f"matrice_confusione_{nome}_{nome_modello}.png")
        coppie = [{"vero": CLASSI[i], "predetto": CLASSI[j], "volte": int(matrice[i, j])}
                  for i in range(len(CLASSI)) for j in range(len(CLASSI))
                  if i != j and matrice[i, j] > 0]
        pd.DataFrame(coppie, columns=["vero", "predetto", "volte"]).sort_values(
            "volte", ascending=False).to_csv(
            CARTELLA_RISULTATI / f"coppie_confuse_{nome}_{nome_modello}.csv", index=False)

        # Scelta della soglia di confidenza
        tabella = analisi_soglia(veri, predetti, confidenze)
        tabella.round(3).to_csv(CARTELLA_RISULTATI / f"soglia_{nome}_{nome_modello}.csv", index=False)
        salva_grafico_soglia(tabella, f"Soglia di confidenza — {nome_modello}",
                             CARTELLA_RISULTATI / f"soglia_{nome}_{nome_modello}.png")

    confronto = pd.DataFrame(confronto)
    confronto.round(4).to_csv(CARTELLA_RISULTATI / f"confronto_{nome}.csv", index=False)
    per_classe.round(3).to_csv(CARTELLA_RISULTATI / f"accuracy_per_classe_{nome}.csv", index=False)
    salva_grafico_confronto(confronto, f"Accuracy — {nome}",
                            CARTELLA_RISULTATI / f"confronto_{nome}.png")

    print("\nAccuracy per classe:")
    print(per_classe.round(2).to_string(index=False))
    print(f"\nRisultati salvati in {CARTELLA_RISULTATI}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Valuta i modelli del classificatore")
    parser.add_argument("--dati", type=Path, default=Path("data/screenshots/eval"),
                        help="cartella con un sottocartella per classe")
    parser.add_argument("--nome", default="screenshot_eval",
                        help="prefisso dei file di risultato")
    parser.add_argument("--ritaglia-angolo", action="store_true",
                        help="ritaglia l'angolo dalle carte intere (test Kaggle in modalità 'angolo')")
    args = parser.parse_args()
    valuta(args.dati, args.nome, args.ritaglia_angolo)
