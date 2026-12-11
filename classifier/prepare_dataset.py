"""Rimappatura del dataset Kaggle "Cards Image Dataset-Classification"
da 53 classi (es. "ace of clubs") a 10 classi per il blackjack (A, 2..9, 10).

Uso:
    python classifier/prepare_dataset.py --scarica
    python classifier/prepare_dataset.py --sorgente data/kaggle

Risultato: data/kaggle10/{train,valid,test}/{A,2,...,10}/*.jpg
"""
import argparse
import shutil
from collections import Counter
from pathlib import Path

# Ordine delle classi: deve essere lo stesso di classifier.py e di models/labels.json
CLASSI = ["A", "2", "3", "4", "5", "6", "7", "8", "9", "10"]

# Prima parola del nome della cartella -> valore per il blackjack
MAPPA = {
    "ace": "A",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "jack": "10",
    "queen": "10",
    "king": "10",
}
DA_SCARTARE = {"joker"}

SPLIT = ["train", "valid", "test"]
ESTENSIONI = {".jpg", ".jpeg", ".png"}
DATASET_KAGGLE = "gpiosenka/cards-image-datasetclassification"


def trova_radice(cartella: Path) -> Path:
    """Cerca la cartella che contiene train/, valid/ e test/ (Kaggle a volte la annida)."""
    for candidata in [cartella, *cartella.rglob("*")]:
        if candidata.is_dir() and all((candidata / s).is_dir() for s in SPLIT):
            return candidata
    raise FileNotFoundError(f"Non trovo train/ valid/ test/ dentro {cartella}")


def valore_da_cartella(nome: str) -> str | None:
    """'ace of clubs' -> 'A', 'joker' -> None. Errore se la parola è sconosciuta."""
    prima_parola = nome.strip().lower().split()[0]
    if prima_parola in DA_SCARTARE:
        return None
    if prima_parola not in MAPPA:
        raise ValueError(f"Cartella sconosciuta: '{nome}'. Aggiorna MAPPA dopo averla controllata.")
    return MAPPA[prima_parola]


def prepara(sorgente: Path, destinazione: Path) -> None:
    radice = trova_radice(sorgente)
    print(f"Dataset trovato in: {radice}")

    # 1. Stampo i nomi reali delle cartelle, così si possono controllare
    nomi = sorted(p.name for p in (radice / "train").iterdir() if p.is_dir())
    print(f"\n{len(nomi)} cartelle in train/:")
    for nome in nomi:
        print(f"  {nome!r:30} -> {valore_da_cartella(nome)}")

    # 2. Copio le immagini nella nuova struttura a 10 classi
    if destinazione.exists():
        shutil.rmtree(destinazione)

    for split in SPLIT:
        conteggi = Counter()
        for cartella in sorted((radice / split).iterdir()):
            if not cartella.is_dir():
                continue
            valore = valore_da_cartella(cartella.name)
            if valore is None:  # joker
                continue
            uscita = destinazione / split / valore
            uscita.mkdir(parents=True, exist_ok=True)
            for file in sorted(cartella.iterdir()):
                if file.suffix.lower() not in ESTENSIONI:
                    continue
                # Prefisso con il nome della cartella: "ace of clubs/001.jpg" e
                # "ace of hearts/001.jpg" finiscono entrambi in A/ e non devono sovrascriversi
                nuovo_nome = cartella.name.replace(" ", "_") + "_" + file.name
                shutil.copy2(file, uscita / nuovo_nome)
                conteggi[valore] += 1

        # 3. Riepilogo per classe (si vede lo sbilanciamento del "10")
        totale = sum(conteggi.values())
        print(f"\n{split}: {totale} immagini")
        for c in CLASSI:
            print(f"  {c:>3}: {conteggi[c]:5d}  ({conteggi[c] / max(totale, 1):.1%})")

    print(f"\nFatto. Dataset a 10 classi in: {destinazione}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Rimappa il dataset Kaggle a 10 classi")
    parser.add_argument("--sorgente", type=Path, default=Path("data/kaggle"),
                        help="cartella del dataset Kaggle originale")
    parser.add_argument("--destinazione", type=Path, default=Path("data/kaggle10"))
    parser.add_argument("--scarica", action="store_true",
                        help="scarica il dataset con kagglehub invece di usare --sorgente")
    args = parser.parse_args()

    sorgente = args.sorgente
    if args.scarica:
        import kagglehub  # import qui: serve solo se si scarica
        sorgente = Path(kagglehub.dataset_download(DATASET_KAGGLE))

    prepara(sorgente, args.destinazione)
