"""Persona 4 — Script di valutazione End-to-End e Baseline per Table Eye.

Metriche calcolate sull'eval set (almeno 20 mani bilanciate):
1. Accuracy sulle singole carte (giocatore + banco) rispetto alla baseline.
2. Accuracy della mossa consigliata End-to-End rispetto alla baseline.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from regole import REGOLE_DEFAULT, Regole
from strategia import ETICHETTE, MOSSE, mossa_ottimale

BASELINE_CARTA = "10"  # Classe più frequente nel mazzo (10, J, Q, K = 4/13)
BASELINE_MOSSA = "Stand"  # Mossa costante coerente con mano [10, 10] vs 10

PARSER_CANDIDATI = ("screen_parser", "parser_tavolo", "parser")
CLASSIFIER_CANDIDATI = ("classificatore", "classifier", "modello")


@dataclass(frozen=True)
class RisultatoValutazione:
    """Metriche aggregate per pipeline o baseline."""

    nome: str
    mani_totali: int
    mani_corrette: int
    carte_totali: int
    carte_corrette: int
    errori_conteggio_crops: int = 0
    errori_esecuzione: int = 0

    @property
    def accuracy_carte(self) -> float:
        return self.carte_corrette / self.carte_totali if self.carte_totali else 0.0

    @property
    def accuracy_mossa(self) -> float:
        return self.mani_corrette / self.mani_totali if self.mani_totali else 0.0


def carica_eval_set(
    dataset_path: Path,
    *,
    verifica_immagini: bool = True,
) -> tuple[Regole, list[dict[str, Any]], list[str]]:
    """Carica e valida eval_set/labels.json. Restituisce (regole, campioni, errori)."""
    if not dataset_path.exists():
        raise FileNotFoundError(f"File dataset non trovato: {dataset_path}")

    dati = json.loads(dataset_path.read_text(encoding="utf-8"))
    if not isinstance(dati, dict) or "campioni" not in dati:
        raise ValueError("labels.json deve contenere un oggetto JSON con chiave 'campioni'")

    regole_raw = dati.get("regole_tavolo", {})
    regole = Regole(
        mazzi=int(regole_raw.get("mazzi", REGOLE_DEFAULT.mazzi)),
        banco_pesca_soft17=bool(
            regole_raw.get("banco_pesca_soft17", REGOLE_DEFAULT.banco_pesca_soft17)
        ),
        raddoppio_dopo_split=bool(
            regole_raw.get("raddoppio_dopo_split", REGOLE_DEFAULT.raddoppio_dopo_split)
        ),
    )

    base_dir = dataset_path.parent
    campioni = dati["campioni"]
    if not isinstance(campioni, list):
        raise ValueError("'campioni' deve essere una lista")

    errori: list[str] = []
    campioni_validi: list[dict[str, Any]] = []

    for idx, campione in enumerate(campioni, start=1):
        cid = campione.get("id") or f"campione_{idx}"
        img_rel = campione.get("immagine")
        carte_g = campione.get("carte_giocatore")
        carta_b = campione.get("carta_banco")
        mossa = campione.get("mossa_corretta")

        if not isinstance(img_rel, str) or not img_rel.strip():
            errori.append(f"[{cid}] campo 'immagine' mancante o vuoto")
            continue
        img_abs = (base_dir / img_rel).resolve()
        if verifica_immagini and not img_abs.exists():
            errori.append(f"[{cid}] immagine non trovata: {img_abs}")
            continue

        if not isinstance(carte_g, list) or not carte_g:
            errori.append(f"[{cid}] 'carte_giocatore' deve essere una lista non vuota")
            continue
        carte_non_valide = [c for c in carte_g if c not in ETICHETTE]
        if carte_non_valide:
            errori.append(
                f"[{cid}] carte giocatore non valide {carte_non_valide} (attese: {ETICHETTE})"
            )
            continue
        if carta_b not in ETICHETTE:
            errori.append(f"[{cid}] carta_banco {carta_b!r} non valida (attese: {ETICHETTE})")
            continue
        if mossa not in MOSSE:
            errori.append(f"[{cid}] mossa_corretta {mossa!r} non valida (attese: {MOSSE})")
            continue

        campioni_validi.append({**campione, "id": cid, "_immagine_abs": img_abs})

    return regole, campioni_validi, errori


def valuta_baseline(campioni: list[dict[str, Any]]) -> RisultatoValutazione:
    """Valuta la baseline costante (carta='10', mossa='Stand') senza CV."""
    carte_totali = 0
    carte_corrette = 0
    mani_corrette = 0

    for c in campioni:
        carte_attese = [*c["carte_giocatore"], c["carta_banco"]]
        carte_totali += len(carte_attese)
        carte_corrette += sum(1 for carta in carte_attese if carta == BASELINE_CARTA)
        if c["mossa_corretta"] == BASELINE_MOSSA:
            mani_corrette += 1

    return RisultatoValutazione(
        nome=f"Baseline (carta={BASELINE_CARTA!r}, mossa={BASELINE_MOSSA!r})",
        mani_totali=len(campioni),
        mani_corrette=mani_corrette,
        carte_totali=carte_totali,
        carte_corrette=carte_corrette,
    )


def verifica_strategia_ground_truth(
    campioni: list[dict[str, Any]],
    regole: Regole = REGOLE_DEFAULT,
) -> tuple[int, list[str]]:
    """Controlla coerenza tra mossa_ottimale(carte GT) e mossa_corretta annotata."""
    corrette = 0
    discrepanze: list[str] = []
    for c in campioni:
        pred = mossa_ottimale(c["carte_giocatore"], c["carta_banco"], regole=regole)
        if pred == c["mossa_corretta"]:
            corrette += 1
        else:
            discrepanze.append(
                f"[{c['id']}] GT={c['carte_giocatore']} vs {c['carta_banco']}: "
                f"strategia={pred}, annotata={c['mossa_corretta']}"
            )
    return corrette, discrepanze


def valuta_pipeline(
    campioni: list[dict[str, Any]],
    estrai_crops_fn: Callable[[Any], tuple[list[Any], Any]],
    classifica_fn: Callable[[Any], str],
    mossa_fn: Callable[..., str] = mossa_ottimale,
    *,
    regole: Regole = REGOLE_DEFAULT,
    nome: str = "Table Eye E2E",
) -> tuple[RisultatoValutazione, list[str]]:
    """Esegue estrai_crops_tavolo -> classifica -> mossa_ottimale su tutto l'eval set."""
    carte_totali = 0
    carte_corrette = 0
    mani_corrette = 0
    errori_crops = 0
    errori_exec = 0
    dettagli_errori: list[str] = []

    for c in campioni:
        gt_giocatore: list[str] = c["carte_giocatore"]
        gt_banco: str = c["carta_banco"]
        gt_mossa: str = c["mossa_corretta"]
        carte_totali += len(gt_giocatore) + 1

        try:
            crops_giocatore, crop_banco = estrai_crops_fn(str(c["_immagine_abs"]))
            pred_giocatore = [classifica_fn(crop) for crop in crops_giocatore]
            pred_banco = classifica_fn(crop_banco)
        except Exception as exc:
            errori_exec += 1
            dettagli_errori.append(f"[{c['id']}] errore estrazione/classificazione: {exc}")
            continue

        if len(pred_giocatore) != len(gt_giocatore):
            errori_crops += 1
            dettagli_errori.append(
                f"[{c['id']}] numero carte giocatore atteso={len(gt_giocatore)}, "
                f"estratto={len(pred_giocatore)}"
            )

        carte_corrette += sum(p == g for p, g in zip(pred_giocatore, gt_giocatore))
        if pred_banco == gt_banco:
            carte_corrette += 1

        try:
            pred_mossa = _chiama_mossa(mossa_fn, pred_giocatore, pred_banco, regole)
        except Exception as exc:
            errori_exec += 1
            dettagli_errori.append(f"[{c['id']}] errore mossa_ottimale({pred_giocatore}, {pred_banco}): {exc}")
            continue

        if pred_mossa == gt_mossa:
            mani_corrette += 1
        else:
            dettagli_errori.append(
                f"[{c['id']}] mossa={pred_mossa} (attesa={gt_mossa}) | "
                f"carte predette={pred_giocatore} vs {pred_banco} | "
                f"GT={gt_giocatore} vs {gt_banco}"
            )

    risultato = RisultatoValutazione(
        nome=nome,
        mani_totali=len(campioni),
        mani_corrette=mani_corrette,
        carte_totali=carte_totali,
        carte_corrette=carte_corrette,
        errori_conteggio_crops=errori_crops,
        errori_esecuzione=errori_exec,
    )
    return risultato, dettagli_errori


def _chiama_mossa(
    mossa_fn: Callable[..., str],
    carte_giocatore: list[str],
    carta_banco: str,
    regole: Regole,
) -> str:
    """Supporta sia l'interfaccia base che il keyword arg 'regole' di strategia.py."""
    try:
        return mossa_fn(carte_giocatore, carta_banco, regole=regole)
    except TypeError:
        return mossa_fn(carte_giocatore, carta_banco)


def _carica_simbolo(
    nome_modulo: str | None,
    candidati: tuple[str, ...],
    nome_funzione: str,
) -> Callable[..., Any] | None:
    """Importa dinamicamente una funzione da un modulo esplicito o dai candidati."""
    moduli_da_provare = (nome_modulo,) if nome_modulo else candidati
    for mod_name in moduli_da_provare:
        if not mod_name:
            continue
        try:
            modulo = importlib.import_module(mod_name)
        except ModuleNotFoundError:
            if nome_modulo:
                raise
            continue
        if not hasattr(modulo, nome_funzione):
            raise AttributeError(
                f"Il modulo '{mod_name}' non espone '{nome_funzione}'"
            )
        return getattr(modulo, nome_funzione)
    return None


def stampa_riepilogo_dataset(campioni: list[dict[str, Any]]) -> None:
    """Stampa statistiche di bilanciamento dell'eval set."""
    mosse = Counter(c["mossa_corretta"] for c in campioni)
    categorie = Counter(c.get("categoria", "non_specificata") for c in campioni)
    mani_3_plus = sum(1 for c in campioni if len(c["carte_giocatore"]) >= 3)

    print(f"Mani valide caricate: {len(campioni)} (target minimo hackathon: 20)")
    print(f"  Distribuzione mosse: {dict(mosse)}")
    print(f"  Distribuzione categorie: {dict(categorie)}")
    print(f"  Mani con 3+ carte: {mani_3_plus}")


def stampa_risultato(res: RisultatoValutazione, baseline: RisultatoValutazione | None = None) -> None:
    """Stampa le metriche formattate e il confronto con la baseline."""
    print(f"\n--- {res.nome} ---")
    print(
        f"  Accuracy singole carte : {res.accuracy_carte:6.2%} "
        f"({res.carte_corrette}/{res.carte_totali})"
    )
    print(
        f"  Accuracy mossa E2E     : {res.accuracy_mossa:6.2%} "
        f"({res.mani_corrette}/{res.mani_totali})"
    )
    if res.errori_conteggio_crops or res.errori_esecuzione:
        print(
            f"  Anomalie               : count_mismatch={res.errori_conteggio_crops}, "
            f"eccezioni={res.errori_esecuzione}"
        )
    if baseline is not None:
        delta_carte = res.accuracy_carte - baseline.accuracy_carte
        delta_mossa = res.accuracy_mossa - baseline.accuracy_mossa
        print(
            f"  Delta vs Baseline      : carte {delta_carte:+.2%}, mossa {delta_mossa:+.2%}"
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Valutazione Table Eye (Persona 4)")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("eval_set/labels.json"),
        help="Percorso al file JSON delle annotazioni (default: eval_set/labels.json)",
    )
    parser.add_argument(
        "--mode",
        choices=("auto", "baseline", "full"),
        default="auto",
        help="auto: esegue E2E se P1 e P3 esistono, altrimenti solo baseline",
    )
    parser.add_argument("--parser-module", default=None, help="Modulo Persona 3 (estrai_crops_tavolo)")
    parser.add_argument("--classifier-module", default=None, help="Modulo Persona 1 (classifica)")
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Valida soltanto eval_set e controlla coerenza strategia GT",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Mostra errori e discrepanze nel dettaglio",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    regole, campioni, errori = carica_eval_set(args.dataset)

    if errori:
        print("Errori di validazione nell'eval set:", file=sys.stderr)
        for err in errori:
            print(f"  - {err}", file=sys.stderr)
        return 1

    stampa_riepilogo_dataset(campioni)
    if not campioni:
        print("\nEval set vuoto: aggiungi almeno 20 mani in eval_set/labels.json.")
        return 0

    gt_ok, discrepanze = verifica_strategia_ground_truth(campioni, regole)
    print(f"  Coerenza strategia(GT) : {gt_ok / len(campioni):6.2%} ({gt_ok}/{len(campioni)})")
    if discrepanze and args.verbose:
        print("  Discrepanze GT vs strategia.py:")
        for d in discrepanze:
            print(f"    - {d}")

    if args.validate_only:
        return 0

    baseline = valuta_baseline(campioni)
    stampa_risultato(baseline)

    if args.mode == "baseline":
        return 0

    estrai_fn = _carica_simbolo(args.parser_module, PARSER_CANDIDATI, "estrai_crops_tavolo")
    classifica_fn = _carica_simbolo(args.classifier_module, CLASSIFIER_CANDIDATI, "classifica")

    if estrai_fn is None or classifica_fn is None:
        mancanti = []
        if estrai_fn is None:
            mancanti.append("Persona 3 (estrai_crops_tavolo)")
        if classifica_fn is None:
            mancanti.append("Persona 1 (classifica)")
        msg = f"\nModuli non ancora presenti: {', '.join(mancanti)}."
        if args.mode == "full":
            print(msg, file=sys.stderr)
            return 2
        print(msg + " Eseguita solo la baseline.")
        return 0

    risultato, dettagli = valuta_pipeline(
        campioni, estrai_fn, classifica_fn, mossa_ottimale, regole=regole
    )
    stampa_risultato(risultato, baseline=baseline)

    if dettagli and args.verbose:
        print("\nDettaglio errori pipeline:")
        for d in dettagli:
            print(f"  - {d}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
