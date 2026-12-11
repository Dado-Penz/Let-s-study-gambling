"""Valore atteso (EV) delle mosse e vantaggio del banco.

L'EV è quanto si vince (o si perde) in media per ogni euro puntato:
+0,20 = in media si guadagnano 20 centesimi, -0,50 = se ne perdono 50.

Calcolo esatto con il "mazzo infinito": ogni carta esce sempre con la stessa probabilità
(1/13 per A e per 2..9, 4/13 per il 10, che comprende J, Q e K). Con 6 mazzi i numeri
cambiano di pochi centesimi di punto percentuale. Lo split è calcolato senza ri-split.

Interfaccia (table_eye.py la trova da sola):
    calcola_ev(carte_giocatore, carta_banco) -> {"ev_azioni": {"Hit": .., "Stand": .., ...}, "migliore": ...}
    vantaggio_banco() -> float    # es. 0.005 = il banco vince in media lo 0,5% di ogni puntata
"""

from functools import lru_cache

from regole import REGOLE_DEFAULT, Regole
from strategia import DOUBLE, HIT, SPLIT, STAND, mossa_ottimale, valore_carta

# Valore delle carte con l'asso che conta 1 (se può valere 11 lo decide _totale)
PROB = {c: (4 / 13 if c == 10 else 1 / 13) for c in range(1, 11)}
SBALLA = "sballa"


def _totale(somma: int, asso: bool) -> int:
    """Totale migliore della mano: un asso vale 11 se non si sballa."""
    return somma + 10 if asso and somma + 10 <= 21 else somma


def _valore(carta: str) -> int:
    v = valore_carta(carta)
    return 1 if v == 11 else v


# ---------------------------------------------------------------- banco


@lru_cache(maxsize=None)
def _banco_da(somma: int, asso: bool, h17: bool) -> dict:
    """Probabilità dei punteggi finali del banco partendo da una mano (somma, asso)."""
    tot = _totale(somma, asso)
    morbido = asso and somma + 10 <= 21
    if tot > 21:
        return {SBALLA: 1.0}
    if tot > 17 or (tot == 17 and not (morbido and h17)):  # il banco si ferma
        return {tot: 1.0}
    dist: dict = {}
    for c, p in PROB.items():  # il banco deve chiedere carta
        for esito, q in _banco_da(somma + c, asso or c == 1, h17).items():
            dist[esito] = dist.get(esito, 0.0) + p * q
    return dist


@lru_cache(maxsize=None)
def distribuzione_banco(scoperta: int, regole: Regole = REGOLE_DEFAULT) -> dict:
    """Punteggi finali del banco data la carta scoperta (1 = asso).

    Con il "peek" il banco ha già controllato di non avere blackjack:
    con l'asso scoperto la carta coperta non è un 10, con il 10 non è un asso.
    """
    coperta = dict(PROB)
    if regole.peek and scoperta == 1:
        del coperta[10]
    if regole.peek and scoperta == 10:
        del coperta[1]
    norm = sum(coperta.values())
    dist: dict = {}
    for c, p in coperta.items():
        for esito, q in _banco_da(scoperta + c, scoperta == 1 or c == 1, regole.banco_pesca_soft17).items():
            dist[esito] = dist.get(esito, 0.0) + p / norm * q
    return dist


# ---------------------------------------------------------------- giocatore


def _ev_stai(tot: int, scoperta: int, regole: Regole) -> float:
    """EV se il giocatore sta con il totale `tot`."""
    if tot > 21:
        return -1.0
    ev = 0.0
    for esito, p in distribuzione_banco(scoperta, regole).items():
        if esito == SBALLA or tot > esito:
            ev += p
        elif tot < esito:
            ev -= p
    return ev


@lru_cache(maxsize=None)
def _ev_migliore(somma: int, asso: bool, scoperta: int, regole: Regole) -> float:
    """EV giocando al meglio tra Stand e Hit (dopo la prima carta non si raddoppia)."""
    tot = _totale(somma, asso)
    if tot > 21:
        return -1.0
    return max(_ev_stai(tot, scoperta, regole), _ev_carta(somma, asso, scoperta, regole))


def _ev_carta(somma: int, asso: bool, scoperta: int, regole: Regole) -> float:
    """EV se il giocatore chiede una carta e poi continua al meglio."""
    return sum(p * _ev_migliore(somma + c, asso or c == 1, scoperta, regole) for c, p in PROB.items())


def _ev_raddoppia(somma: int, asso: bool, scoperta: int, regole: Regole) -> float:
    """EV del Double: puntata doppia, una sola carta e poi si sta."""
    return 2 * sum(
        p * _ev_stai(_totale(somma + c, asso or c == 1), scoperta, regole) for c, p in PROB.items()
    )


def _ev_dividi(v: int, scoperta: int, regole: Regole) -> float:
    """EV dello Split di una coppia di valore v: due mani, ognuna parte da una carta v."""
    ev_mano = 0.0
    for c, p in PROB.items():
        somma, asso = v + c, v == 1 or c == 1
        if v == 1:  # assi divisi: una sola carta per mano (A+10 vale 21, non blackjack)
            ev_mano += p * _ev_stai(_totale(somma, asso), scoperta, regole)
            continue
        ev = _ev_migliore(somma, asso, scoperta, regole)
        if regole.raddoppio_dopo_split:
            ev = max(ev, _ev_raddoppia(somma, asso, scoperta, regole))
        ev_mano += p * ev
    return 2 * ev_mano


def calcola_ev(carte_giocatore: list[str], carta_banco: str, regole: Regole = REGOLE_DEFAULT) -> dict:
    """EV di ogni mossa possibile per la mano del giocatore contro la carta del banco.

    Restituisce {"ev_azioni": {mossa: ev}, "migliore": mossa con l'EV più alto}.
    Double e Split compaiono solo con 2 carte (Split solo se hanno lo stesso valore).
    """
    valori = [_valore(c) for c in carte_giocatore]
    if not valori:
        raise ValueError("La mano del giocatore è vuota")
    scoperta = _valore(carta_banco)
    somma, asso = sum(valori), 1 in valori
    ev = {
        STAND: _ev_stai(_totale(somma, asso), scoperta, regole),
        HIT: _ev_carta(somma, asso, scoperta, regole),
    }
    if len(valori) == 2:
        ev[DOUBLE] = _ev_raddoppia(somma, asso, scoperta, regole)
        if valori[0] == valori[1]:
            ev[SPLIT] = _ev_dividi(valori[0], scoperta, regole)
    return {"ev_azioni": ev, "migliore": max(ev, key=ev.get)}


def vantaggio_banco(regole: Regole = REGOLE_DEFAULT) -> float:
    """Quanto vince il banco in media per ogni euro puntato, seguendo i consigli di strategia.py.

    Somma su tutte le prime mani possibili (2 carte del giocatore + carta scoperta del banco),
    ognuna pesata con la sua probabilità. Positivo = il banco è in vantaggio.
    """
    etichetta = {c: ("A" if c == 1 else str(c)) for c in PROB}
    ev_totale = 0.0
    for b, pb in PROB.items():
        # probabilità che il banco abbia blackjack (con il peek lo si scopre subito)
        p_bj_banco = PROB[10] if b == 1 else PROB[1] if b == 10 else 0.0
        for c1, p1 in PROB.items():
            for c2, p2 in PROB.items():
                if {c1, c2} == {1, 10}:  # blackjack del giocatore: pareggio solo con il blackjack del banco
                    ev = (1 - p_bj_banco) * regole.pagamento_blackjack
                else:
                    carte = [etichetta[c1], etichetta[c2]]
                    mossa = mossa_ottimale(carte, etichetta[b], regole=regole)
                    ev_mossa = calcola_ev(carte, etichetta[b], regole)["ev_azioni"][mossa]
                    ev = p_bj_banco * -1 + (1 - p_bj_banco) * ev_mossa
                ev_totale += pb * p1 * p2 * ev
    return -ev_totale


if __name__ == "__main__":
    print(f"Vantaggio del banco seguendo i consigli: {vantaggio_banco() * 100:.2f}% di ogni puntata")
    for carte, banco in [(["10", "6"], "10"), (["6", "5"], "8"), (["8", "8"], "10"), (["A", "7"], "9")]:
        r = calcola_ev(carte, banco)
        evs = ", ".join(f"{m} {v:+.3f}" for m, v in r["ev_azioni"].items())
        print(f"{'+'.join(carte)} contro {banco}: {evs}  -> migliore {r['migliore']}")
