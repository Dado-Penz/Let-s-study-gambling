"""Test del calcolo dell'EV (ev.py) e del collegamento con l'overlay (table_eye.py)."""

import pytest

from ev import calcola_ev, distribuzione_banco, vantaggio_banco
from regole import Regole
from strategia import DOUBLE, HIT, SPLIT, STAND, mossa_ottimale

ETICHETTE = ["A", "2", "3", "4", "5", "6", "7", "8", "9", "10"]


@pytest.mark.parametrize("scoperta", range(1, 11))
def test_probabilita_del_banco_sommano_a_uno(scoperta: int) -> None:
    assert sum(distribuzione_banco(scoperta).values()) == pytest.approx(1.0)


def test_valori_noti_mazzo_infinito() -> None:
    # 16 duro contro 10 (S17, dopo il peek): stare vale circa -0,540 per euro puntato
    assert calcola_ev(["10", "6"], "10")["ev_azioni"][STAND] == pytest.approx(-0.540, abs=0.002)
    # 11 contro 6: raddoppiare è la mossa migliore e conviene (EV positivo)
    r = calcola_ev(["6", "5"], "6")
    assert r["migliore"] == DOUBLE and r["ev_azioni"][DOUBLE] > 0.6


def test_mosse_disponibili() -> None:
    assert set(calcola_ev(["8", "8"], "10")["ev_azioni"]) == {HIT, STAND, DOUBLE, SPLIT}
    assert set(calcola_ev(["2", "3", "4"], "10")["ev_azioni"]) == {HIT, STAND}  # 3 carte: niente Double


def test_il_banco_resta_in_vantaggio() -> None:
    v = vantaggio_banco()
    assert 0.003 < v < 0.008  # circa 0,5%: positivo = vince il banco
    # con il blackjack pagato 6:5 il banco guadagna molto di più
    assert vantaggio_banco(Regole(pagamento_blackjack=1.2)) > v + 0.01


def test_strategia_quasi_sempre_uguale_all_ev_massimo() -> None:
    diverse = 0
    for b in ETICHETTE:
        for c1 in ETICHETTE:
            for c2 in ETICHETTE:
                if {c1, c2} == {"A", "10"}:
                    continue
                r = calcola_ev([c1, c2], b)
                mossa = mossa_ottimale([c1, c2], b)
                diverse += mossa != r["migliore"]
                # anche quando diversa, la mossa consigliata perde al massimo 1 centesimo
                assert r["ev_azioni"][r["migliore"]] - r["ev_azioni"][mossa] < 0.01
    assert diverse <= 4


def test_overlay_riceve_l_ev() -> None:
    import table_eye

    r = table_eye.consiglio(["10", "6"], "10")
    assert r["ev"] is not None and r["ev"] < 0
    assert "0,57 €" in table_eye.testo_vantaggio_banco()
