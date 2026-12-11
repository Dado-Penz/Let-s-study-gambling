"""Mani note di basic strategy (6 mazzi, S17, DAS, niente surrender)."""

import pytest

from regole import Regole
from strategia import mossa_ottimale, valuta_mano

MANI_NOTE = [
    (["8", "8"], "10", "Split"),
    (["A", "A"], "6", "Split"),
    (["10", "10"], "6", "Stand"),
    (["5", "5"], "9", "Double"),
    (["10", "6"], "10", "Hit"),
    (["10", "2"], "4", "Stand"),
    (["10", "2"], "2", "Hit"),
    (["A", "7"], "9", "Hit"),
    (["A", "7"], "3", "Double"),
    (["A", "7"], "2", "Stand"),
    (["A", "6"], "3", "Double"),
    (["9", "9"], "7", "Stand"),
    (["9", "9"], "9", "Split"),
    (["4", "4"], "5", "Split"),
    (["6", "5"], "A", "Hit"),
    (["6", "5"], "10", "Double"),
    (["9", "4"], "2", "Stand"),
    (["A", "10"], "5", "Stand"),
    (["A", "2", "4"], "4", "Hit"),  # 17 morbido con 3 carte: niente Double
    (["A", "2", "4"], "7", "Hit"),
    (["A", "5", "2"], "4", "Stand"),  # 18 morbido, 3 carte: "d" -> Stand
]


@pytest.mark.parametrize("carte, banco, attesa", MANI_NOTE)
def test_mani_note(carte, banco, attesa):
    assert mossa_ottimale(carte, banco) == attesa


@pytest.mark.parametrize(
    "carte, totale, morbida",
    [(["A", "6"], 17, True), (["A", "6", "10"], 17, False), (["A", "A"], 12, True),
     (["A", "A", "A", "8"], 21, True), (["10", "6"], 16, False)],
)
def test_valuta_mano(carte, totale, morbida):
    assert valuta_mano(carte) == (totale, morbida)


def test_coppia_non_divisibile_giocata_come_totale():
    assert mossa_ottimale(["8", "8"], "10", puo_dividere=False) == "Hit"  # 16 vs 10
    assert mossa_ottimale(["A", "A"], "6", puo_dividere=False) == "Hit"  # 12 morbido


def test_varianti_h17():
    h17 = Regole(banco_pesca_soft17=True)
    assert mossa_ottimale(["6", "5"], "A", regole=h17) == "Double"
    assert mossa_ottimale(["A", "7"], "2", regole=h17) == "Double"
    assert mossa_ottimale(["A", "8"], "6", regole=h17) == "Double"


def test_varianti_senza_das():
    no_das = Regole(raddoppio_dopo_split=False)
    assert mossa_ottimale(["2", "2"], "2", regole=no_das) == "Hit"
    assert mossa_ottimale(["4", "4"], "5", regole=no_das) == "Hit"
    assert mossa_ottimale(["6", "6"], "2", regole=no_das) == "Hit"
