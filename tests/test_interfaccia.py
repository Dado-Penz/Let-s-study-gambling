"""Contratto con le altre persone: input/output di mossa_ottimale come nel README."""

import itertools

import pytest

from strategia import ETICHETTE, MOSSE, mossa_ottimale


def test_tutte_le_mani_da_due_carte_danno_una_mossa_valida():
    for c1, c2, banco in itertools.product(ETICHETTE, ETICHETTE, ETICHETTE):
        assert mossa_ottimale([c1, c2], banco) in MOSSE


def test_mani_da_tre_carte_mai_double_o_split():
    for c1, c2, c3, banco in itertools.product(ETICHETTE, repeat=4):
        assert mossa_ottimale([c1, c2, c3], banco) in ("Hit", "Stand")


@pytest.mark.parametrize("carte, banco", [(["X", "5"], "6"), (["5", "6"], "1"), (["11"], "A")])
def test_etichette_non_valide(carte, banco):
    with pytest.raises(ValueError, match="Carta non valida"):
        mossa_ottimale(carte, banco)


def test_mano_vuota():
    with pytest.raises(ValueError):
        mossa_ottimale([], "6")


def test_figure_e_spazi_tollerati():
    assert mossa_ottimale(["K", " q"], "6") == mossa_ottimale(["10", "10"], "6") == "Stand"


def test_sballato_o_21_non_solleva():
    assert mossa_ottimale(["10", "8", "9"], "6") == "Stand"
    assert mossa_ottimale(["7", "7", "7"], "10") == "Stand"
