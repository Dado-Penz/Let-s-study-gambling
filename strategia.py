"""Persona 2 — Basic Strategy del blackjack.

Interfaccia concordata (README):
    mossa_ottimale(carte_giocatore: list[str], carta_banco: str) -> str
    con carte in {"A", "2", ..., "10"} e output in {"Hit", "Stand", "Double", "Split"}.
"""

from regole import REGOLE_DEFAULT, Regole

HIT, STAND, DOUBLE, SPLIT = "Hit", "Stand", "Double", "Split"
MOSSE = (HIT, STAND, DOUBLE, SPLIT)
ETICHETTE = ("A", "2", "3", "4", "5", "6", "7", "8", "9", "10")

_VALORI = {"A": 11, "J": 10, "Q": 10, "K": 10, **{str(n): n for n in range(2, 11)}}

# Tabelle: una stringa per riga, un carattere per carta del banco 2,3,4,5,6,7,8,9,10,A.
# H = Hit, S = Stand, D = Double (se non si può: Hit), d = Double (se non si può: Stand)
#                     banco: 23456789TA
_DURE = {
    8:  "HHHHHHHHHH",  # 8 o meno: sempre Hit
    9:  "HDDDDHHHHH",
    10: "DDDDDDDDHH",
    11: "DDDDDDDDDH",  # 11 vs A: Hit con S17 (Double con H17, vedi sotto)
    12: "HHSSSHHHHH",
    13: "SSSSSHHHHH",
    14: "SSSSSHHHHH",
    15: "SSSSSHHHHH",
    16: "SSSSSHHHHH",
    17: "SSSSSSSSSS",  # 17 o più: sempre Stand
}
_MORBIDE = {
    12: "HHHHHHHHHH",  # A,A non divisibili
    13: "HHHDDHHHHH",  # A,2
    14: "HHHDDHHHHH",  # A,3
    15: "HHDDDHHHHH",  # A,4
    16: "HHDDDHHHHH",  # A,5
    17: "HDDDDHHHHH",  # A,6
    18: "SddddSSHHH",  # A,7
    19: "SSSSSSSSSS",  # A,8
    20: "SSSSSSSSSS",  # A,9
}
# Coppie: P = Split, . = non dividere (si gioca come mano dura/morbida).
_COPPIE_DAS = {
    2:  "PPPPPP....",
    3:  "PPPPPP....",
    4:  "...PP.....",
    5:  "..........",  # 5,5 si gioca come 10 duro
    6:  "PPPPP.....",
    7:  "PPPPPP....",
    8:  "PPPPPPPPPP",
    9:  "PPPPP.PP..",
    10: "..........",
    11: "PPPPPPPPPP",
}
_COPPIE_NO_DAS = {
    **_COPPIE_DAS,
    2: "..PPPP....",
    3: "..PPPP....",
    4: "..........",
    6: ".PPPP.....",
}
# Differenze se il banco pesca su 17 morbido (H17).
_DURE_H17 = {**_DURE, 11: "DDDDDDDDDD"}
_MORBIDE_H17 = {**_MORBIDE, 18: "dddddSSHHH", 19: "SSSSdSSSSS"}


def valore_carta(carta: str) -> int:
    """Valore numerico di un'etichetta: "A" -> 11, "2".."10" -> 2..10 (J/Q/K tollerati come 10)."""
    chiave = str(carta).strip().upper()
    if chiave not in _VALORI:
        raise ValueError(f"Carta non valida: {carta!r} (attese: {', '.join(ETICHETTE)})")
    return _VALORI[chiave]


def valuta_mano(carte: list[str]) -> tuple[int, bool]:
    """Totale della mano e se è morbida (un asso conta ancora 11)."""
    valori = [valore_carta(c) for c in carte]
    totale = sum(valori)
    assi_da_11 = valori.count(11)
    while totale > 21 and assi_da_11:
        totale -= 10
        assi_da_11 -= 1
    return totale, assi_da_11 > 0


def mossa_ottimale(
    carte_giocatore: list[str],
    carta_banco: str,
    *,
    puo_raddoppiare: bool | None = None,
    puo_dividere: bool | None = None,
    regole: Regole = REGOLE_DEFAULT,
) -> str:
    """Mossa di basic strategy: "Hit", "Stand", "Double" o "Split".

    puo_raddoppiare / puo_dividere: None = dedotti dalle carte (solo con 2 carte).
    Con totale >= 21 restituisce "Stand" (mai un'eccezione su una lettura sbagliata).
    Solleva ValueError per etichette non valide o mano vuota.
    """
    if not carte_giocatore:
        raise ValueError("La mano del giocatore è vuota")
    banco = valore_carta(carta_banco)
    valori = [valore_carta(c) for c in carte_giocatore]
    colonna = banco - 2  # 2..11 -> 0..9

    if puo_raddoppiare is None:
        puo_raddoppiare = len(valori) == 2
    if puo_dividere is None:
        puo_dividere = len(valori) == 2 and valori[0] == valori[1]

    if puo_dividere and len(valori) == 2 and valori[0] == valori[1]:
        coppie = _COPPIE_DAS if regole.raddoppio_dopo_split else _COPPIE_NO_DAS
        if coppie[valori[0]][colonna] == "P":
            return SPLIT

    totale, morbida = valuta_mano(carte_giocatore)
    if totale >= 21:
        return STAND

    h17 = regole.banco_pesca_soft17
    if morbida:
        codice = (_MORBIDE_H17 if h17 else _MORBIDE)[totale][colonna]
    else:
        codice = (_DURE_H17 if h17 else _DURE)[min(max(totale, 8), 17)][colonna]

    if codice == "D":
        return DOUBLE if puo_raddoppiare else HIT
    if codice == "d":
        return DOUBLE if puo_raddoppiare else STAND
    return HIT if codice == "H" else STAND
