"""Regole del tavolo di blackjack: un'unica fonte per strategia e simulatore."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Regole:
    """Regole del tavolo. I default sono il tavolo standard da 6 mazzi."""

    mazzi: int = 6
    banco_pesca_soft17: bool = False  # False = S17 (il banco sta su 17 morbido), True = H17
    raddoppio_dopo_split: bool = True  # DAS
    pagamento_blackjack: float = 1.5  # 3:2
    peek: bool = True  # il banco controlla subito il blackjack con A o 10 scoperto
    max_mani_split: int = 4


REGOLE_DEFAULT = Regole()
