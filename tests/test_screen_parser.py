"""Test Persona 3: estrai_crops_tavolo (contratto README/P4), rilevamento carte e overlay."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import pytest

import screen_parser
import table_eye
from screen_parser import Classificatore, angolo, estrai_crops_tavolo, leggi_tavolo
from strategia import ETICHETTE

CW, CH = 100, 140


def disegna_carta(img: np.ndarray, x: int, y: int, lab: str) -> None:
    cv2.rectangle(img, (x, y), (x + CW, y + CH), (255, 255, 255), -1)
    cv2.rectangle(img, (x, y), (x + CW, y + CH), (120, 120, 120), 1)
    scala = 0.7 if len(lab) > 1 else 0.85
    cv2.putText(img, lab, (x + 3, y + 26), cv2.FONT_HERSHEY_SIMPLEX, scala, (0, 0, 0), 2)
    cv2.putText(img, lab, (x + 35, y + 85), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 3)


def crea_tavolo(banco: str | None, mani: list[list[str]], *, bottone: bool = False) -> np.ndarray:
    img = np.full((600, 900, 3), (40, 120, 30), np.uint8)
    if banco:
        disegna_carta(img, 300, 60, banco)
        cv2.rectangle(img, (330, 60), (430, 200), (120, 40, 40), -1)  # carta coperta del banco
    x0 = 150
    for mano in mani:
        for i, l in enumerate(mano):
            disegna_carta(img, x0 + i * 35, 380, l)
        x0 += 35 * (len(mano) - 1) + CW + 60
    if bottone:  # pulsante bianco "HIT" del gioco: deve essere ignorato
        cv2.rectangle(img, (700, 540), (860, 585), (255, 255, 255), -1)
        cv2.putText(img, "HIT", (750, 572), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)
    return img


@pytest.fixture(scope="module")
def clf_template() -> Classificatore:
    with tempfile.TemporaryDirectory() as tmp:
        for l in ETICHETTE:
            img = np.full((200, 200, 3), (40, 120, 30), np.uint8)
            disegna_carta(img, 20, 20, l)
            cv2.imwrite(os.path.join(tmp, f"{l}_t.png"), angolo(img, (20, 20, CW, CH)))
        yield Classificatore(tmp, classifica_fn=screen_parser._USA_TEMPLATE)


def test_contratto_estrai_crops_tavolo_da_frame_e_da_path(
    tmp_path: Path, clf_template: Classificatore
) -> None:
    """Verifica la firma concordata in README ed evaluate.py (sia array numpy sia path file)."""
    frame = crea_tavolo("9", [["10", "6", "2"]])
    crops_g, crop_b = estrai_crops_tavolo(frame)

    assert isinstance(crops_g, list) and len(crops_g) == 3
    assert all(isinstance(c, np.ndarray) and c.ndim == 3 and c.size > 0 for c in crops_g)
    assert isinstance(crop_b, np.ndarray) and crop_b.ndim == 3 and crop_b.size > 0
    assert [clf_template(c) for c in crops_g] == ["10", "6", "2"]
    assert clf_template(crop_b) == "9"

    img_path = tmp_path / "hand_01.png"
    cv2.imwrite(str(img_path), frame)
    crops_g_file, crop_b_file = estrai_crops_tavolo(str(img_path))
    assert [clf_template(c) for c in crops_g_file] == ["10", "6", "2"]
    assert clf_template(crop_b_file) == "9"


def test_estrai_crops_tavolo_errori_su_tavolo_incompleto(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="banco"):
        estrai_crops_tavolo(crea_tavolo(None, [["10", "6"]]))
    with pytest.raises(ValueError, match="giocatore"):
        estrai_crops_tavolo(crea_tavolo("9", []))
    with pytest.raises(FileNotFoundError):
        estrai_crops_tavolo(tmp_path / "non_esiste.png")


@pytest.mark.parametrize(
    "banco, mano, mossa_attesa",
    [
        ("9", ["10", "6"], "Hit"),
        ("6", ["5", "6"], "Double"),
        ("A", ["8", "8"], "Split"),
        ("4", ["A", "2", "5"], "Stand"),
        ("10", ["3", "4", "2", "2"], "Hit"),
        ("2", ["10", "7"], "Stand"),
    ],
)
def test_pipeline_completa_con_strategia_p2(
    clf_template: Classificatore, banco: str, mano: list[str], mossa_attesa: str
) -> None:
    lettura = leggi_tavolo(crea_tavolo(banco, [mano]), clf_template)
    assert lettura.mani == [mano]
    assert lettura.banco == banco
    cs = table_eye.consigli(lettura)
    assert cs[0][1]["mossa"] == mossa_attesa


def test_split_due_mani_separate(clf_template: Classificatore) -> None:
    lettura = leggi_tavolo(crea_tavolo("6", [["8", "3"], ["8", "10"]]), clf_template)
    assert lettura.mani == [["8", "3"], ["8", "10"]]
    assert [r["mossa"] for _, r in table_eye.consigli(lettura)] == ["Double", "Stand"]


def test_quarta_carta_su_seconda_riga(clf_template: Classificatore) -> None:
    """Dalla 4a carta il gioco mette le carte su una seconda riga più in basso (eval_set hand_23)."""
    img = crea_tavolo("9", [])
    for i, l in enumerate(["3", "2", "10"]):
        disegna_carta(img, 150 + i * 35, 360, l)
    disegna_carta(img, 120, 420, "5")  # copre in basso a sinistra le prime due carte
    lettura = leggi_tavolo(img, clf_template)
    assert lettura.mani == [["3", "2", "10", "5"]]  # nell'ordine in cui sono state date
    assert lettura.banco == "9"


def test_pulsante_bianco_ignorato(clf_template: Classificatore) -> None:
    lettura = leggi_tavolo(crea_tavolo("9", [["10", "6"]], bottone=True), clf_template)
    assert lettura.mani == [["10", "6"]]


def test_carta_non_riconosciuta_blocca_consiglio_errato(clf_template: Classificatore) -> None:
    clf_parziale = Classificatore(classifica_fn=screen_parser._USA_TEMPLATE)
    clf_parziale.template = [t for t in clf_template.template if t[0] != "6"]
    lettura = leggi_tavolo(crea_tavolo("9", [["10", "6"]]), clf_parziale)
    assert lettura.incerta
    assert table_eye.consigli(lettura) == []


def test_integrazione_classifica_persona1() -> None:
    """Se Persona 1 fornisce classifica(crop), Classificatore la usa e normalizza J/Q/K -> 10."""
    clf_p1 = Classificatore(classifica_fn=lambda crop: "K")
    assert clf_p1.pronto
    crop_finto = np.zeros((20, 20, 3), dtype=np.uint8)
    assert clf_p1(crop_finto) == "10"
    assert screen_parser.normalizza("Ace") == "A"


def test_blackjack_e_sballato() -> None:
    assert table_eye.consiglio(["A", "10"], "9")["mossa"] == "Blackjack!"
    assert table_eye.consiglio(["10", "6", "9"], "9")["mossa"] == "Sballato"


def test_overlay_aggiorna_solo_quando_cambiano_le_carte(clf_template: Classificatore) -> None:
    frames = [crea_tavolo("9", [["10", "6"]])] * 5 + [crea_tavolo("9", [["10", "6", "2"]])] * 4
    reg = {"left": 0, "top": 0, "width": 900, "height": 600}
    ov = table_eye.Overlay(reg, clf_template)
    ov.root.after = lambda *a, **k: None  # type: ignore[method-assign]
    try:
        with mock.patch.object(table_eye, "grab", side_effect=frames), mock.patch.object(
            ov, "aggiorna_ui", wraps=ov.aggiorna_ui
        ) as spia:
            for _ in frames:
                ov.ciclo()
            ov.root.update()
            assert spia.call_count == 2  # 1 volta per mano iniziale + 1 volta dopo la carta pescata
            assert "Stand" in ov.l_mossa.cget("text")
    finally:
        ov.chiudi()
