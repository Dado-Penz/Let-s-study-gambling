"""Test per lo script di valutazione (Persona 4)."""

import json
import tempfile
import unittest
from pathlib import Path

from evaluate import (
    carica_eval_set,
    main,
    valuta_baseline,
    valuta_pipeline,
    verifica_strategia_ground_truth,
)


def _scrivi_dataset_temporaneo(tmpdir: Path, campioni: list[dict]) -> Path:
    img_dir = tmpdir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    for c in campioni:
        if "immagine" in c:
            (tmpdir / c["immagine"]).write_bytes(b"fake-png")
    labels_path = tmpdir / "labels.json"
    labels_path.write_text(
        json.dumps({"regole_tavolo": {"mazzi": 6}, "campioni": campioni}),
        encoding="utf-8",
    )
    return labels_path


class TestEvaluate(unittest.TestCase):
    def test_carica_eval_set_valido(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _scrivi_dataset_temporaneo(
                Path(tmp),
                [
                    {
                        "id": "h1",
                        "immagine": "images/h1.png",
                        "carte_giocatore": ["10", "6"],
                        "carta_banco": "10",
                        "mossa_corretta": "Hit",
                    }
                ],
            )
            regole, campioni, errori = carica_eval_set(path)
            self.assertEqual(regole.mazzi, 6)
            self.assertEqual(len(campioni), 1)
            self.assertEqual(errori, [])

    def test_carica_eval_set_rifiuta_figure_non_normalizzate_e_immagini_mancanti(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmpdir = Path(tmp)
            labels_path = tmpdir / "labels.json"
            labels_path.write_text(
                json.dumps(
                    {
                        "campioni": [
                            {
                                "id": "bad_card",
                                "immagine": "images/missing.png",
                                "carte_giocatore": ["K", "6"],
                                "carta_banco": "10",
                                "mossa_corretta": "Hit",
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            _, campioni, errori = carica_eval_set(labels_path, verifica_immagini=True)
            self.assertEqual(campioni, [])
            self.assertEqual(len(errori), 1)

            _, campioni_no_img, errori_no_img = carica_eval_set(
                labels_path, verifica_immagini=False
            )
            self.assertEqual(campioni_no_img, [])
            self.assertIn("carte giocatore non valide ['K']", errori_no_img[0])

    def test_valuta_baseline_e_pipeline_perfetta(self):
        campioni = [
            {
                "id": "h1",
                "immagine": "images/h1.png",
                "_immagine_abs": Path("images/h1.png"),
                "carte_giocatore": ["8", "8"],
                "carta_banco": "10",
                "mossa_corretta": "Split",
            },
            {
                "id": "h2",
                "immagine": "images/h2.png",
                "_immagine_abs": Path("images/h2.png"),
                "carte_giocatore": ["10", "10"],
                "carta_banco": "6",
                "mossa_corretta": "Stand",
            },
        ]

        baseline = valuta_baseline(campioni)
        # 6 carte totali, solo due "10" in h2 + una "10" in h1 = 3/6
        self.assertAlmostEqual(baseline.accuracy_carte, 3 / 6)
        self.assertAlmostEqual(baseline.accuracy_mossa, 1 / 2)

        mappa_carte = {
            "images/h1.png": (["8", "8"], "10"),
            "images/h2.png": (["10", "10"], "6"),
        }

        def fake_parser(img_path: str):
            norm = img_path.replace("\\", "/")
            for k, val in mappa_carte.items():
                if norm.endswith(k):
                    return val
            raise FileNotFoundError(img_path)

        risultato, dettagli = valuta_pipeline(
            campioni,
            estrai_crops_fn=fake_parser,
            classifica_fn=lambda crop: crop,
        )
        self.assertEqual(risultato.accuracy_carte, 1.0)
        self.assertEqual(risultato.accuracy_mossa, 1.0)
        self.assertEqual(dettagli, [])

    def test_valuta_pipeline_gestisce_count_mismatch(self):
        campioni = [
            {
                "id": "h1",
                "immagine": "images/h1.png",
                "_immagine_abs": Path("images/h1.png"),
                "carte_giocatore": ["10", "7"],
                "carta_banco": "10",
                "mossa_corretta": "Stand",
            }
        ]
        risultato, dettagli = valuta_pipeline(
            campioni,
            estrai_crops_fn=lambda _: (["10"], "10"),  # manca 1 crop giocatore
            classifica_fn=lambda crop: crop,
        )
        self.assertEqual(risultato.errori_conteggio_crops, 1)
        self.assertAlmostEqual(risultato.accuracy_carte, 2 / 3)
        self.assertEqual(risultato.accuracy_mossa, 0.0)
        self.assertTrue(dettagli)

    def test_verifica_strategia_gt_e_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _scrivi_dataset_temporaneo(
                Path(tmp),
                [
                    {
                        "id": "h1",
                        "immagine": "images/h1.png",
                        "carte_giocatore": ["A", "7"],
                        "carta_banco": "3",
                        "mossa_corretta": "Double",
                    }
                ],
            )
            regole, campioni, errori = carica_eval_set(path)
            self.assertEqual(errori, [])
            ok, discrepanze = verifica_strategia_ground_truth(campioni, regole)
            self.assertEqual(ok, 1)
            self.assertEqual(discrepanze, [])

            self.assertEqual(main(["--dataset", str(path), "--validate-only"]), 0)
            self.assertEqual(main(["--dataset", str(path), "--mode", "baseline"]), 0)


if __name__ == "__main__":
    unittest.main()
