# Registro uso assistenti AI

| Data | Persona | Strumento | Cosa è stato chiesto | Cosa è stato generato / modificato |
|---|---|---|---|---|
| 11/12/2026 | P2 (Leonardo) | Claude Code (Claude Opus 5.5) | Analisi del repo e del README, piano di implementazione del motore Basic Strategy ed EV | Piano di lavoro P2 (non nel repo) |
| 11/12/2026 | P2 (Leonardo) | Claude Code (Claude Opus 5.5) | Scrivere `mossa_ottimale` secondo l'interfaccia del README, con test | `strategia.py`, `regole.py`, `tests/test_strategia.py`, `tests/test_interfaccia.py`, `conftest.py`, `.gitignore`. Tabella stampata e verificata a mano contro la tabella standard 6 mazzi S17 DAS |
| 11/12/2026 | P3 (Vlad) | Antigravity | Implementare cattura schermo con `mss`, ritaglio automatico carte/angoli (`estrai_crops_tavolo`), separazione banco/giocatore e overlay Tkinter con aggiornamento solo al cambio carte | `screen_parser.py`, `table_eye.py`, `tests/test_screen_parser.py`, `.gitignore` |
| 11/12/2026 | P4 | Antigravity (Gemini) | Creare `README.md` con specifiche tecniche, analizzare branch P2 e preparare branch `p4/eval-demo` | `README.md`, `eval_set/` (struttura e template `labels.json`), `evaluate.py` (metriche + baseline + integrazione `strategia.py`), `tests/test_evaluate.py` |
