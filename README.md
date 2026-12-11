# Table Eye — Specifiche Tecniche & Ruoli

## Architettura & Interfacce Concordate
- **Classi carte (10 classi):** `["A", "2", "3", "4", "5", "6", "7", "8", "9", "10"]` (J, Q, K -> `"10"`).
- **Persona 1 (Classificatore):** `classifica(crop_img) -> str`
- **Persona 2 (Motore Strategia):** `mossa_ottimale(carte_giocatore: list[str], carta_banco: str) -> str` (output: `"Hit"`, `"Stand"`, `"Double"`, `"Split"`).
- **Persona 3 (Screen Parser & UI):** `estrai_crops_tavolo(img_path_o_frame) -> tuple[list[np.ndarray], np.ndarray]` (ritaglia angolo in alto a sinistra).
- **Persona 4 (Eval & Demo):** `eval_set/` (almeno 20 mani bilanciate) + `evaluate.py` (accuracy carte + accuracy mossa E2E vs baseline).

## Vincoli Hackathon
- Baseline ed Eval Set bloccati entro le 15:30 (Checkpoint 3) e non modificabili durante la settimana.
- Tecnologia mai vista (da integrare a casa): MediaPipe Hands per gesture Hit/Stand + `pyautogui`.
- Tracciare ogni uso di assistenti AI e modifiche in `registro.md`.
