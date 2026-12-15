# Table Eye — coach di Blackjack

Table Eye guarda un gioco di blackjack gratuito aperto sullo schermo, legge le carte, consiglia la
mossa migliore (Basic Strategy) con il suo valore atteso (EV) e mostra che, anche seguendo i
consigli, il banco resta in vantaggio.

Progetto finale ITS di Leonardo, Vlad, Federico e Davide.

## Come funziona
```
schermo ──mss──▶ screen_parser.py ──angoli delle carte──▶ classifier/ ──"A".."10"──▶ strategia.py + ev.py ──▶ overlay (table_eye.py)
```
1. **Cattura** (`table_eye.py`): `mss` fotografa la zona del gioco 5 volte al secondo.
2. **Ritaglio** (`screen_parser.py`): trova le carte del banco e del giocatore (anche sovrapposte o su due righe) e ritaglia l'angolo in alto a sinistra con valore e seme.
3. **Classificatore** (`classifier/`): rete MobileNetV2 (transfer learning, Keras) che legge l'angolo e restituisce `"A"`, `"2"`…`"10"` oppure `"?"` se non è sicura.
4. **Strategia** (`strategia.py`, `regole.py`): mossa di Basic Strategy (Hit, Stand, Double, Split) per 6 mazzi, banco che sta su 17 morbido, raddoppio dopo lo split.
5. **EV** (`ev.py`): valore atteso esatto di ogni mossa e vantaggio del banco.
6. **Overlay** (`table_eye.py`): finestrella sempre in primo piano con le carte lette, la mossa, l'EV e una spiegazione.

![Overlay accanto al gioco](docs/overlay_mano_23.png)

## Installazione
Serve Python 3.10 o più recente (provato con 3.12 su Windows).
```bash
python -m venv .venv
.venv\Scripts\activate          # su macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```
Il modello è già nel repo (`models/card_classifier.keras`, 9,7 MB).

## Avvio della demo
Il modo più comodo è l'interfaccia di prova:
```bash
python demo_gui.py
```
- **Dal vivo**: "Scegli la zona del gioco" (trascina un rettangolo sul tavolo verde e premi INVIO), poi la lettura parte da sola e a destra compaiono carte lette, mossa consigliata ed EV.
- **Prova senza gioco**: le 29 mani di `eval_set/` con le carte attese, "Prova tutte le 29 mani" e la "mano finta" (uno screenshot a grandezza vera da usare come zona dal vivo, senza aprire il gioco).
- `python demo_gui.py --autotest` prova tutto da solo (29 mani + lettura dal vivo della mano finta) ed esce con 0 se va bene.

In alternativa, solo l'overlay accanto al gioco:
1. Apri il gioco di blackjack nel browser, con lo zoom al 100%.
2. Scegli la zona del tavolo (solo il tavolo verde con le carte, senza i pulsanti):
   ```bash
   python table_eye.py --seleziona
   ```
   La zona viene salvata in `config.json` (la stessa usata da `demo_gui.py`). Le volte successive basta `python table_eye.py`.
3. Gioca: quando le carte restano ferme per qualche frame l'overlay mostra la mossa consigliata.

Altri comandi utili:
```bash
python table_eye.py --debug                              # mostra anche i riquadri delle carte trovate
python table_eye.py --immagine eval_set/images/Hand_9.png # prova su uno screenshot salvato
python ev.py                                             # vantaggio del banco ed EV di alcune mani
```

## Test e valutazione
```bash
python -m pytest -q        # 72 test: ritaglio, classificatore, strategia, EV, valutazione
python evaluate.py         # accuracy su eval_set/ (29 mani annotate) contro la baseline
```

## Risultati
Sui 29 screenshot di `eval_set/` (93 carte), con `evaluate.py`:

| Versione | Carte lette giuste | Mossa giusta |
|---|---|---|
| Baseline (carta sempre "10", mossa sempre Stand) | 29,0% | 48,3% |
| Prima versione del ritaglio | 76,3% | 48,3% |
| **Versione finale** | **100% (93/93)** | **100% (29/29)** |

- Classificatore da solo (80 angoli ritagliati dagli screenshot): baseline 27,5%, senza augmentation 95,0%, con augmentation "da schermo" 96,2%. Sul test del dataset Kaggle: 30,8% / 91,2% / 90,0%.
- Vantaggio del banco seguendo i consigli: **0,57%** di ogni puntata (blackjack 3:2). Con il blackjack pagato 6:5 sale oltre l'1,9%.
- Dettagli, grafici e limiti: `classifier/results/RIASSUNTO_SLIDE.md`.

**Attenzione:** il ritaglio è stato corretto guardando gli stessi screenshot della valutazione, quindi il 100% è ottimistico: su mani nuove ci aspettiamo qualche errore.

## Interfacce tra i moduli
- **Classi delle carte (10):** `["A", "2", "3", "4", "5", "6", "7", "8", "9", "10"]` (J, Q, K → `"10"`).
- **Classificatore:** `classifica(crop_img) -> str` (angolo BGR come lo dà OpenCV; `"?"` se la confidenza è sotto 0,60).
- **Strategia:** `mossa_ottimale(carte_giocatore: list[str], carta_banco: str) -> str` (`"Hit"`, `"Stand"`, `"Double"`, `"Split"`).
- **EV:** `calcola_ev(carte_giocatore, carta_banco) -> {"ev_azioni": {mossa: ev}, "migliore": mossa}`, `vantaggio_banco() -> float`.
- **Ritaglio:** `estrai_crops_tavolo(img_path_o_frame) -> tuple[list[np.ndarray], np.ndarray]` (angoli del giocatore, angolo del banco).
- **Valutazione:** `eval_set/` (29 mani annotate) + `evaluate.py` (accuracy carte + accuracy mossa contro la baseline).

## Limiti
- Funziona con un solo gioco online (quello di `eval_set/`): un altro gioco con carte o tavolo diversi richiede di rivedere il ritaglio e probabilmente un fine-tuning del classificatore. Esempio: sul blackjack del Washington Post (carta coperta del banco a sinistra, carte storte e molto sovrapposte) il ritaglio legge il dorso come una carta e trova una carta sola su due.
- Il calcolo dell'EV usa il "mazzo infinito" (ogni carta ha sempre la stessa probabilità) e non conta il ri-split: con 6 mazzi i numeri cambiano di pochi centesimi di punto.
- Leggere una mano richiede 0,4–0,7 secondi su CPU: il consiglio arriva con un piccolo ritardo.

## Struttura del repo
```
table_eye.py        cattura dello schermo e overlay (avvio della demo)
screen_parser.py    ritaglio delle carte e degli angoli
classifier/         classificatore delle carte (training su Colab: train.ipynb)
models/             modelli addestrati + labels.json
strategia.py        Basic Strategy          regole.py   regole del tavolo
ev.py               valore atteso e vantaggio del banco
evaluate.py         valutazione su eval_set/
eval_set/           29 screenshot annotati
tests/              test automatici
registro.md         registro dell'uso di assistenti AI
```

## Vincoli dell'hackathon
- Baseline ed eval set bloccati entro le 15:30 (Checkpoint 3).
- Tecnologia mai vista (da integrare a casa): MediaPipe Hands per i gesti Hit/Stand + `pyautogui`.
- Ogni uso di assistenti AI è tracciato in `registro.md`.
