# Table Eye — Classificatore delle carte (Persona 1)

## Il progetto
Table Eye è un coach di Blackjack: legge le carte da un gioco di blackjack gratuito aperto sullo schermo, calcola la mossa ottimale (Basic Strategy) e il valore atteso (EV) e mostra che il banco resta comunque in vantaggio. Progetto finale di gruppo ITS: 4 persone, 8 ore in tutto.

Divisione del gruppo:
- **Persona 1 (io): classificatore delle carte** ← questo è il lavoro su cui mi aiuti
- Persona 2 (Leonardo): motore Basic Strategy + EV (`strategia.py`, `regole.py`)
- Persona 3 (Vlad): cattura dello schermo con `mss`, ritaglio delle carte, integrazione e overlay (`screen_parser.py`, `table_eye.py`)
- Persona 4 (Davide): screenshot annotati, valutazione, slide e demo (`eval_set/`, `evaluate.py` nella radice)

Repo del gruppo: https://github.com/Dado-Penz/Let-s-study-gambling (privato, branch `main`). Il mio lavoro sta in `classifier/` e `models/`; questo file è `classifier/CLAUDE.md`. Ogni uso di assistenti AI va segnato in `registro.md` (regola del README).

**Non modificare il codice degli altri moduli senza chiedermelo prima.**

## Il mio obiettivo
Dato il ritaglio di una carta presa da uno screenshot, restituire il suo valore per il blackjack e la confidenza del modello.

## Contratto dell'interfaccia (quello concordato nel README del repo)
```python
import classifier
classifier.classifica(crop_img) -> str                         # "A", "2", ..., "10" oppure "?"
classifier.classifica_con_confidenza(crop_img) -> tuple[str, float]   # in più, solo mio
```
- `crop_img` è l'angolo in alto a sinistra della carta prodotto da `screen_parser.angolo()` di Persona 3: **BGR** uint8 (H, W, 3), come OpenCV. `classifica()` lo gira in RGB da sola (il training è in RGB).
- `screen_parser.py` ed `evaluate.py` cercano `classifica` nei moduli `classificatore`, `classifier`, `modello`: il mio pacchetto `classifier/` la espone in `__init__.py`.
- Se la confidenza è sotto `SOGLIA_CONFIDENZA` la risposta è `"?"`: `screen_parser.normalizza()` la trasforma in `None`, cioè "carta non letta".
- Il preprocessing in `classifica()` deve restare identico a quello del training (resize, normalizzazione, ordine dei canali).

## Dati
- Training: Kaggle "Cards Image Dataset-Classification" (cartelle `train/`, `valid/`, `test/`, 53 classi, immagini 224x224). Va scaricato su Colab con l'API Kaggle o `kagglehub`.
- Rimappatura a 10 classi: si usa la prima parola del nome della cartella (es. "ace of clubs"). ace→A, two..nine→2..9, ten/jack/queen/king→10. Il joker va scartato. Controlla sempre i nomi reali delle cartelle prima di scrivere la mappa.
- La classe "10" contiene 4 ranghi su 13 (circa il 31% dei dati), quindi è sbilanciata: usa i class weights e guarda l'accuracy per classe, non solo quella totale.
- Screenshot di Persona 4 in `data/screenshots/`:
  - `eval/` → solo per la valutazione, MAI nel training o nel fine-tuning
  - `finetune/` → si può usare per il fine-tuning, deve venire da mani diverse da quelle in `eval/`

## Esperimenti (in quest'ordine)
1. Baseline classe più frequente: predice sempre "10" (circa 31%).
2. Baseline modello: transfer learning senza augmentation, valutato sugli screenshot `eval/`.
3. Modello con augmentation "da schermo": downscale e upscale (pixelatura), compressione JPEG, leggera sfocatura, variazioni di colore e luminosità, piccole rotazioni. Se si classifica l'angolo, aggiungi un ritaglio casuale dell'angolo anche sulle immagini Kaggle.
4. (Solo se serve) Fine-tuning sugli screenshot `finetune/`. Nelle slide va scritto che si tratta dello stesso gioco della valutazione, quindi il risultato è ottimistico.

Segui le convenzioni di `kit_immagini.ipynb` del corso (framework, struttura del notebook). Il backbone da usare è leggero (MobileNet o EfficientNet-B0): prima addestri solo la testa, poi eventualmente sblocchi gli ultimi layer. Il training su Colab con GPU deve restare sotto i 10 minuti.

## Metriche da riportare
- Accuracy sulle singole carte: baseline vs modello vs modello + augmentation (+ fine-tuning)
- Matrice di confusione e accuracy per classe (attenzione ai casi tipici come 6/9, 8/3, A/4)
- Scelta della `SOGLIA_CONFIDENZA` guardando gli errori sugli screenshot
- I risultati vanno salvati in `classifier/results/` (CSV + PNG) per le slide di Persona 4

## Struttura (la mia parte del repo)
```
classifier/
  CLAUDE.md            # questo file
  requirements.txt     # dipendenze del classificatore
  __init__.py          # espone classifica() per screen_parser.py
  prepare_dataset.py   # rimappatura 53 → 10 classi, scarta il joker
  train.ipynb          # gira su Colab
  classifier.py        # classifica() + preprocessing condiviso
  evaluate.py          # accuracy, matrice di confusione, confronto con la baseline
  results/
models/
  card_classifier.keras        # modello finale (con augmentation)
  card_classifier_base.keras   # baseline senza augmentation
  labels.json                  # ordine delle classi usato dal modello
data/                  # solo in locale / su Colab, MAI nel repo
  kaggle/              # dataset originale (53 classi)
  kaggle10/            # dataset rimappato (10 classi)
  screenshots/eval/
  screenshots/finetune/
```

## Decisioni tecniche (prese da Claude, da confermare)
- **Framework: TensorFlow/Keras.** `kit_immagini.ipynb` non era disponibile: se il corso usa PyTorch va riscritto il notebook (il resto cambia poco). → verificare.
- **Backbone: MobileNetV2** (ImageNet), input 224x224. Fase 1: solo la testa, 5 epoche, lr 1e-3. Fase 2: sblocco degli ultimi 50 layer, 4 epoche, lr 1e-4. (Con 20 layer e lr 1e-5 la val_accuracy restava ferma al 75%: test Kaggle 72%.)
- **Augmentation divisa in due:** ritaglio casuale dell'angolo + JPEG immagine per immagine in `tf.data` (CPU); pixelatura, sfocatura, colore e rotazione nel layer `DisturbiSchermo` su tutto il batch (GPU). `DisturbiSchermo` sta solo davanti al modello durante il training e **non viene salvato**. Con tutta l'augmentation su CPU un'epoca durava 80–96 s, ora ~22 s.
- **Normalizzazione dentro al modello** (layer `Rescaling` → [-1, 1]). Così `classifica()` deve solo fare: controllo RGB uint8 → resize bilineare a 224 → float32. La funzione `prepara_immagine()` in `classifier.py` è usata sia dal notebook sia da `classifica()`: è l'unico punto dove sta il preprocessing.
- **Tipo di ritaglio: DECISO `"angolo"`** (le carte del giocatore si sovrappongono). Costante `TIPO_RITAGLIO` in `classifier.py`.
  - Nel training l'angolo viene ritagliato dalle immagini Kaggle: `ANGOLO_ALTEZZA` (0–35%) x `ANGOLO_LARGHEZZA` (0–30%) della carta, fisso per valid/test, casuale (±20% di dimensione, piccolo spostamento) per il train con augmentation.
  - `screen_parser.angolo()` di Persona 3 ritaglia invece 2–30% dell'altezza x 2–24% della larghezza. Simulato sulle carte di prova: stesse risposte (14/16 con entrambi i ritagli), perché il ritaglio casuale del training copre la differenza. Se sugli screenshot veri ci sono errori, riaddestrare con le frazioni di Persona 3.
  - Frazioni 0.35/0.30 controllate su `classifier/results/esempi_augmentation.png`: valore e seme stanno interi nell'angolo delle carte Kaggle. Da ricontrollare sugli screenshot del gioco.
  - Anche gli screenshot di Persona 4 in `eval/` e `finetune/` devono essere ritagli dell'angolo.
- **Formato degli screenshot di valutazione** (da concordare con Persona 4): ritagli già fatti con la funzione di ritaglio di Persona 3, in una cartella per classe: `data/screenshots/eval/<valore>/*.png` (valore in A, 2..10). Stesso formato per `finetune/`.
- **Ordine delle classi:** `["A","2","3","4","5","6","7","8","9","10"]`, salvato in `models/labels.json`.
- **Seed:** 42 per random, numpy e TensorFlow (`keras.utils.set_random_seed`).

## Regole di lavoro
- Il codice deve essere semplice e leggibile: va presentato all'ITS e scritto in 8 ore. Niente astrazioni inutili.
- Commenti e messaggi in italiano, nomi delle funzioni come da contratto.
- Fissa i seed (random, numpy, framework) per avere risultati riproducibili.
- Non mettere dataset né file pesanti nel repo. I pesi del modello solo se sotto circa 50 MB, altrimenti su Google Drive con il link nel README.
- Prima di dire che `classifica()` funziona, provala su almeno uno screenshot vero di `eval/` passando dallo stesso ritaglio che usa Persona 3.
- Tieni aggiornata la sezione "Stato" qui sotto con quello che è fatto.

## Stato
- [x] Contratto dell'interfaccia allineato al README del repo: `classifica(crop_img) -> str`, angolo BGR da `screen_parser.angolo()`
- [x] Codice, modelli e risultati caricati su GitHub (`classifier/`, `models/`) + riga in `registro.md`
- [x] Dataset rimappato a 10 classi su Colab: nomi reali delle cartelle controllati (joker → scartato), 7.509 immagini di train, classe "10" al 32,1%
- [x] Baseline + modello base + modello con augmentation addestrati su Colab T4 (`train.ipynb`, ~8 minuti in totale)
- [x] Modelli in `models/` (9,7 MB l'uno → possono stare nel repo) + `labels.json`; risultati in `classifier/results/`
- [x] `classifica()` provata in locale (Windows, TF 2.22) col modello vero su angoli di carte Kaggle: 7/7 giuste, l'immagine rovinata del dataset → "?"
- [x] Valutazione sugli screenshot veri (`eval_set/` di Davide, 29 mani): angoli ritagliati con `trova_carte`/`separa`/`angolo` di Vlad in `data/screenshots/eval/<valore>/` (80 carte) + `data/screenshots/eval_non_carta/` (27 pezzi a metà carta). Etichette da `labels.json`; per le 15 mani con ritagli in più carte vere e pezzi separati a occhio.
- [x] `SOGLIA_CONFIDENZA` **resta 0.60**: sui 93 ritagli della pipeline (ritaglio di Vlad + PR #3) 93 giuste, 0 errori, 0 "?"; con 0.70 una carta giusta diventa "?". (Lo 0.70 serviva solo col ritaglio vecchio, per scartare i pezzi di carta.)
- [x] `classifica()` provata su screenshot veri del gioco col ritaglio di Persona 3: `evaluate.py` di Davide sul main di Vlad (15:51) → carte 95,7%, mossa 96,6%; con la PR #3 → 100% / 100%
- [x] PR #3 (`p1/seconda-riga`, mano 23) unita su main da Federico (su sua richiesta, senza review di Vlad)
- [x] Risultati per le slide: PR #4 (`p1/risultati`) unita su main → `classifier/results/RIASSUNTO_SLIDE.md` + file `*_screenshot_eval*`, `pipeline_eval_set.*`, `soglia_pipeline_eval_set.csv`
- [x] Main finale verificato (scaricato da zero): test 57/57, `evaluate.py` carte 100% (93/93), mossa 100% (29/29)
- [x] Federico mi ha chiesto di fare tutte le parti. PR #5 (`p1/ev-readme`) unita: `ev.py` (EV esatto, mazzo infinito; vantaggio banco 0,57%, 1,92% con 6:5), overlay con EV e frase sul vantaggio, README con installazione/avvio/risultati, `requirements.txt`, `docs/` (foto overlay), `tests/test_ev.py`. Main riverificato: test 72/72, evaluate 100%/100%.
- [x] Slide (11) nel deck "Table Eye — presentazione finale": https://claude.ai/artifact/CTa6QwaTRZRRM1MskrtN9t
- [x] Interfaccia di prova `demo_gui.py` (scritta e collaudata con subagent, PR #6): tema scuro, vista "Dal vivo" (scegli la zona → lettura che parte da sola) e "Prova senza gioco" (29 mani di eval_set + mano finta). `--autotest`: carte 93/93, mosse 29/29, dal vivo Hand_23 giusta.
- [ ] Prova dal vivo con il gioco vero: sul blackjack del Washington Post (games.washingtonpost.com) il ritaglio sbaglia (dorso del banco a sinistra letto come carta, carte storte e molto sovrapposte → trova 1 carta su 2). Registrate 30 foto del tavolo per adattarlo (solo in locale). Un metodo generico "dai simboli dell'angolo" provato: 9/29 su eval_set → scartato.

### Risultati sul test Kaggle (260 angoli di carta, immagini "pulite")
| Modello | Accuracy |
|---|---|
| Baseline "sempre 10" | 30,8% |
| Modello base (senza augmentation) | 91,2% |
| Modello + augmentation "da schermo" | 90,0% |

- Classi più deboli (modello con augmentation): 9 (65%) e 10 (86%). Errori più frequenti: 10→4 (5 volte), 10→8 (3).
- Soglia sul test Kaggle (modello con augmentation): con 0.60 si accetta il 95% delle carte con il 92% di accuracy; con 0.80 l'88% con il 96%.
- Sul test Kaggle "pulito" l'augmentation non aiuta (anzi -1%): serve per gli screenshot dello schermo, quindi il confronto che conta è su `eval/`.

### Risultati sugli screenshot veri del gioco (80 angoli da 26 mani di `eval_set/`)
| Modello | Accuracy |
|---|---|
| Baseline "sempre 10" | 27,5% |
| Modello base (senza augmentation) | 95,0% |
| Modello + augmentation "da schermo" | **96,2%** |

- Sugli screenshot l'augmentation aiuta (+1,2%): il modello base sbaglia 3 figure (10→2), quello con augmentation no.
- Errori del modello con augmentation: 9→2 (conf. 0,91), 9→2 (0,55), 7→5 (0,64; ritaglio del banco tagliato).
- Soglia (`classifier/results/soglia_screenshot_eval_con_non_carte.csv`): con 0.70 nessuna carta giusta persa, 1 errore che passa, 19/27 pezzi non-carta scartati con "?" (con 0.60: 2 errori, 12/27). Scelta sugli stessi dati della valutazione → numeri ottimistici, da dire nelle slide.
- **Vlad ha corretto il ritaglio su main alle 15:51** (soglie della maschera bianca e dei bordi, fixture dei test sistemata): test 56/56 anche con `classifier/`, pipeline carte 95,7% (89/93), mossa 96,55% (28/29). Unico errore: hand_23 (4a carta su una seconda riga → trova 2 carte invece di 4). → **PR #3 (branch `p1/seconda-riga`, aperta da Federico per Vlad)**: aggiunge `_due_righe` + ordine per riga in `separa` + 1 test; test 57/57, evaluate.py carte 100% (93/93), mossa 100% (29/29). Da unire solo se Vlad è d'accordo. Sulle altre 28 mani il classificatore fa 88/88, anche 9 neri e J: con il ritaglio di Vlad vanno bene, con il mio no → il classificatore è sensibile a spostamenti di pochi pixel su 9 e J.
- **La mia correzione alternativa (prima di vedere quella di Vlad)** (con il permesso di Federico, solo in locale: `proposte/screen_parser.py` + `proposte/screen_parser_ritaglio.patch`, NON nel repo): altezza delle carte dal dorso rosso, bordi sinistri che partono dal bordo superiore, ordine per riga. 93/93 carte trovate, test di Vlad 56/56. Pipeline: carte 94,6%, mossa 93,1%. Con in più ensemble (2 modelli) + TTA (5 spostamenti) e soglia 0.4: carte 100% (93/93), mossa 100% (29/29), ma ~470 ms a carta invece di ~145 e soglia scelta sugli stessi dati → ottimistico.
- Punti deboli del classificatore con il ritaglio giusto: 9 neri letti come 2, J letti come 3/"?".
- Prima della correzione, pipeline completa (`evaluate.py` di Davide): carte 76,3%, mossa 48,3% (baseline 29,0% / 48,3%). Il calo è tutto nel ritaglio di `screen_parser`: in 15 mani su 29 le carte sovrapposte vengono tagliate in più pezzi, in 3 mani (23, 26, 27) non trova nessuna carta, il ritaglio del banco è spostato in alto a sinistra. Nelle 11 mani col conteggio giusto: 33/33 carte.
