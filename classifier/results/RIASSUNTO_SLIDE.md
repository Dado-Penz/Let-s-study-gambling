# Classificatore delle carte: risultati per le slide (Persona 1)

Tutti i file citati sono in questa cartella (`classifier/results/`).

## 1. Il modello
- MobileNetV2 pre-addestrato su ImageNet (transfer learning), Keras, 9,7 MB.
- Addestrato sul dataset Kaggle "Cards Image Dataset" rimappato da 53 a 10 classi (A, 2…9, 10; J/Q/K contano 10, joker scartato). 7.509 immagini di train, classe "10" al 32% → class weights.
- Legge solo **l'angolo in alto a sinistra** della carta (valore + seme), perché le carte del giocatore si sovrappongono.
- Augmentation "da schermo": pixelatura, compressione JPEG, sfocatura, colore/luminosità, piccole rotazioni, ritaglio casuale dell'angolo.
- Training su Colab T4: ~8 minuti in tutto (2 modelli).
- Grafici: `distribuzione_classi.png`, `esempi_augmentation.png`, `curve_modello_*.png`.

## 2. Accuracy sulle singole carte
| Modello | Test Kaggle (260 angoli, immagini pulite) | Screenshot del gioco (80 angoli, 26 mani) |
|---|---|---|
| Baseline "sempre 10" | 30,8% | 27,5% |
| Modello base (senza augmentation) | 91,2% | 95,0% |
| **Modello + augmentation** | 90,0% | **96,2%** |

- Messaggio: sulle immagini pulite l'augmentation non aiuta (−1%), sugli screenshot veri sì (+1,2%): il modello base sbaglia 3 figure (10→2), quello con augmentation no.
- Grafici: `confronto_kaggle_test.png`, `confronto_screenshot_eval.png`.
- Matrici di confusione: `matrice_confusione_*.png`. Accuracy per classe: `accuracy_per_classe_*.csv`.
- Errori tipici: sul test Kaggle 10→4 e 10→8; sugli screenshot 9 nero → 2 (2 volte) e un 7 → 5 su un ritaglio del banco tagliato.

## 3. Pipeline completa (cattura → ritaglio → classificatore → strategia)
`evaluate.py` di Davide sui 29 screenshot di `eval_set/` (93 carte):

| Versione | Carte giuste | Mossa giusta |
|---|---|---|
| Baseline (carta sempre 10, mossa sempre Stand) | 29,0% | 48,3% |
| Ritaglio iniziale | 76,3% | 48,3% |
| Ritaglio corretto da Vlad | 95,7% | 96,6% |
| **Ritaglio di Vlad + PR #3** (4a carta su seconda riga) | **100% (93/93)** | **100% (29/29)** |

- Grafico: `pipeline_eval_set.png`, dati in `pipeline_eval_set.csv`.
- Messaggio: il collo di bottiglia non era il classificatore ma il ritaglio delle carte (carte sovrapposte tagliate in più pezzi, scritte del tavolo, 4a carta su una nuova riga). Con il ritaglio giusto il classificatore legge tutte le carte.

## 4. Soglia di confidenza
- Se la confidenza è sotto la soglia la risposta è "?" e il coach non dà consigli su quella carta (meglio nessun consiglio che uno sbagliato).
- **Scelta: 0,60.** Sui 93 ritagli della pipeline: 93 giuste, 0 errori accettati, 0 "?". Con 0,70 una carta giusta diventerebbe "?" (`soglia_pipeline_eval_set.csv`).
- Con il ritaglio iniziale, la soglia serviva anche a scartare i pezzi di carta sbagliati (con 0,70: 19 su 27 scartati, `soglia_screenshot_eval_con_non_carte.csv`).

## 5. Limiti (da dire nelle slide)
- Gli screenshot di valutazione sono pochi (29 mani, 93 carte) e vengono tutti dallo stesso gioco.
- La correzione del ritaglio e la soglia sono state controllate sugli stessi screenshot della valutazione → il 100% è **ottimistico**; su mani nuove ci aspettiamo qualche errore.
- Il classificatore è sensibile a spostamenti di pochi pixel del ritaglio su 9 neri e J (con un ritaglio leggermente diverso li legge come 2 / 3).
- Il modello non ha mai visto screenshot del gioco in training (nessun fine-tuning): `eval/` è usato solo per la valutazione.
