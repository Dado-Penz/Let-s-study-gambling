# Eval Set — Persona 4

Dataset di valutazione di **Table Eye** (bloccato entro le 15:30 al Checkpoint 3).

## Requisiti
- **Almeno 20 mani bilanciate** giocate sul gioco online concordato con Persona 3 (stessa finestra/risoluzione/zoom).
- Classi carte valide (10 classi): `["A", "2", "3", "4", "5", "6", "7", "8", "9", "10"]` (`J`, `Q`, `K` vanno annotati come `"10"`).
- Mosse valide: `["Hit", "Stand", "Double", "Split"]`.
- Bilanciamento consigliato su ~20–25 mani:
  - Mani dure (`hard`): es. totali 12–16 vs banco basso/alto
  - Mani morbide (`soft`): es. `A,4`, `A,6`, `A,7`
  - Coppie (`pair`): es. `8,8`, `A,A`, `9,9`, `5,5`, `10,10`
  - Mani da **3+ carte** (dove `Double` e `Split` non sono ammessi)
  - Presenza di figure (`J/Q/K` -> `"10"`)

## Struttura
- `images/`: screenshot delle mani (`hand_01.png`, `hand_02.png`, ...)
- `labels.json`: annotazioni ground truth nel formato:

```json
{
  "regole_tavolo": {
    "gioco": "Nome gioco online",
    "mazzi": 6,
    "banco_pesca_soft17": false,
    "raddoppio_dopo_split": true
  },
  "campioni": [
    {
      "id": "hand_01",
      "immagine": "images/hand_01.png",
      "carte_giocatore": ["10", "6"],
      "carta_banco": "10",
      "mossa_corretta": "Hit",
      "categoria": "hard",
      "note": ""
    }
  ]
}
```

## Verifica rapida prima del freeze
```bash
python evaluate.py --validate-only
```
