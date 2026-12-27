# Riconoscimento di cifre

Una piccola rete neurale in Python e NumPy che riconosce le cifre da 0 a 9, con una demo in cui si disegna direttamente nel browser.

**Accuratezza: 97,5%** su 360 immagini di test mai usate per l'allenamento.

## Come provarla

Apri `web/index.html` nel browser e disegna una cifra: non serve installare nulla.

Per rifare l'allenamento:

```bash
pip install -r requirements.txt
python allena.py
python -m unittest
```

## Come funziona

1. **Dati:** 1.797 cifre scritte a mano, in immagini 8x8 (dataset *digits* di scikit-learn). L'80% serve per allenare, il 20% per valutare.
2. **Rete:** 64 ingressi, uno strato nascosto da 32 neuroni (ReLU) e 10 uscite (softmax).
3. **Allenamento:** discesa del gradiente a piccoli lotti, con la backpropagation scritta senza librerie di deep learning. Un test confronta i gradienti con quelli numerici.
4. **Demo:** i pesi vengono esportati e gli stessi calcoli sono ripetuti in JavaScript.

## Struttura

| File | Contenuto |
|---|---|
| `rete.py` | la rete: calcolo, gradienti, allenamento |
| `allena.py` | allenamento, valutazione, esportazione dei pesi |
| `test_rete.py` | test |
| `web/` | demo nel browser |

## Limiti

Le immagini sono molto piccole e il dataset è limitato: i disegni in uno stile diverso, per esempio un 1 fatto come un semplice bastone, possono essere confusi con altre cifre.
