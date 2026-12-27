# Riconoscimento di cifre

Una piccola rete neurale in Python che riconosce le cifre da 0 a 9. Si può provare disegnando nel browser.

**Accuratezza: 96,9%** su 360 immagini di test non usate per l'allenamento.

## Come provarla

Apri `web/index.html` e disegna una cifra.

Per rifare l'allenamento:

```bash
pip install -r requirements.txt
python allena.py
```

## Come funziona

1. `allena.py` carica 1.797 cifre scritte a mano, in immagini 8x8 (dataset *digits* di scikit-learn).
2. Allena una rete con uno strato nascosto da 32 neuroni e la controlla sul 20% delle immagini, tenuto da parte.
3. Salva i pesi in `web/modello.js`, che la pagina usa per riconoscere il disegno.

## Limiti

Con i disegni fatti nel browser la rete sbaglia più spesso che con le immagini di test, perché il tratto è diverso da quello del dataset.
