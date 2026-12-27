"""Allena la rete sulle cifre scritte a mano, la valuta ed esporta i pesi per la demo web."""
import json
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

from rete import Rete


def main():
    cifre = load_digits()
    X = cifre.data / 16  # i pixel vanno da 0 a 16: li porto tra 0 e 1
    y = cifre.target
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    rete = Rete()
    storia = rete.allena(X_train, y_train)
    print(f"Perdita: {storia[0]:.3f} -> {storia[-1]:.3f}")

    previste = rete.prevedi(X_test)
    accuratezza = (previste == y_test).mean()
    print(f"Accuratezza su {len(y_test)} immagini mai viste: {accuratezza:.1%}")

    confusione = np.zeros((10, 10), dtype=int)
    np.add.at(confusione, (y_test, previste), 1)
    print("\nMatrice di confusione (righe = cifra vera, colonne = cifra prevista)")
    print(confusione)

    pesi = {n: np.round(getattr(rete, n), 4).tolist() for n in ("W1", "b1", "W2", "b2")}
    pesi["accuratezza"] = round(float(accuratezza), 4)
    destinazione = Path(__file__).parent / "web" / "modello.js"
    destinazione.write_text(
        "// Generato da allena.py: non modificare a mano.\nconst MODELLO = "
        + json.dumps(pesi) + ";\nif (typeof module !== 'undefined') module.exports = MODELLO;\n"
    )
    print(f"\nPesi salvati in {destinazione}")


if __name__ == "__main__":
    main()
