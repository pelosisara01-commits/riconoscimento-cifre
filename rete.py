"""Una rete neurale con un solo strato nascosto, scritta con NumPy.

Struttura: 64 ingressi (immagine 8x8) -> strato nascosto (ReLU) -> 10 uscite (softmax).
"""
import numpy as np


class Rete:
    def __init__(self, ingressi=64, nascosti=32, uscite=10, seme=0):
        rng = np.random.default_rng(seme)
        # Inizializzazione di He: adatta alla ReLU, evita segnali troppo piccoli o grandi.
        self.W1 = rng.normal(0, np.sqrt(2 / ingressi), (ingressi, nascosti))
        self.b1 = np.zeros(nascosti)
        self.W2 = rng.normal(0, np.sqrt(2 / nascosti), (nascosti, uscite))
        self.b2 = np.zeros(uscite)

    def avanti(self, X):
        """Calcola le probabilità delle 10 cifre per ogni riga di X."""
        self.X = X
        self.z1 = X @ self.W1 + self.b1
        self.a1 = np.maximum(0, self.z1)
        z2 = self.a1 @ self.W2 + self.b2
        z2 = z2 - z2.max(axis=1, keepdims=True)  # evita overflow nell'esponenziale
        e = np.exp(z2)
        self.p = e / e.sum(axis=1, keepdims=True)
        return self.p

    def perdita(self, X, y):
        """Cross-entropy media: è bassa quando la cifra giusta ha probabilità alta."""
        p = self.avanti(X)
        return -np.log(p[np.arange(len(y)), y] + 1e-12).mean()

    def gradienti(self, y):
        """Backpropagation: di quanto cambia la perdita al variare di ogni peso."""
        n = len(y)
        d2 = self.p.copy()
        d2[np.arange(n), y] -= 1
        d2 /= n
        d1 = (d2 @ self.W2.T) * (self.z1 > 0)
        return {
            "W2": self.a1.T @ d2, "b2": d2.sum(axis=0),
            "W1": self.X.T @ d1, "b1": d1.sum(axis=0),
        }

    def allena(self, X, y, epoche=80, passo=0.2, lotto=32, seme=0):
        """Discesa del gradiente a piccoli lotti. Restituisce la perdita di ogni epoca."""
        rng = np.random.default_rng(seme)
        storia = []
        for _ in range(epoche):
            ordine = rng.permutation(len(X))
            for i in range(0, len(X), lotto):
                indici = ordine[i:i + lotto]
                self.avanti(X[indici])
                for nome, g in self.gradienti(y[indici]).items():
                    setattr(self, nome, getattr(self, nome) - passo * g)
            storia.append(self.perdita(X, y))
        return storia

    def prevedi(self, X):
        return self.avanti(X).argmax(axis=1)
