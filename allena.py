"""Allena una piccola rete neurale sulle cifre scritte a mano e salva i pesi per la demo web."""
import json

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

# Ogni immagine è 8x8, cioè 64 numeri da 0 a 16: li porto tra 0 e 1
cifre = load_digits()
X = cifre.data / 16
y = cifre.target

# L'80% serve per allenare la rete, il 20% per controllare se ha imparato
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Un solo strato nascosto da 32 neuroni
rete = MLPClassifier(hidden_layer_sizes=(32,), max_iter=1000, random_state=0)
rete.fit(X_train, y_train)

accuratezza = rete.score(X_test, y_test)
print("Immagini di test:", len(y_test))
print("Accuratezza:", round(accuratezza * 100, 1), "%")

# Salvo i pesi in un file JavaScript, così la pagina web può usarli
modello = {
    "W1": rete.coefs_[0].round(4).tolist(),
    "b1": rete.intercepts_[0].round(4).tolist(),
    "W2": rete.coefs_[1].round(4).tolist(),
    "b2": rete.intercepts_[1].round(4).tolist(),
    "accuratezza": round(accuratezza, 4),
}
with open("web/modello.js", "w") as file:
    file.write("const MODELLO = " + json.dumps(modello) + ";\n")
