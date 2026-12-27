import unittest

import numpy as np

from rete import Rete


class TestRete(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.X = rng.random((6, 64))
        self.y = np.array([0, 1, 2, 3, 4, 5])

    def test_probabilita_sommano_a_uno(self):
        np.testing.assert_allclose(Rete().avanti(self.X).sum(axis=1), 1)

    def test_gradiente_uguale_a_quello_numerico(self):
        """Confronta la backpropagation con la definizione di derivata."""
        rete = Rete(nascosti=8)
        rete.avanti(self.X)
        calcolati = rete.gradienti(self.y)
        h = 1e-6
        for nome, posizione in (("W1", (3, 2)), ("W2", (4, 1)), ("b1", (0,)), ("b2", (7,))):
            pesi = getattr(rete, nome)
            originale = pesi[posizione]
            pesi[posizione] = originale + h
            su = rete.perdita(self.X, self.y)
            pesi[posizione] = originale - h
            giu = rete.perdita(self.X, self.y)
            pesi[posizione] = originale
            self.assertAlmostEqual(calcolati[nome][posizione], (su - giu) / (2 * h), places=5)

    def test_allenamento_riduce_la_perdita(self):
        storia = Rete().allena(self.X, self.y, epoche=50)
        self.assertLess(storia[-1], storia[0])


if __name__ == "__main__":
    unittest.main()
