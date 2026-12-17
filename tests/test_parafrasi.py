import unittest
from pathlib import Path

import numpy as np

from experiments import exp12_parafrasi as e
from experiments.parafrasi import CALIBRAZIONE, PARAFRASI, divisione
from nucleo import lettore

PRONTO = (lettore.CARTELLA / "pesi.npz").exists()


class TestParafrasi(unittest.TestCase):
    def test_dati(self):
        frasi = [f for v in PARAFRASI.values() for f in v]
        self.assertTrue(all(len(v) == 10 for v in PARAFRASI.values()))
        self.assertEqual(len(frasi), len(set(frasi)))
        cal, prova = divisione()
        self.assertEqual(len(cal), CALIBRAZIONE * len(PARAFRASI))
        self.assertFalse({f for f, _ in cal} & {f for f, _ in prova})

    def test_prototipi(self):
        rng = np.random.default_rng(0)
        centri = rng.normal(size=(3, 8)) * 5
        y = np.repeat(["a", "b", "c"], 4)
        X = centri[np.repeat(np.arange(3), 4)] + rng.normal(size=(12, 8)) * .1
        self.assertTrue((e.classifica(X, y, X, ["a", "b", "c"]) == y).all())
        self.assertEqual(e.lascia_uno_fuori(X, y, ["a", "b", "c"]), 1.0)

    @unittest.skipUnless(PRONTO, "esegui make lettore per scaricare gli strati di Qwen")
    def test_tokenizer_e_lettore(self):
        self.assertEqual(lettore.codifica("Hello world"), [9707, 1879])
        for v in PARAFRASI.values():
            for f in v:
                self.assertEqual(lettore.decodifica(lettore.codifica(" " + f)), " " + f)
        L = lettore.Lettore()
        a, b = L.vettori("Chi sei?"), L.vettori("Chi sei?")
        np.testing.assert_array_equal(a, b)
        self.assertEqual(a.shape, (lettore.STRATI + 1, lettore.D))


if __name__ == "__main__":
    unittest.main()
