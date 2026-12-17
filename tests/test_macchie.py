import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np

from nucleo import macchie as M

PESI = Path(__file__).resolve().parents[1] / "nucleo" / "pesi" / "adam0.pesi"


class TestMacchie(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.impronta = hashlib.sha256(PESI.read_bytes()).hexdigest()
        cls.p = M.leggi(PESI)

    @classmethod
    def tearDownClass(cls):
        # Il modello congelato non si tocca: si macchia sempre una copia.
        assert hashlib.sha256(PESI.read_bytes()).hexdigest() == cls.impronta

    def uguali(self, a, b):
        return all(np.array_equal(x, y) for n in M.MATRICI for x, y in zip(a.terne[n], b.terne[n]))

    def test_rilettura_identica(self):
        with tempfile.TemporaryDirectory() as d:
            M.scrivi(self.p, Path(d) / "copia.pesi")
            q = M.leggi(Path(d) / "copia.pesi")
        self.assertTrue(self.uguali(self.p, q))
        self.assertEqual(self.p.sezioni, q.sezioni)

    def test_replicabile_e_copertura(self):
        for raggio in (0, 3):
            a, ca = M.genera(self.p, 1e-3, raggio, 0.5, 7)
            b, cb = M.genera(self.p, 1e-3, raggio, 0.5, 7)
            self.assertTrue(np.array_equal(a.centri, b.centri))
            self.assertTrue(self.uguali(a.applica(self.p), b.applica(self.p)))
            self.assertGreaterEqual(ca, 1e-3)
            self.assertAlmostEqual(ca, a.copertura(self.p))

    def test_una_macchia_da_sola(self):
        mm, _ = M.genera(self.p, 1e-3, 2, 1.0, 3)
        sola = mm.applica(self.p, [4])
        di = M.Macchie(mm.centri[[4]], 2, 1.0, 3).celle(self.p)
        # Fuori dal disco della macchia 4 i pesi restano quelli originali.
        for n in M.MATRICI:
            W0, W = self.p.densa(n), sola.densa(n)
            fuori = np.ones_like(W0, dtype=bool)
            _, ii, jj, _ = di[n]
            fuori[ii, jj] = False
            np.testing.assert_array_equal(W0[fuori], W[fuori])
        # Il suo contributo è lo stesso dentro l'insieme completo, dove non si sovrappone.
        z = mm.rumore()[4]
        self.assertEqual(len(z), len(M.disco(2)))

    def test_solo_esistenti_non_crea_connessioni(self):
        mm, _ = M.genera(self.p, 1e-2, 3, 1.0, 1, solo_esistenti=True)
        q = mm.applica(self.p)
        for n in M.MATRICI:
            prima = set(zip(*[x.tolist() for x in self.p.terne[n][:2]]))
            dopo = set(zip(*[x.tolist() for x in q.terne[n][:2]]))
            self.assertEqual(prima, dopo)


class TestDove(unittest.TestCase):
    def test_famiglie_e_nomi(self):
        from experiments.exp13_dove import famiglia, nomi
        self.assertEqual(famiglia("eco_copia_6_y"), "eco_copia")
        self.assertEqual(famiglia("nastro_tieni_12"), "nastro_tieni")
        self.assertEqual(famiglia("TICK"), "TICK")
        p = M.leggi(PESI)
        stato, nascosti = nomi(p)
        self.assertEqual((len(nascosti), len(stato)), p.forme["W1"])

    def test_campione_replicabile(self):
        from experiments.exp13_dove import campione
        p = M.leggi(PESI)
        self.assertEqual(campione(p, 50, "tutte", 0), campione(p, 50, "tutte", 0))
        for _, m, i, j in campione(p, 50, "esistenti", 0):
            r, c, _ = p.terne[M.MATRICI[m]]
            self.assertTrue(((r == i) & (c == j)).any())


if __name__ == "__main__":
    unittest.main()
