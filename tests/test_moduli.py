import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments import exp14_innesti as e
from experiments.exp10_self import esegui, prepara
from nucleo import macchie as M
from nucleo import moduli as G


class TestModuli(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prepara()
        cls.p = M.leggi(e.PESI)
        cls.inn = e.costruisci()

    def test_ospite_invariato_e_regole_rispettate(self):
        with tempfile.TemporaryDirectory() as d:
            M.scrivi(self.inn.pesi, Path(d) / "i.pesi")
            a = esegui(Path(d) / "a.stato", e.COPIONE, e.GIRI, sincrono=False, pesi=e.PESI)
            b = esegui(Path(d) / "b.stato", e.COPIONE, e.GIRI, sincrono=False, pesi=Path(d) / "i.pesi")
        self.assertEqual(a.voce, b.voce)
        ospite = [2 + b.nomi.index(n) for n in a.nomi]
        np.testing.assert_array_equal(a.tracce["T"], b.tracce["T"][:, [0, 1, *ospite]])
        g = [n for m in self.inn.moduli for n in m.nomi]
        letti = [{k: r[2 + b.nomi.index(k)] for k in ("DT", "CPU", "F")} for r in b.tracce["S"]]
        rif = np.array([[x[n] for n in g] for x in G.simula(self.inn.moduli, letti)])
        np.testing.assert_array_equal(b.tracce["T"][:, [2 + b.nomi.index(n) for n in g]], rif)
        # Tre eventi: il contatore parte da GC0 e finisce in GC3. Il massimo è 0,95.
        fine = dict(zip(g, rif[-1]))
        self.assertEqual([fine[f"GC{i}"] for i in range(4)], [0, 0, 0, 1])
        self.assertAlmostEqual(fine["GMAX"], 0.95)

    def test_zone_disgiunte(self):
        zone = {z: e.zona_di(self.inn, z) for z in e.ZONE}
        for nome in M.MATRICI:
            R, C = self.inn.pesi.forme[nome]
            ii, jj = (x.ravel() for x in np.meshgrid(np.arange(R), np.arange(C), indexing="ij"))
            a, b, c, d = (zone[z](nome, ii, jj) for z in e.ZONE)
            self.assertFalse((a & b).any() or (a & c).any() or (b & c).any())
            np.testing.assert_array_equal(d, b | c)

    def test_macchia_resta_nella_zona(self):
        f = e.zona_di(self.inn, "verso_innesto")
        celle = e.celle_zona(self.inn, f)
        mm, _ = e.genera_zona(self.inn, f, celle, 1e-2, 2, 1.0, 0)
        q = mm.applica(self.inn.pesi, zona=f)
        for nome in M.MATRICI:
            diverso = self.inn.pesi.densa(nome) != q.densa(nome)
            ii, jj = np.nonzero(diverso)
            self.assertTrue(f(nome, ii, jj).all())


if __name__ == "__main__":
    unittest.main()
