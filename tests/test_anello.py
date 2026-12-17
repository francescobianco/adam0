import unittest
from concurrent.futures import ThreadPoolExecutor
from itertools import permutations

import numpy as np

from experiments.exp08_sync import DIM, casuale, comunicazione, confronto, trasporto
from nucleo.anello import Anello, Denso, periodo_coda


class TestAnello(unittest.TestCase):
    def test_un_arco_per_tick_e_sovrascrittura(self):
        a = Anello(trasporto())
        for t in range(13):
            if t == 0:
                a.tick({(0, 0): 1})
            elif t == 4:
                a.tick({(0, 0): -0.5})
            else:
                a.tick()
            self.assertEqual(a.t, t + 1)
            for i, x in enumerate(a.leggi()):
                atteso = np.zeros(DIM[i])
                if i == (t + 1) % len(DIM):
                    atteso[0] = 1 if t < 4 else -0.5
                np.testing.assert_array_equal(x, atteso)

    def test_due_storie_e_copie_indipendenti(self):
        a = Anello(trasporto())
        a.tick({(0, 0): 2, (2, 0): -3})
        vecchio = a.leggi(1)
        vecchio[0] = 0
        self.assertEqual(a.leggi(1)[0], 2)
        campione = a.leggi()
        a.tick({(1, 0): 0})
        a.tick()
        self.assertEqual(campione[1][0], 2)
        self.assertEqual(a.leggi(3)[0], 0)
        self.assertEqual(a.leggi(1)[0], -3)

    def test_giri_e_rotazioni(self):
        for seme in range(5):
            np.testing.assert_array_equal(confronto(seme), [0, 0, 0])

    def test_tutti_gli_ordini_e_back_end_parallelo(self):
        rng = np.random.default_rng(42)
        strati = casuale(rng)
        a = Anello(strati)
        b = Anello(strati)
        with ThreadPoolExecutor(3) as pool:
            for ordine in permutations(range(len(DIM))):
                stim = {(ordine[0], 1): rng.normal()}
                a.tick(stim)
                b.tick(stim, ordine=ordine, pool=pool)
                for x, y in zip(a.leggi(), b.leggi()):
                    np.testing.assert_array_equal(x, y)

    def test_un_solo_strato_e_batch(self):
        a = Anello([Denso(np.array([[-2.]]), np.ones(1), None)], [np.zeros((2, 1))])
        a.tick({(0, 0): [1, 2]})
        np.testing.assert_array_equal(a.leggi(0), [[-1], [-3]])
        a.tick()
        np.testing.assert_array_equal(a.leggi(0), [[3], [7]])

    def test_rifiuta_input_incompatibili(self):
        with self.assertRaises(ValueError):
            Anello(trasporto()[:-1] + (Denso(np.eye(3), np.zeros(3)),))
        with self.assertRaises(ValueError):
            Anello(trasporto(), [np.zeros(1)] * len(DIM))
        a = Anello(trasporto())
        with self.assertRaises(ValueError):
            a.tick(ordine=[1, 2, 3, 3])
        with self.assertRaises(IndexError):
            a.tick({(0, 0): 1, (0, 5): 1})
        with self.assertRaises(ValueError):
            a.tick({(0, 0): np.nan})
        self.assertEqual(a.t, 0)
        self.assertEqual(a.leggi(0)[0], 0)

    def test_snapshot_sola_lettura(self):
        class Scrittore:
            ingressi = uscite = 1

            def calcola(self, x, destinazione):
                x[0] = 1

        a = Anello([Scrittore()])
        with self.assertRaises(ValueError):
            a.tick()
        self.assertEqual(a.t, 0)

    def test_coda(self):
        self.assertEqual(periodo_coda([0] * 8), 1)
        self.assertEqual(periodo_coda([1, 0, -1, 0] * 4), 4)
        self.assertEqual(periodo_coda(np.arange(100)), 0)

    def test_scambio_fra_fasi_e_ablazione(self):
        for ordine in permutations(range(4)):
            uscita, vero = comunicazione(1, ordine)
            np.testing.assert_array_equal(uscita, vero)
            ablata, _ = comunicazione(0, ordine)
            self.assertEqual(sum(ablata == vero), 2)
            self.assertEqual(ablata[0], ablata[1])
            self.assertEqual(ablata[2], ablata[3])
